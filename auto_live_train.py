"""
Automated Background Live-Gameplay Training for Free Fire Head Detection
========================================================================
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
Continuously watches live gameplay in the background with ZERO manual
screenshots or box drawing:
1. Pretrained YOLOv8 + FreeFire headzone geometry proposes enemy head boxes.
2. LLMDecisionEngine + multi-frame temporal tracking confirm stable heads
   and filter out single-frame flicker / false positives.
3. Positive head patches (with patch-relative bboxes) and background negative
   patches (plus hard examples where the CNN missed) are collected into a
   rolling replay buffer.
4. A background training thread incrementally fine-tunes HeadDetectorCNN,
   saves models/head_detector.pth, persists models/llm_strategy.json, and
   atomically hot-swaps updated weights into the live HeadDetectionEngine.

Usage:
    python auto_live_train.py                # Fully automatic headless background training
    python auto_live_train.py --debug        # With live debug window showing oracle + CNN + LLM
    python aim_assist.py --auto-train        # Run aim assist + background live training together
"""
import argparse
import copy
import json
import logging
import math
import os
import queue
import random
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import FreeFireSpecific, HeadDetection, ScreenCapture
from head_detector import DamageColorDetector, HeadDetectionEngine, HeadDetectorCNN, is_self_character
from llm_controller import LLMDecisionEngine
from screen_capture import ScreenCaptureEngine
from train_model import HeadDetectionTrainer

logger = logging.getLogger("AimAssist.AutoLiveTrain")


class AutoHeadOracle:
    """
    Zero-shot visual teacher + LLM temporal consensus filter.
    Identifies enemy head boxes from live gameplay frames without manual labels.
    """

    def __init__(
        self,
        yolo_weights: str = "yolov8n.pt",
        person_conf_threshold: float = 0.20,
        min_consecutive: int = None,
    ):
        self.person_conf_threshold = person_conf_threshold
        self.min_consecutive = min_consecutive or HeadDetection.CONSECUTIVE_FRAMES_REQUIRED
        self.ff_params = FreeFireSpecific()
        self.det_params = HeadDetection()

        self._yolo = None
        self._yolo_weights = yolo_weights
        self._tracks = []  # [{"cx", "cy", "box", "hits", "last_seen"}]
        self._last_self_heads = []  # Foreground player heads used as hard negatives
        self._llm = LLMDecisionEngine()
        # Allow oracle LLM to evaluate every submitted frame without cooldown drop
        self._llm.params.DECISION_INTERVAL_MS = 0

    def _ensure_yolo(self):
        if self._yolo is None:
            from ultralytics import YOLO
            weights_path = self._yolo_weights
            if not os.path.exists(weights_path):
                local_candidate = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), weights_path
                )
                if os.path.exists(local_candidate):
                    weights_path = local_candidate
            self._yolo = YOLO(weights_path)
            logger.info(f"AutoHeadOracle loaded teacher model: {weights_path}")

    def _extract_head_box(self, x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int, conf: float):
        """Convert a detected enemy person box into a tight Free Fire head bounding box (supports long range)."""
        body_w = x2 - x1
        body_h = y2 - y1
        if body_w < 6 or body_h < 14:
            return None

        head_ratio = max(0.13, min(0.22, self.ff_params.HEADZONE_HEIGHT_RATIO))
        bh_norm = body_h / max(1, frame_h)
        if bh_norm >= 0.25:
            dist_ratio = min(0.17, head_ratio + 0.02)
        elif bh_norm >= 0.12:
            dist_ratio = min(0.155, head_ratio + 0.005)
        else:
            dist_ratio = min(0.145, head_ratio)
        head_h = max(float(self.det_params.MIN_HEAD_HEIGHT), body_h * dist_ratio)
        head_w = max(float(self.det_params.MIN_HEAD_WIDTH), min(body_w * 0.60, head_h * 1.10))
        cx = (x1 + x2) * 0.5
        hx1 = max(0.0, cx - head_w * 0.5)
        hy1 = max(0.0, y1)
        hx2 = min(float(frame_w), hx1 + head_w)
        hy2 = min(float(frame_h), hy1 + head_h)

        w = hx2 - hx1
        h = hy2 - hy1
        if (
            w < self.det_params.MIN_HEAD_WIDTH
            or w > self.det_params.MAX_HEAD_WIDTH
            or h < self.det_params.MIN_HEAD_HEIGHT
            or h > self.det_params.MAX_HEAD_HEIGHT
        ):
            return None

        # Reject detections far outside gameplay head zone (e.g., HUD/lobby bottom bar)
        cy = hy1 + h * 0.5
        if cy < ScreenCapture.HEAD_ZONE_TOP * 0.5 or cy > ScreenCapture.HEAD_ZONE_BOTTOM * 1.15:
            return None

        return {
            "x": float(hx1),
            "y": float(hy1),
            "w": float(w),
            "h": float(h),
            "confidence": float(conf),
            "is_head": True,
        }

    def propose_raw_heads(self, frame: np.ndarray) -> list:
        """Run multi-scale teacher detector (excluding player's own foreground character) and return enemy heads."""
        self._ensure_yolo()
        h, w = frame.shape[:2]
        self._last_self_heads = []
        self_boxes = []
        candidates = []

        # Pass 1: Full frame
        results = self._yolo(frame, imgsz=640, conf=self.person_conf_threshold, verbose=False)
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                if int(box.cls[0]) != 0:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                if is_self_character(x1, y1, x2, y2, w, h):
                    self_boxes.append((x1, y1, x2, y2))
                    self._last_self_heads.append({
                        "x": x1 + (x2 - x1) * 0.25,
                        "y": y1,
                        "w": max(16.0, (x2 - x1) * 0.5),
                        "h": max(16.0, (y2 - y1) * 0.20),
                    })
                    continue
                head = self._extract_head_box(x1, y1, x2, y2, w, h, conf)
                if head is not None:
                    candidates.append(head)

        # Pass 2: Zoomed center-horizon ROI for long-distance enemies
        if w >= 320 and h >= 240:
            zx1, zy1 = int(w * 0.28), int(h * 0.22)
            zx2, zy2 = int(w * 0.85), int(h * 0.68)
            zoom_crop = frame[zy1:zy2, zx1:zx2]
            if zoom_crop.size > 0:
                res_zoom = self._yolo(zoom_crop, imgsz=640, conf=max(0.15, self.person_conf_threshold - 0.04), verbose=False)
                for result in res_zoom:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        if int(box.cls[0]) != 0:
                            continue
                        conf = float(box.conf[0])
                        bx1, by1, bx2, by2 = map(float, box.xyxy[0])
                        if bx1 <= 4 or by1 <= 4:
                            continue
                        x1, y1 = zx1 + bx1, zy1 + by1
                        x2, y2 = zx1 + bx2, zy1 + by2
                        clipped_bottom = by2 >= (zoom_crop.shape[0] - 6)
                        if is_self_character(x1, y1, x2, y2, w, h, clipped_bottom=clipped_bottom):
                            continue
                        pcx, pcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                        if any(sx1 <= pcx <= sx2 and sy1 <= pcy <= sy2 for (sx1, sy1, sx2, sy2) in self_boxes):
                            continue
                        head = self._extract_head_box(x1, y1, x2, y2, w, h, conf)
                        if head is not None:
                            candidates.append(head)

        return candidates

    def confirm_heads(self, frame: np.ndarray, candidates: list = None) -> tuple:
        """
        Confirm temporally stable head boxes using track persistence + LLM reasoning.

        Returns:
            (confirmed_heads, llm_analysis, llm_decision)
        """
        now = time.time()
        h, w = frame.shape[:2]
        if candidates is None:
            candidates = self.propose_raw_heads(frame)

        # Prune stale tracks older than 0.6s
        self._tracks = [t for t in self._tracks if now - t["last_seen"] < 0.6]

        confirmed = []
        for cand in candidates:
            cx = cand["x"] + cand["w"] * 0.5
            cy = cand["y"] + cand["h"] * 0.5
            match_radius = max(30.0, max(cand["w"], cand["h"]) * 1.5)

            matched_track = None
            best_dist = float("inf")
            for track in self._tracks:
                dist = math.hypot(cx - track["cx"], cy - track["cy"])
                if dist < match_radius and dist < best_dist:
                    best_dist = dist
                    matched_track = track

            if matched_track is not None:
                matched_track["cx"] = cx
                matched_track["cy"] = cy
                matched_track["box"] = cand
                matched_track["hits"] += 1
                matched_track["last_seen"] = now
                if matched_track["hits"] >= self.min_consecutive:
                    confirmed.append(cand)
            else:
                self._tracks.append({
                    "cx": cx,
                    "cy": cy,
                    "box": cand,
                    "hits": 1,
                    "last_seen": now,
                })
                if self.min_consecutive <= 1:
                    confirmed.append(cand)

        # Run LLM reasoning on confirmed (or candidate) targets to verify stability & context
        self._llm.update_state(confirmed, (w * 0.5, h * 0.5), is_aiming=True)
        analysis = self._llm.analyze_context()
        decision = self._llm.make_decision()

        return confirmed, analysis, decision


class PatchReplayDataset(Dataset):
    """In-memory 64x64 grayscale patch dataset with on-the-fly augmentation."""

    def __init__(self, samples: list, augment: bool = False):
        self.samples = list(samples)  # [(patch_uint8_64x64, [x, y, w, h], label_float)]
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        patch, bbox, label = self.samples[idx]
        patch = patch.copy()
        rel_bbox = list(bbox)

        if self.augment:
            if np.random.rand() < 0.5:
                patch = np.fliplr(patch).copy()
                if label > 0.5:
                    rel_bbox[0] = max(0.0, min(1.0 - rel_bbox[2], 1.0 - rel_bbox[0] - rel_bbox[2]))
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-12.0, 12.0)
            patch = np.clip(patch.astype(np.float32) * alpha + beta, 0.0, 255.0)
        else:
            patch = patch.astype(np.float32)

        patch = patch / 255.0
        patch_tensor = torch.from_numpy(patch).unsqueeze(0)  # [1, 64, 64]
        bbox_tensor = torch.tensor(rel_bbox, dtype=torch.float32)
        label_tensor = torch.tensor(float(label), dtype=torch.float32)
        return patch_tensor, bbox_tensor, label_tensor


class BackgroundLiveTrainer:
    """
    Fully automated background trainer:
    - Accepts live frames asynchronously (non-blocking for main gameplay loop)
    - Uses AutoHeadOracle + LLMDecisionEngine to auto-label heads & background
    - Trains HeadDetectorCNN incrementally in the background
    - Hot-reloads improved weights into the live HeadDetectionEngine
    """

    def __init__(
        self,
        head_detector: HeadDetectionEngine,
        llm_controller: LLMDecisionEngine = None,
        save_path: str = "models/head_detector.pth",
        data_dir: str = "training_data/auto_live",
        oracle: AutoHeadOracle = None,
        max_buffer_samples: int = 480,
        min_samples_to_train: int = 24,
        retrain_every_samples: int = 24,
        retrain_interval_s: float = 20.0,
        epochs_per_cycle: int = 10,
        sample_interval_s: float = 0.40,
        save_disk_frames: bool = True,
        max_disk_frames: int = 120,
    ):
        self.head_detector = head_detector
        self.llm_controller = llm_controller
        self.save_path = save_path
        self.data_dir = data_dir
        self.oracle = oracle or AutoHeadOracle()

        self.min_samples_to_train = min_samples_to_train
        self.retrain_every_samples = retrain_every_samples
        self.retrain_interval_s = retrain_interval_s
        self.epochs_per_cycle = epochs_per_cycle
        self.sample_interval_s = sample_interval_s
        self.save_disk_frames = save_disk_frames
        self.max_disk_frames = max_disk_frames

        self._replay_buffer = deque(maxlen=max_buffer_samples)
        self._buffer_lock = threading.Lock()
        self._frame_queue = queue.Queue(maxsize=2)
        self._running = False
        self._worker_thread = None

        self._last_sample_time = 0.0
        self._last_train_time = 0.0
        self._samples_since_train = 0
        self._disk_frame_idx = 0
        self._disk_annotations = deque(maxlen=max_disk_frames)

        # Telemetry stats
        self.damage_detector = DamageColorDetector(
            roi_radius=FreeFireSpecific.DAMAGE_ROI_RADIUS_PX
        )
        self._prev_frame = None
        self.total_frames_analyzed = 0
        self.total_heads_confirmed = 0
        self.total_red_headshots = 0
        self.total_white_bodyshots = 0
        self.total_samples_collected = 0
        self.training_cycles = 0
        self.last_loss = None
        self.last_val_acc = None
        self.best_val_acc = 0.0
        self._best_model_loss = float("inf")
        self.last_confirmed_heads = []
        self.last_llm_reasoning = ""

        if self.save_disk_frames:
            os.makedirs(os.path.join(self.data_dir, "frames"), exist_ok=True)
        self._seed_replay_from_disk()

    def _seed_replay_from_disk(self, max_seed: int = 160):
        """Pre-seed replay buffer with curated annotations so live training never forgets prior head knowledge."""
        ann_path = os.path.join(self.data_dir, "annotations.json")
        if not os.path.exists(ann_path):
            return
        try:
            with open(ann_path, "r") as f:
                anns = json.load(f)
            if not isinstance(anns, list):
                return
            self._disk_annotations = deque(anns, maxlen=self.max_disk_frames * 3)
            frames_dir = os.path.join(self.data_dir, "frames")
            if os.path.exists(frames_dir):
                self._disk_frame_idx = len([n for n in os.listdir(frames_dir) if n.endswith(".png")])

            cache = {}
            seeded = 0
            # Prioritize curated positives + hard negatives evenly
            pos_anns = [a for a in anns if a.get("label") == 1]
            neg_anns = [a for a in anns if a.get("label") == 0]
            interleaved = []
            for idx in range(max(len(pos_anns), len(neg_anns))):
                if idx < len(pos_anns):
                    interleaved.append(pos_anns[idx])
                if idx < len(neg_anns):
                    interleaved.append(neg_anns[idx])

            for a in interleaved:
                if seeded >= max_seed:
                    break
                rel = a.get("image_path", "")
                fpath = rel if os.path.isabs(rel) else os.path.join(self.data_dir, rel)
                if not os.path.exists(fpath):
                    continue
                gray = cache.get(fpath)
                if gray is None:
                    bgr = cv2.imread(fpath)
                    if bgr is None:
                        continue
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    cache[fpath] = gray
                fh, fw = gray.shape[:2]
                bx, by, bw, bh = a.get("bbox", [0, 0, 0, 0])
                if bw <= 0 or bh <= 0:
                    continue
                box = {"x": bx * fw, "y": by * fh, "w": bw * fw, "h": bh * fh}
                if a.get("label") == 1:
                    patches = self._extract_positive_patches(gray, box, count=2)
                else:
                    raw_p = self._extract_positive_patches(gray, box, count=1)
                    patches = [(p, [0.0, 0.0, 0.0, 0.0], 0.0) for p, _, _ in raw_p]
                for p in patches:
                    self._replay_buffer.append(p)
                    seeded += 1
            if seeded > 0:
                logger.info(f"Pre-seeded replay buffer with {seeded} verified patches from {ann_path}")
        except Exception as e:
            logger.debug(f"Could not seed replay buffer from {ann_path}: {e}")

    def start(self):
        """Start the background labeler + training worker thread."""
        if self._running:
            return
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop, name="AutoLiveTrainerThread", daemon=True
        )
        self._worker_thread.start()
        logger.info("Background live trainer started (zero manual screenshots required)")

    def stop(self):
        """Stop the background worker cleanly and save LLM strategy."""
        self._running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        if self.llm_controller is not None:
            try:
                self.llm_controller.save_strategy()
            except Exception as e:
                logger.debug(f"Could not save LLM strategy on stop: {e}")
        logger.info("Background live trainer stopped")

    def submit_frame(self, frame: np.ndarray, student_detections: list = None):
        """Non-blocking frame submission from live gameplay loop."""
        if not self._running:
            return
        now = time.time()
        if now - self._last_sample_time < self.sample_interval_s:
            return
        self._last_sample_time = now

        # Drop oldest queued frame if worker is busy so gameplay FPS never stalls
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait((frame.copy(), list(student_detections or [])))
        except queue.Full:
            pass

    def _worker_loop(self):
        while self._running:
            try:
                frame, student_dets = self._frame_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            try:
                self.process_frame(frame, student_dets)
            except Exception as e:
                logger.warning(f"Background frame processing error: {e}")

            if self._should_retrain():
                try:
                    self.train_step()
                except Exception as e:
                    logger.warning(f"Background training cycle error: {e}")

    def _should_retrain(self) -> bool:
        with self._buffer_lock:
            buf_len = len(self._replay_buffer)
        if buf_len < self.min_samples_to_train:
            return False
        if self._samples_since_train < self.retrain_every_samples:
            return False
        if time.time() - self._last_train_time < self.retrain_interval_s:
            return False
        return True

    @staticmethod
    def _box_iou(b1: dict, b2: dict) -> float:
        x1 = max(b1["x"], b2["x"])
        y1 = max(b1["y"], b2["y"])
        x2 = min(b1["x"] + b1["w"], b2["x"] + b2["w"])
        y2 = min(b1["y"] + b1["h"], b2["y"] + b2["h"])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = b1["w"] * b1["h"] + b2["w"] * b2["h"] - inter
        return inter / union if union > 0 else 0.0

    def _extract_positive_patches(self, gray: np.ndarray, head: dict, count: int = 2) -> list:
        """Extract jittered 64x64 grayscale patches around a confirmed head with patch-relative bbox."""
        h, w = gray.shape[:2]
        x1 = max(0.0, head["x"])
        y1 = max(0.0, head["y"])
        x2 = min(float(w), head["x"] + head["w"])
        y2 = min(float(h), head["y"] + head["h"])
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 2 or bh <= 2:
            return []

        patches = []
        head_size = max(bw, bh, 16.0)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5

        for _ in range(count):
            crop_size = int(min(min(w, h), max(64.0, head_size * random.uniform(1.3, 2.6))))
            max_shift = max(0.0, (crop_size - head_size) * 0.35)
            crop_cx = cx + random.uniform(-max_shift, max_shift)
            crop_cy = cy + random.uniform(-max_shift, max_shift)

            px1 = int(max(0, min(w - crop_size, crop_cx - crop_size * 0.5)))
            py1 = int(max(0, min(h - crop_size, crop_cy - crop_size * 0.5)))
            px2 = min(w, px1 + crop_size)
            py2 = min(h, py1 + crop_size)

            crop = gray[py1:py2, px1:px2]
            if crop.size == 0:
                continue

            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            rel_x1 = max(0.0, min(1.0, (x1 - px1) / pw))
            rel_y1 = max(0.0, min(1.0, (y1 - py1) / ph))
            rel_x2 = max(rel_x1, min(1.0, (x2 - px1) / pw))
            rel_y2 = max(rel_y1, min(1.0, (y2 - py1) / ph))

            patch_64 = cv2.resize(crop, (64, 64))
            patches.append((patch_64, [rel_x1, rel_y1, rel_x2 - rel_x1, rel_y2 - rel_y1], 1.0))

        return patches

    def _extract_negative_patches(self, gray: np.ndarray, avoid_heads: list, count: int = 2) -> list:
        """Extract background 64x64 patches that do not overlap any confirmed head."""
        h, w = gray.shape[:2]
        patches = []
        for _ in range(count * 8):
            if len(patches) >= count:
                break
            crop_size = min(w, h, random.choice([64, 96, 128]))
            px1 = random.randint(0, max(0, w - crop_size))
            py1 = random.randint(0, max(0, h - crop_size))
            px2 = px1 + crop_size
            py2 = py1 + crop_size

            overlaps = any(
                not (px2 <= hd["x"] or px1 >= hd["x"] + hd["w"] or py2 <= hd["y"] or py1 >= hd["y"] + hd["h"])
                for hd in avoid_heads
            )
            if overlaps:
                continue

            crop = gray[py1:py2, px1:px2]
            if crop.size == 0 or np.mean(crop) < 15:
                continue
            patches.append((cv2.resize(crop, (64, 64)), [0.0, 0.0, 0.0, 0.0], 0.0))

        return patches

    def process_frame(self, frame: np.ndarray, student_detections: list = None) -> int:
        """
        Analyze one live frame with the teacher + LLM consensus + Free Fire damage colors
        (red damage = head hit, white damage = body hit) and enqueue training patches.
        Returns number of new patch samples added.
        """
        self.total_frames_analyzed += 1
        h_img, w_img = frame.shape[:2]
        roi_center = (w_img * 0.5, h_img * 0.5)

        damage = self.damage_detector.analyze_damage(
            frame, self._prev_frame, center=roi_center
        )
        self._prev_frame = frame.copy()

        confirmed_heads, analysis, decision = self.oracle.confirm_heads(frame)
        self.last_confirmed_heads = confirmed_heads
        self.last_llm_reasoning = decision.get("reasoning", "")

        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        new_patches = []

        # Explicitly train CNN to reject the player's own foreground character head (multi-scale hard negative)
        for self_hd in getattr(self.oracle, "_last_self_heads", []):
            raw_self = self._extract_positive_patches(gray, self_hd, count=2)
            for p, _, _ in raw_self:
                new_patches.append((p, [0.0, 0.0, 0.0, 0.0], 0.0))

        # Red damage = confirmed Free Fire headshot feedback
        if damage["hit_type"] == "head" and damage["head_damage_center"] is not None:
            self.total_red_headshots += 1
            rx, ry = damage["head_damage_center"]
            # If oracle didn't already confirm a head near red damage, synthesize a head box at the flash
            near_confirmed = any(
                math.hypot(hd["x"] + hd["w"] * 0.5 - rx, hd["y"] + hd["h"] * 0.5 - ry) < 65.0
                for hd in confirmed_heads
            )
            if not near_confirmed and ScreenCapture.HEAD_ZONE_TOP * 0.5 <= ry <= ScreenCapture.HEAD_ZONE_BOTTOM * 1.1:
                box_sz = 34.0
                confirmed_heads = list(confirmed_heads) + [{
                    "x": max(0.0, rx - box_sz * 0.5),
                    "y": max(0.0, ry - box_sz * 0.5),
                    "w": box_sz,
                    "h": box_sz,
                    "confidence": 0.95,
                    "is_head": True,
                    "from_red_damage": True,
                }]
                self.last_confirmed_heads = confirmed_heads
            if self.llm_controller is not None and self.llm_controller.state.shots_fired > 0:
                self.llm_controller.record_hit(True, hit_type="head")

        # White damage = Free Fire body hit -> add hard negative at body flash & lift LLM aim
        elif damage["hit_type"] == "body" and damage["body_damage_center"] is not None:
            self.total_white_bodyshots += 1
            bx, by = damage["body_damage_center"]
            px1 = max(0, min(w_img - 64, int(bx - 32)))
            py1 = max(0, min(h_img - 64, int(by - 32)))
            body_crop = gray[py1:py1 + 64, px1:px1 + 64]
            if body_crop.size > 0:
                new_patches.append((cv2.resize(body_crop, (64, 64)), [0.0, 0.0, 0.0, 0.0], 0.0))
            if self.llm_controller is not None and self.llm_controller.state.shots_fired > 0:
                self.llm_controller.record_hit(True, hit_type="body")

        if not confirmed_heads:
            if new_patches:
                with self._buffer_lock:
                    self._replay_buffer.extend(new_patches)
                self.total_samples_collected += len(new_patches)
                self._samples_since_train += len(new_patches)
                return len(new_patches)
            # Periodically mine pure background negatives if we already have positive examples
            with self._buffer_lock:
                has_positives = any(s[2] > 0.5 for s in self._replay_buffer)
            if has_positives and self.total_frames_analyzed % 5 == 0:
                negs = self._extract_negative_patches(gray, [], count=1)
                if negs:
                    with self._buffer_lock:
                        self._replay_buffer.extend(negs)
                    self.total_samples_collected += len(negs)
                    self._samples_since_train += len(negs)
                    return len(negs)
            return 0

        self.total_heads_confirmed += len(confirmed_heads)
        student_dets = student_detections or []

        for head in confirmed_heads:
            # Oversample heads confirmed by red damage or missed by the student CNN
            student_matched = any(self._box_iou(head, s) > 0.35 for s in student_dets)
            if head.get("from_red_damage") or damage["hit_type"] == "head":
                pos_count = 4
            else:
                pos_count = 2 if student_matched else 3
            new_patches.extend(self._extract_positive_patches(gray, head, count=pos_count))

        # Balance each positive batch with background negatives (and false-positive student boxes)
        for s_det in student_dets:
            if not any(self._box_iou(s_det, hd) > 0.1 for hd in confirmed_heads):
                h_img, w_img = gray.shape[:2]
                sx1 = max(0, min(w_img, int(s_det["x"])))
                sy1 = max(0, min(h_img, int(s_det["y"])))
                sx2 = max(0, min(w_img, int(s_det["x"] + s_det["w"])))
                sy2 = max(0, min(h_img, int(s_det["y"] + s_det["h"])))
                if sx2 > sx1 + 4 and sy2 > sy1 + 4:
                    fp_crop = cv2.resize(gray[sy1:sy2, sx1:sx2], (64, 64))
                    new_patches.append((fp_crop, [0.0, 0.0, 0.0, 0.0], 0.0))

        neg_needed = max(1, len(confirmed_heads) * 2)
        new_patches.extend(self._extract_negative_patches(gray, confirmed_heads, count=neg_needed))

        if new_patches:
            with self._buffer_lock:
                self._replay_buffer.extend(new_patches)
            self.total_samples_collected += len(new_patches)
            self._samples_since_train += len(new_patches)

        if self.save_disk_frames and confirmed_heads:
            self._persist_rolling_frame(frame, confirmed_heads)

        return len(new_patches)

    def record_verified_shot(self, frame_rgb: np.ndarray, target_box: dict, is_headshot: bool) -> int:
        """
        Immediately train on a bullet outcome observed during live player firing:
        - is_headshot=True  (red damage): oversamples verified head patches + saves clean frame.
        - is_headshot=False (white damage): adds hard-negative body patch so CNN avoids body hits.
        """
        if frame_rgb is None or target_box is None:
            return 0
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        h_img, w_img = gray.shape[:2]
        patches = []

        if is_headshot:
            self.total_red_headshots += 1
            self.total_heads_confirmed += 1
            patches.extend(self._extract_positive_patches(gray, target_box, count=5))
            patches.extend(self._extract_negative_patches(gray, [target_box], count=2))
            if self.save_disk_frames:
                self._persist_rolling_frame(frame_rgb, [target_box])
        else:
            self.total_white_bodyshots += 1
            bx = target_box["x"] + target_box.get("w", 32.0) * 0.5
            by = target_box["y"] + target_box.get("h", 32.0) * 0.5
            px1 = max(0, min(w_img - 64, int(bx - 32)))
            py1 = max(0, min(h_img - 64, int(by - 32)))
            crop = gray[py1:py1 + 64, px1:px1 + 64]
            if crop.size > 0:
                patches.append((cv2.resize(crop, (64, 64)), [0.0, 0.0, 0.0, 0.0], 0.0))

        if patches:
            with self._buffer_lock:
                self._replay_buffer.extend(patches)
            self.total_samples_collected += len(patches)
            self._samples_since_train += len(patches)
        return len(patches)

    def _persist_rolling_frame(self, frame_rgb: np.ndarray, confirmed_heads: list):
        """Persist a rolling window of clean auto-labeled frames to disk."""
        h, w = frame_rgb.shape[:2]
        slot = self._disk_frame_idx % self.max_disk_frames
        self._disk_frame_idx += 1

        fname = f"auto_{slot:04d}.png"
        fpath = os.path.join(self.data_dir, "frames", fname)
        cv2.imwrite(fpath, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

        rel_img = f"frames/{fname}"
        # Remove stale entries pointing to this overwritten slot
        self._disk_annotations = deque(
            [a for a in self._disk_annotations if a["image_path"] != rel_img],
            maxlen=self.max_disk_frames * 3,
        )
        for hd in confirmed_heads:
            self._disk_annotations.append({
                "image_path": rel_img,
                "bbox": [
                    round(hd["x"] / w, 4),
                    round(hd["y"] / h, 4),
                    round(hd["w"] / w, 4),
                    round(hd["h"] / h, 4),
                ],
                "label": 1,
                "source": "auto_llm_oracle",
            })

        ann_path = os.path.join(self.data_dir, "annotations.json")
        with open(ann_path, "w") as f:
            json.dump(list(self._disk_annotations), f, indent=2)

    def train_step(self) -> float:
        """Train a shadow HeadDetectorCNN on the replay buffer and hot-swap weights."""
        with self._buffer_lock:
            snapshot = list(self._replay_buffer)

        if len(snapshot) < self.min_samples_to_train:
            return None

        # Clone current live CNN weights into shadow model so live inference is never disturbed
        shadow_model = HeadDetectorCNN()
        with self.head_detector._model_lock:
            shadow_model.load_state_dict(copy.deepcopy(self.head_detector.model.state_dict()))

        trainer = HeadDetectionTrainer(shadow_model, device="cpu", learning_rate=0.0008)

        # Stratified train/val split when enough balanced samples exist
        pos_idx = [i for i, s in enumerate(snapshot) if s[2] > 0.5]
        neg_idx = [i for i, s in enumerate(snapshot) if s[2] <= 0.5]
        val_loader = None

        if len(pos_idx) >= 3 and len(neg_idx) >= 3 and len(snapshot) >= 12:
            random.shuffle(pos_idx)
            random.shuffle(neg_idx)
            pv = max(1, int(0.2 * len(pos_idx)))
            nv = max(1, int(0.2 * len(neg_idx)))
            val_set = set(pos_idx[:pv] + neg_idx[:nv])
            train_samples = [s for i, s in enumerate(snapshot) if i not in val_set]
            val_samples = [snapshot[i] for i in val_set]
            train_ds = PatchReplayDataset(train_samples, augment=True)
            val_ds = PatchReplayDataset(val_samples, augment=False)
            val_loader = torch.utils.data.DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
        else:
            train_ds = PatchReplayDataset(snapshot, augment=True)

        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=min(16, len(train_ds)), shuffle=True, num_workers=0
        )

        best_state = copy.deepcopy(shadow_model.state_dict())
        best_metric = float("inf")
        best_val_acc = 0.0
        for epoch in range(1, self.epochs_per_cycle + 1):
            train_loss = trainer.train_epoch(train_loader, epoch)
            metric = trainer.validate_epoch(val_loader) if val_loader else train_loss
            val_acc = 1.0
            if val_loader is not None:
                shadow_model.eval()
                corr, tot = 0, 0
                with torch.no_grad():
                    for vp, _, vl in val_loader:
                        logits = shadow_model(vp)[:, 4]
                        preds = (torch.sigmoid(logits) >= 0.5).float()
                        corr += (preds == vl).sum().item()
                        tot += vl.size(0)
                val_acc = corr / max(1, tot)
            if metric <= best_metric:
                best_metric = metric
                best_val_acc = val_acc
                best_state = copy.deepcopy(shadow_model.state_dict())

        self.last_loss = best_metric
        self.last_val_acc = best_val_acc
        self.best_val_acc = max(self.best_val_acc, best_val_acc)

        # Quality gate: only hot-reload & persist weights if accuracy >= 80% or loss beats baseline
        should_deploy = (val_loader is None) or (best_val_acc >= 0.80) or (best_metric <= self._best_model_loss * 1.10)
        if should_deploy:
            self._best_model_loss = min(self._best_model_loss, best_metric)
            parent_dir = os.path.dirname(self.save_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            torch.save(best_state, self.save_path)
            self.head_detector.load_state_dict_safe(best_state)
            deploy_msg = f"Weights hot-reloaded (Val Acc: {best_val_acc:.1%})"
            if self.llm_controller is not None:
                from config import HeadDetection
                self.llm_controller.calibrate_strategy_from_validation(
                    shadow_model,
                    val_loader,
                    device="cpu",
                    base_conf_threshold=HeadDetection.CONFIDENCE_THRESHOLD,
                    val_acc=best_val_acc,
                )
                if hasattr(self.head_detector, "apply_llm_strategy"):
                    self.head_detector.apply_llm_strategy(self.llm_controller)
        else:
            deploy_msg = f"Skipped hot-reload (Val Acc {best_val_acc:.1%} < 80% gate)"

        if self.llm_controller is not None:
            self.llm_controller.save_strategy()

        self._last_train_time = time.time()
        self._samples_since_train = 0
        self.training_cycles += 1
        logger.info(
            f"Background training cycle #{self.training_cycles} complete | "
            f"Samples: {len(snapshot)} | Best Loss: {best_metric:.4f} | {deploy_msg}"
        )
        return best_metric

    def get_stats(self) -> dict:
        with self._buffer_lock:
            buf_len = len(self._replay_buffer)
        total_dmg = self.total_red_headshots + self.total_white_bodyshots
        hs_rate = (self.total_red_headshots / total_dmg) if total_dmg > 0 else (
            self.llm_controller.get_headshot_success_rate() if self.llm_controller is not None else 0.0
        )
        return {
            "frames_analyzed": self.total_frames_analyzed,
            "heads_confirmed": self.total_heads_confirmed,
            "red_headshots": self.total_red_headshots,
            "white_bodyshots": self.total_white_bodyshots,
            "headshot_rate": hs_rate,
            "val_acc": self.last_val_acc,
            "best_val_acc": self.best_val_acc,
            "buffer_samples": buf_len,
            "total_samples": self.total_samples_collected,
            "training_cycles": self.training_cycles,
            "last_loss": self.last_loss,
            "llm_reasoning": self.last_llm_reasoning,
        }


class AutoLiveTrainingRunner:
    """Standalone background auto-trainer while Free Fire gameplay is running."""

    def __init__(self, debug: bool = False, interval_s: float = 15.0,
                 epochs: int = 8, save_path: str = "models/head_detector.pth"):
        self.debug = debug
        self.capture = ScreenCaptureEngine(strict_window=True)
        self.head_detector = HeadDetectionEngine()
        if os.path.exists(save_path):
            self.head_detector.load_model(save_path)
        self.llm_controller = LLMDecisionEngine()
        self.trainer = BackgroundLiveTrainer(
            head_detector=self.head_detector,
            llm_controller=self.llm_controller,
            save_path=save_path,
            retrain_interval_s=interval_s,
            epochs_per_cycle=epochs,
        )
        self._running = False

    def start(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        )
        print("=" * 60)
        print("  AUTOMATED BACKGROUND LIVE TRAINING")
        print("  Zero screenshots or manual annotation needed")
        print("=" * 60)
        print("Just play Free Fire normally; press Ctrl+C (or 'q' in debug window) to stop.\n")

        self._running = True
        self.trainer.start()
        last_status_time = 0.0

        try:
            while self._running:
                if not self.capture.is_hd_player_foreground():
                    time.sleep(0.2)
                    continue

                frame = self.capture.capture_frame()
                if frame is None or not self.capture.is_in_battle_world(frame, is_rgb=True):
                    if self.debug:
                        self._show_debug(None, [])
                    time.sleep(0.2)
                    continue

                student_dets = self.head_detector.detect_heads(
                    frame, ScreenCapture.WINDOW_WIDTH, ScreenCapture.WINDOW_HEIGHT
                )
                self.trainer.submit_frame(frame, student_dets)

                now = time.time()
                if now - last_status_time >= 5.0:
                    stats = self.trainer.get_stats()
                    loss_str = f"{stats['last_loss']:.4f}" if stats["last_loss"] is not None else "N/A"
                    logger.info(
                        f"Live Auto-Train | Frames: {stats['frames_analyzed']} | "
                        f"Confirmed Heads: {stats['heads_confirmed']} | "
                        f"Buffer: {stats['buffer_samples']} | "
                        f"Cycles: {stats['training_cycles']} | Loss: {loss_str}"
                    )
                    last_status_time = now

                if self.debug:
                    self._show_debug(frame, student_dets)

                target_fps = max(30, int(getattr(ScreenCapture, "CAPTURE_FPS", 60)))
                time.sleep(1.0 / target_fps)
        except KeyboardInterrupt:
            print("\nStopping automated live training...")
        finally:
            self.stop()

    def _show_debug(self, frame: np.ndarray, student_dets: list):
        if frame is None:
            display = self.capture.make_waiting_frame(bgr=True)
        else:
            display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            for det in student_dets:
                x, y, w, h = int(det["x"]), int(det["y"]), int(det["w"]), int(det["h"])
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            for hd in self.trainer.last_confirmed_heads:
                x, y, w, h = int(hd["x"]), int(hd["y"]), int(hd["w"]), int(hd["h"])
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 255), 2)

        stats = self.trainer.get_stats()
        cv2.putText(
            display,
            f"HD-Player Only | Cycles: {stats['training_cycles']} | Buffer: {stats['buffer_samples']}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Automated Live Training", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self._running = False

    def stop(self):
        self._running = False
        self.trainer.stop()
        self.capture.release()
        if self.debug:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Automated Background Live Gameplay Trainer")
    parser.add_argument("--debug", action="store_true", help="Show debug overlay window")
    parser.add_argument("--interval", type=float, default=15.0, help="Seconds between background retrain cycles")
    parser.add_argument("--epochs", type=int, default=8, help="Epochs per background retrain cycle")
    parser.add_argument("--save_path", type=str, default="models/head_detector.pth", help="Output CNN weights path")
    args = parser.parse_args()

    runner = AutoLiveTrainingRunner(
        debug=args.debug,
        interval_s=args.interval,
        epochs=args.epochs,
        save_path=args.save_path,
    )
    runner.start()


if __name__ == "__main__":
    main()
