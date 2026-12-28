"""
Head Detection Model for Free Fire
CNN-based model trained to detect enemy heads in Free Fire gameplay
Uses a lightweight architecture for real-time inference on MSI Game Booster
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
"""
import logging
import os
import threading
import cv2
import numpy as np
import torch
import torch.nn as nn
from config import FreeFireSpecific, HeadDetection

logger = logging.getLogger("AimAssist.HeadDetector")


def is_in_battle_world(frame: np.ndarray, is_rgb: bool = True) -> bool:
    """
    Verify Free Fire MAX is inside the active Battle World (BR Ranked / CS Ranked /
    Lone Wolf / Training Grounds) rather than Lobby, Guild menu, Store, or Loading screen.
    """
    if frame is None or frame.size == 0:
        return False
    h, w = frame.shape[:2]
    if w < 320 or h < 240:
        return False
    code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
    gray = cv2.cvtColor(frame, code)

    mm = gray[int(h * 0.01):int(h * 0.14), int(w * 0.005):int(w * 0.09)]
    mm_edge = float(np.mean(cv2.Canny(mm, 60, 150) > 0))

    hp = gray[int(h * 0.04):int(h * 0.13), int(w * 0.35):int(w * 0.60)]
    hp_edge = float(np.mean(cv2.Canny(hp, 60, 150) > 0))

    rb = gray[int(h * 0.52):int(h * 0.92), int(w * 0.78):int(w * 0.99)]
    rb_edge = float(np.mean(cv2.Canny(rb, 60, 150) > 0))

    wp = gray[int(h * 0.81):int(h * 0.92), int(w * 0.40):int(w * 0.56)]
    wp_dark = float(np.mean(wp < 65))
    wp_edge = float(np.mean(cv2.Canny(wp, 60, 150) > 0))

    has_minimap = mm_edge >= 0.035
    has_combat_hud = (rb_edge >= 0.007 or hp_edge >= 0.012)
    has_weapon_hud = (0.28 <= wp_dark <= 0.81) and (wp_edge >= 0.045)
    return bool(has_minimap and has_combat_hud and has_weapon_hud)


def is_self_character(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_w: int,
    frame_h: int,
    clipped_bottom: bool = False,
) -> bool:
    """
    Detect whether a person bounding box belongs to the player's own 3rd-person
    foreground character in Free Fire (over-the-left-shoulder camera), top-left HUD,
    or a knocked/flat body on the floor.
    """
    if frame_w <= 0 or frame_h <= 0:
        return False
    xc = ((x1 + x2) * 0.5) / frame_w
    bw = (x2 - x1) / frame_w
    bh = (y2 - y1) / frame_h
    yt = y1 / frame_h
    yb = y2 / frame_h

    # Top-left minimap / avatar HUD corner
    if (x2 / frame_w) <= 0.15 and (y2 / frame_h) <= 0.24:
        return True
    # Standing, running (with extended rifle), crouching, or jumping TPS foreground self
    if (0.22 <= xc <= 0.490) and (0.28 <= yt <= 0.66) and (yb >= 0.74) and (0.20 <= bh <= 0.68) and (bw <= 0.34):
        return True
    # Foreground character clipped at bottom of a zoomed crosshair/horizon crop
    if clipped_bottom and (0.22 <= xc <= 0.495) and (0.30 <= yt <= 0.65) and (bw <= 0.34):
        return True
    # Large far-left lobby/avatar/foreground character
    if (xc < 0.16) and (bh >= 0.30) and (bw <= 0.22):
        return True
    # Knocked/lying body on the ground (wider in pixels than tall & low height near mid-lower frame)
    if ((x2 - x1) > (y2 - y1) * 1.05) and (bh <= 0.22) and (yt >= 0.48):
        return True
    return False


class HeadDetectorCNN(nn.Module):
    """
    Lightweight CNN for detecting heads in Free Fire
    
    Architecture:
    - Input: 64x64 grayscale patches
    - Outputs: [x, y, w, h] bounding box + confidence score
    - Optimized for speed on CPU (MSI Game Booster may not have GPU for Python)
    """
    
    def __init__(self):
        super().__init__()
        
        # Feature extraction blocks
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.MaxPool2d(2),  # 64x64 -> 32x32
            nn.Dropout2d(0.1),
        )
        
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Dropout2d(0.1),
        )
        
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
            nn.Dropout2d(0.1),
        )
        
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),  # 8x8 -> 4x4
        )
        
        # Detection head
        self.detector = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 5),  # x, y, w, h, confidence
        )
    
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)
        x = self.detector(x)
        return x


class HeadDetectionEngine:
    """
    Processes frames through the CNN (or optional YOLOv8) head detection model
    Returns detected heads with bounding boxes
    """
    
    def __init__(self, model_path=None, use_hybrid: bool = True):
        self.device = torch.device("cpu")
        self.model = HeadDetectorCNN().to(self.device)
        self.model.eval()
        self.yolo_model = None
        self._person_proposer = None
        self._proposer_imgsz = 320
        self._traced_cnn = None
        self._hybrid_frame_idx = 0
        self._cached_self_boxes = []
        self.use_hybrid = use_hybrid
        self.backend = "cnn"
        self._model_lock = threading.RLock()
        
        if model_path:
            self.load_model(model_path)
        
        self.detection_params = HeadDetection()
        self.ff_params = FreeFireSpecific()
        self._head_history = {}  # Track detected heads over frames
        self._detection_count = 0
        self._learned_head_ratio = None
        self._confidence_bias = 0.0
        self.apply_llm_strategy()

    def apply_llm_strategy(self, llm_controller=None):
        """Sync learned head-ratio & confidence bias from LLMDecisionEngine or models/llm_strategy.json."""
        if llm_controller is not None:
            ratio = getattr(llm_controller, "_learned_head_ratio", None)
            bias = getattr(llm_controller, "_confidence_bias", 0.0)
            if ratio is not None:
                self._learned_head_ratio = max(0.10, min(0.22, float(ratio)))
            self._confidence_bias = max(-0.10, min(0.15, float(bias)))
            return
        strat_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "llm_strategy.json")
        if os.path.exists(strat_path):
            try:
                import json
                with open(strat_path, "r") as f:
                    data = json.load(f)
                if "learned_head_ratio" in data:
                    self._learned_head_ratio = max(0.10, min(0.22, float(data["learned_head_ratio"])))
                if "confidence_bias" in data:
                    self._confidence_bias = max(-0.10, min(0.15, float(data["confidence_bias"])))
            except Exception:
                pass

    def _ensure_person_proposer(self):
        """Lazily load fast ONNX yolov8n_320 (~9ms / 110 FPS) or fallback yolov8n.pt."""
        if not self.use_hybrid or self._person_proposer is False:
            return None
        if self._person_proposer is not None:
            return self._person_proposer
        base_dir = os.path.dirname(os.path.abspath(__file__))
        onnx_path = os.path.join(base_dir, "models", "yolov8n_320.onnx")
        yolo_path = os.path.join(base_dir, "yolov8n.pt")
        try:
            from ultralytics import YOLO
            if os.path.exists(onnx_path):
                self._person_proposer = YOLO(onnx_path, task="detect")
                self._proposer_imgsz = 320
                logger.info("Fast ONNX YOLOv8n_320 + CNN head detector enabled (~9ms/frame)")
                return self._person_proposer
            if os.path.exists(yolo_path):
                self._person_proposer = YOLO(yolo_path)
                self._proposer_imgsz = 320
                logger.info("Fast YOLOv8n_320 + CNN head detector enabled")
                return self._person_proposer
        except Exception:
            pass
        self._person_proposer = False
        return None
    
    def load_model(self, path: str):
        """Load trained model weights (.pth CNN or .pt YOLOv8)"""
        if path.endswith(".pt"):
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(path)
                self.backend = "yolo"
                logger.info(f"YOLOv8 head detection model loaded from {path}")
                return
            except Exception as e:
                logger.warning(f"Could not load YOLO model from {path}: {e}")
                self.backend = "cnn"

        try:
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            self.load_state_dict_safe(state_dict)
            logger.info(f"Head detection model loaded from {path}")
        except Exception as e:
            logger.warning(f"Could not load model from {path}: {e}")
            logger.info("Using default (untrained) model weights")

    def load_state_dict_safe(self, state_dict: dict):
        """Thread-safe hot-swap of CNN weights during live inference."""
        with self._model_lock:
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self._traced_cnn = None
            self.backend = "cnn"
    
    def save_model(self, path: str):
        """Save trained model weights"""
        torch.save(self.model.state_dict(), path)
        logger.info(f"Model saved to {path}")
    
    def preprocess_frame(self, frame: np.ndarray, patch_size: int = 64) -> torch.Tensor:
        """
        Preprocess a frame into model input
        
        Converts to grayscale, resizes to patch_size, normalizes
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        
        # Resize to model input size
        gray = cv2.resize(gray, (patch_size, patch_size))
        
        # Normalize to [0, 1]
        gray = gray.astype(np.float32) / 255.0
        
        # Add channel dimension and convert to tensor
        tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        tensor = tensor.to(self.device)
        
        return tensor
    
    def detect_heads(self, frame: np.ndarray, image_width: int, image_height: int,
                     crosshair_pos: tuple = None) -> list:
        """
        Detect heads centered around the crosshair using 2x crosshair magnification
        plus full-frame self/close-range check.

        Returns: List of detected heads as {x, y, w, h, confidence}
        """
        if self.backend == "yolo" and self.yolo_model is not None:
            return self._detect_heads_yolo(frame)

        proposer = self._ensure_person_proposer()
        if proposer is not None:
            return self._detect_heads_hybrid(frame, proposer, crosshair_pos=crosshair_pos)

        if not self.model:
            return []
        
        patches = []
        patch_positions = []
        patch_size = 64
        stride = 32  # Overlap between patches
        
        h, w = frame.shape[:2]
        from config import ScreenCapture
        y_start = max(0, min(h - patch_size, getattr(ScreenCapture, "HEAD_ZONE_TOP", 0)))
        y_end = max(y_start + patch_size, min(h, getattr(ScreenCapture, "HEAD_ZONE_BOTTOM", h)))
        
        # Create sliding window patches within the active head zone
        for y in range(y_start, max(y_start + 1, y_end - patch_size + 1), stride):
            for x in range(0, max(1, w - patch_size + 1), stride):
                patch = frame[y:y+patch_size, x:x+patch_size]
                if patch.shape[0] < patch_size or patch.shape[1] < patch_size:
                    continue
                
                # Skip very dark or very bright patches (likely not players)
                mean_val = np.mean(patch)
                if mean_val < 20 or mean_val > 240:
                    continue
                
                patches.append(patch)
                patch_positions.append((x, y))
        
        if not patches:
            return []
        
        # Batch process patches
        tensors = []
        for patch in patches:
            t = self.preprocess_frame(patch)
            tensors.append(t)
        
        batch = torch.cat(tensors, dim=0)
        
        # Inference (locked so background hot-reloads are atomic)
        with self._model_lock:
            with torch.no_grad():
                outputs = self.model(batch)
        
        # Parse outputs and filter
        detections = []
        conf_threshold = self.detection_params.CONFIDENCE_THRESHOLD
        
        for i, (output, (px, py)) in enumerate(zip(outputs, patch_positions)):
            raw = output.cpu().numpy()
            # Apply sigmoid so bbox coordinates and confidence stay in [0, 1]
            probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
            x, y, bw, bh, conf = probs
            
            if conf < conf_threshold:
                continue
            
            # Convert patch-relative coordinates to absolute frame coordinates
            abs_x = px + x * patch_size
            abs_y = py + y * patch_size
            abs_w = bw * patch_size
            abs_h = bh * patch_size
            
            # Filter by head size (Free Fire specific)
            if (abs_w < self.detection_params.MIN_HEAD_WIDTH or 
                abs_w > self.detection_params.MAX_HEAD_WIDTH or
                abs_h < self.detection_params.MIN_HEAD_HEIGHT or 
                abs_h > self.detection_params.MAX_HEAD_HEIGHT):
                continue
            
            detections.append({
                "x": float(abs_x),
                "y": float(abs_y),
                "w": float(abs_w),
                "h": float(abs_h),
                "confidence": float(conf),
                "patch_index": i,
            })
        
        # Apply Non-Maximum Suppression
        detections = self._nms(detections, self.detection_params.NMS_IOU)
        
        # Update detection history
        self._detection_count += len(detections)
        
        logger.debug(f"Found {len(detections)} heads in frame (total detections: {self._detection_count})")
        
        return detections

    def _detect_heads_yolo(self, frame: np.ndarray) -> list:
        """Detect heads using a trained YOLOv8 model (or COCO person upper-zone fallback)"""
        results = self.yolo_model(frame, verbose=False)
        detections = []
        conf_threshold = self.detection_params.CONFIDENCE_THRESHOLD

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            names = getattr(result, "names", {}) or {}
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if conf < conf_threshold:
                    continue
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                cls_name = str(names.get(cls_id, "")).lower()
                if cls_name == "person":
                    # Upper 22% of person bounding box corresponds to head region
                    y2 = y1 + (y2 - y1) * 0.22
                detections.append({
                    "x": x1,
                    "y": y1,
                    "w": max(1.0, x2 - x1),
                    "h": max(1.0, y2 - y1),
                    "confidence": conf,
                })

        detections = self._nms(detections, self.detection_params.NMS_IOU)
        self._detection_count += len(detections)
        return detections

    def _detect_heads_hybrid(self, frame: np.ndarray, proposer, crosshair_pos: tuple = None) -> list:
        """
        Single-pass ultra-fast (~9ms / 110 FPS) crosshair-locked hybrid detection:
        - Every frame runs ONE 320px ONNX pass (`classes=[0]`, person only):
          - Frames 1..3: tight crosshair-centered crop (40% x 50% around crosshair) for
            maximum resolution & instant head detection on your crosshair.
          - Every 4th frame: wider crosshair-centered window (66% x 86%) to refresh
            self-character exclusion bounds & catch very close large enemies.
        - Traced HeadDetectorCNN refines head boxes in <1ms.
        """
        h_img, w_img = frame.shape[:2]
        base_ratio = (
            self._learned_head_ratio
            if self._learned_head_ratio is not None
            else self.ff_params.HEADZONE_HEIGHT_RATIO
        )
        head_ratio = max(0.12, min(0.22, float(base_ratio)))
        filter_self = getattr(self.ff_params, "SELF_FILTER_ENABLED", True)
        crosshair_only = getattr(self.ff_params, "CROSSHAIR_ONLY_VIEW", True)
        imgsz = getattr(self, "_proposer_imgsz", 320)

        ch_x = float(crosshair_pos[0]) if crosshair_pos is not None else w_img * 0.5
        ch_y = float(crosshair_pos[1]) if crosshair_pos is not None else h_img * 0.5

        self._hybrid_frame_idx += 1
        use_wide_pass = (not crosshair_only) or (self._hybrid_frame_idx % 4 == 1)

        if crosshair_only and w_img >= 320 and h_img >= 240:
            if use_wide_pass:
                rw, rh = max(420, int(w_img * 0.76)), max(320, int(h_img * 0.88))
                conf_thr = 0.14
            else:
                rw, rh = max(260, int(w_img * 0.24)), max(220, int(h_img * 0.32))
                conf_thr = 0.14
            ox = max(0, min(w_img - rw, int(ch_x - rw * 0.5)))
            oy = max(0, min(h_img - rh, int(ch_y - rh * 0.5)))
            crop = frame[oy:min(h_img, oy + rh), ox:min(w_img, ox + rw)]
        else:
            ox, oy = 0, 0
            crop = frame
            conf_thr = 0.14

        if crop.size == 0:
            return []

        res = proposer(crop, imgsz=imgsz, conf=conf_thr, classes=[0], verbose=False)
        raw_people = []
        if use_wide_pass:
            new_self = []

        for result in res:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf[0])
                bx1, by1, bx2, by2 = map(float, box.xyxy[0])
                x1, y1, x2, y2 = ox + bx1, oy + by1, ox + bx2, oy + by2
                clipped_bottom = (oy + crop.shape[0] < h_img - 4) and (by2 >= crop.shape[0] - 6)
                if filter_self and is_self_character(x1, y1, x2, y2, w_img, h_img, clipped_bottom=clipped_bottom):
                    if use_wide_pass and not new_self:
                        new_self.append((x1, y1, x2, y2))
                    continue
                if not use_wide_pass and self._cached_self_boxes:
                    cand_area = max(1.0, (x2 - x1) * (y2 - y1))
                    cand_h = max(1.0, y2 - y1)
                    is_cached_self = False
                    for (sx1, sy1, sx2, sy2) in self._cached_self_boxes:
                        self_h = max(1.0, sy2 - sy1)
                        # Distant/small enemies near the player's rifle barrel cannot be the foreground self body
                        if cand_h < self_h * 0.40:
                            continue
                        inter = max(0.0, min(x2, sx2) - max(x1, sx1)) * max(0.0, min(y2, sy2) - max(y1, sy1))
                        if (inter / cand_area) >= 0.45:
                            is_cached_self = True
                            break
                    if is_cached_self:
                        continue
                raw_people.append((x1, y1, x2, y2, conf))

        if use_wide_pass:
            self._cached_self_boxes = new_self

        detections = []
        for (x1, y1, x2, y2, yolo_conf) in raw_people:
            bw = x2 - x1
            bh = y2 - y1
            if bw < 6 or bh < 14:
                continue

            # Tight headshot-only proportions (short vs medium vs long range)
            bh_norm = bh / max(1, h_img)
            if bh_norm >= 0.25:
                dist_head_ratio = min(0.17, head_ratio + 0.02)     # Short/close distance
            elif bh_norm >= 0.12:
                dist_head_ratio = min(0.155, head_ratio + 0.005)   # Medium distance
            else:
                dist_head_ratio = min(0.145, head_ratio)           # Long distance

            head_h = max(float(self.detection_params.MIN_HEAD_HEIGHT), bh * dist_head_ratio)
            head_w = max(float(self.detection_params.MIN_HEAD_WIDTH), min(bw * 0.60, head_h * 1.10))
            cx = (x1 + x2) * 0.5
            hx1 = max(0.0, cx - head_w * 0.5)
            hy1 = max(0.0, y1)
            hx2 = min(float(w_img), hx1 + head_w)
            hy2 = min(float(h_img), hy1 + head_h)

            # Score/refine with trained HeadDetectorCNN (acts as head verifier & chest/gloo-wall veto)
            pad_size = int(max(64.0, head_h * 3.0))
            rx1 = max(0, min(w_img - pad_size, int(cx - pad_size * 0.5)))
            ry1 = max(0, min(h_img - pad_size, int((hy1 + hy2) * 0.5 - pad_size * 0.5)))
            rx2 = min(w_img, rx1 + pad_size)
            ry2 = min(h_img, ry1 + pad_size)

            cnn_conf = 0.0
            if rx2 > rx1 + 8 and ry2 > ry1 + 8:
                roi = frame[ry1:ry2, rx1:rx2]
                tensor = self.preprocess_frame(roi)
                with self._model_lock:
                    if self._traced_cnn is None:
                        try:
                            self._traced_cnn = torch.jit.trace(
                                self.model, torch.zeros(1, 1, 64, 64, device=self.device)
                            )
                        except Exception:
                            self._traced_cnn = self.model
                    with torch.no_grad():
                        raw = self._traced_cnn(tensor)[0].cpu().numpy()
                probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
                px, py, pw, ph, cnn_conf = probs
                if cnn_conf >= 0.62:
                    rw, rh = rx2 - rx1, ry2 - ry1
                    cand_x1 = rx1 + px * rw
                    cand_y1 = ry1 + py * rh
                    cand_w = pw * rw
                    cand_h = ph * rh
                    if (self.detection_params.MIN_HEAD_WIDTH <= cand_w <= self.detection_params.MAX_HEAD_WIDTH and
                            self.detection_params.MIN_HEAD_HEIGHT <= cand_h <= self.detection_params.MAX_HEAD_HEIGHT):
                        geom_box = {"x": hx1, "y": hy1, "w": head_w, "h": head_h}
                        cnn_box = {"x": cand_x1, "y": cand_y1, "w": cand_w, "h": cand_h}
                        if self._calculate_iou(geom_box, cnn_box) >= 0.18:
                            hx1 = 0.45 * hx1 + 0.55 * cand_x1
                            hy1 = 0.45 * hy1 + 0.55 * cand_y1
                            hx2 = hx1 + 0.45 * head_w + 0.55 * cand_w
                            hy2 = hy1 + 0.45 * head_h + 0.55 * cand_h

            # Verify head box stays anchored strictly on the enemy's upper head (never torso or air)
            hw_out = max(float(self.detection_params.MIN_HEAD_WIDTH), hx2 - hx1)
            hh_out = max(float(self.detection_params.MIN_HEAD_HEIGHT), hy2 - hy1)
            out_cx = max(x1 + bw * 0.12, min(x1 + bw * 0.88, hx1 + hw_out * 0.5))
            out_cy = max(y1 + 1.0, min(y1 + bh * 0.24, hy1 + hh_out * 0.5))
            hx1 = max(0.0, out_cx - hw_out * 0.5)
            hy1 = max(0.0, out_cy - hh_out * 0.5)
            hx2 = min(float(w_img), hx1 + hw_out)
            hy2 = min(float(h_img), hy1 + hh_out)

            # Gate out non-head YOLO false positives while letting real custom skins pass when YOLO/CNN agree
            if cnn_conf < 0.22 and yolo_conf < 0.72:
                continue

            if yolo_conf >= 0.72:
                final_conf = max(0.45 * yolo_conf + 0.55 * float(cnn_conf), min(yolo_conf, 0.72))
            else:
                final_conf = 0.40 * yolo_conf + 0.60 * float(cnn_conf)

            eff_conf_thr = max(
                0.25,
                min(0.60, float(self.detection_params.CONFIDENCE_THRESHOLD) + float(self._confidence_bias)),
            )
            if final_conf < eff_conf_thr:
                continue

            detections.append({
                "x": float(hx1),
                "y": float(hy1),
                "w": float(max(float(self.detection_params.MIN_HEAD_WIDTH), hx2 - hx1)),
                "h": float(max(float(self.detection_params.MIN_HEAD_HEIGHT), hy2 - hy1)),
                "confidence": float(final_conf),
                "body_box": [float(x1), float(y1), float(bw), float(bh)],
            })

        detections = self._nms(detections, self.detection_params.NMS_IOU)
        self._detection_count += len(detections)
        return detections
    
    def _nms(self, detections: list, iou_threshold: float) -> list:
        """
        Non-Maximum Suppression to remove duplicate detections
        """
        if not detections:
            return []
        
        # Sort by confidence (highest first)
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        
        keep = []
        while detections:
            current = detections.pop(0)
            keep.append(current)
            
            # Calculate IoU, nearby head-center overlap, or torso sub-box inside same person body_box
            remaining = []
            cur_cx = current["x"] + current["w"] * 0.5
            cur_cy = current["y"] + current["h"] * 0.5
            min_sep = max(12.0, max(current["w"], current["h"]) * 0.9)
            cur_body = current.get("body_box")
            for det in detections:
                iou = self._calculate_iou(current, det)
                det_cx = det["x"] + det["w"] * 0.5
                det_cy = det["y"] + det["h"] * 0.5
                center_dist = ((cur_cx - det_cx) ** 2 + (cur_cy - det_cy) ** 2) ** 0.5
                inside_body = False
                if cur_body is not None:
                    bx, by, bw, bh = cur_body
                    if (bx - 6.0 <= det_cx <= bx + bw + 6.0) and (by <= det_cy <= by + bh + 6.0):
                        inside_body = True
                if iou < iou_threshold and center_dist >= min_sep and not inside_body:
                    remaining.append(det)
            detections = remaining
        
        return keep
    
    def _calculate_iou(self, box1: dict, box2: dict) -> float:
        """Calculate Intersection over Union between two boxes"""
        x1 = max(box1["x"], box2["x"])
        y1 = max(box1["y"], box2["y"])
        x2 = min(box1["x"] + box1["w"], box2["x"] + box2["w"])
        y2 = min(box1["y"] + box1["h"], box2["y"] + box2["h"])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = box1["w"] * box1["h"]
        area2 = box2["w"] * box2["h"]
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0
        return intersection / union
    
    def get_head_center(self, head: dict) -> tuple:
        """Get upper head-crown target point (headshot-only, stays clear of Free Fire chest magnetism)"""
        cx = head["x"] + head["w"] * 0.5
        cy = head["y"] + head["h"] * 0.38
        return (cx, cy)
    
    def is_head_in_view(self, head: dict, crosshair_x: int, crosshair_y: int, 
                        tolerance: int = 30) -> bool:
        """Check if head is within crosshair tolerance"""
        cx, cy = self.get_head_center(head)
        distance = ((cx - crosshair_x) ** 2 + (cy - crosshair_y) ** 2) ** 0.5
        return distance < tolerance
    
    def get_best_head_target(self, detections: list, crosshair_x: int, crosshair_y: int) -> dict:
        """
        Select the best head to aim at based on:
        1. Proximity to crosshair
        2. Confidence score
        3. Head size (larger = closer)
        """
        if not detections:
            return None
        
        scored = []
        for det in detections:
            cx, cy = self.get_head_center(det)
            distance = ((cx - crosshair_x) ** 2 + (cy - crosshair_y) ** 2) ** 0.5
            
            # Score: lower is better (favor crosshair proximity, don't bias toward huge foreground boxes)
            score = distance / max(0.2, det["confidence"])
            scored.append((score, det))
        
        scored.sort(key=lambda x: x[0])
        
        if scored:
            return scored[0][1]
        return None


class DamageColorDetector:
    """
    Detects Free Fire hit feedback colors in the target/crosshair ROI:
    - Red damage popup  -> Head hit ("head")
    - White damage popup -> Body hit ("body")
    """

    def __init__(self, roi_radius: int = 110, crosshair_mask_radius: int = 10):
        self.roi_radius = roi_radius
        self.crosshair_mask_radius = crosshair_mask_radius

    def analyze_damage(
        self,
        frame_rgb: np.ndarray,
        prev_frame_rgb: np.ndarray = None,
        center: tuple = None,
        roi_box: tuple = None,
    ) -> dict:
        """
        Inspect an RGB frame (and optional previous RGB frame) for red head damage
        or white body damage popups.

        Returns:
            {
                "hit_type": "head" | "body" | "none",
                "red_pixels": int,
                "white_pixels": int,
                "head_damage_center": (x, y) | None,
                "body_damage_center": (x, y) | None,
            }
        """
        h, w = frame_rgb.shape[:2]
        if roi_box is not None:
            x1 = max(0, int(roi_box[0]))
            y1 = max(0, int(roi_box[1]))
            x2 = min(w, int(roi_box[2]))
            y2 = min(h, int(roi_box[3]))
        else:
            cx = int(center[0]) if center is not None else w // 2
            cy = int(center[1]) if center is not None else h // 2
            x1 = max(0, cx - self.roi_radius)
            y1 = max(0, cy - self.roi_radius)
            x2 = min(w, cx + self.roi_radius)
            y2 = min(h, cy + self.roi_radius)

        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return {
                "hit_type": "none",
                "red_pixels": 0,
                "white_pixels": 0,
                "head_damage_center": None,
                "body_damage_center": None,
            }

        roi = frame_rgb[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

        # Temporal delta mask prevents static white crosshairs or static red props from triggering
        if prev_frame_rgb is not None and prev_frame_rgb.shape == frame_rgb.shape:
            prev_roi = prev_frame_rgb[y1:y2, x1:x2]
            diff = cv2.absdiff(roi, prev_roi)
            changed_mask = np.max(diff, axis=2) > 35
        else:
            changed_mask = np.ones(roi.shape[:2], dtype=bool)

        # Mask out the fixed center crosshair reticle if center is inside this ROI
        if center is not None:
            rel_cx = int(center[0]) - x1
            rel_cy = int(center[1]) - y1
            r = self.crosshair_mask_radius
            mx1, my1 = max(0, rel_cx - r), max(0, rel_cy - r)
            mx2, my2 = min(roi.shape[1], rel_cx + r), min(roi.shape[0], rel_cy + r)
            if mx2 > mx1 and my2 > my1:
                changed_mask[my1:my2, mx1:mx2] = False

        # Vivid red damage text (OpenCV HSV: H in [0..10] or [170..179], high S & V)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        red_hsv = ((h_ch <= 10) | (h_ch >= 170)) & (s_ch >= 130) & (v_ch >= 140)
        red_rgb = (roi[:, :, 0].astype(np.int16) - np.maximum(roi[:, :, 1], roi[:, :, 2]).astype(np.int16)) >= 70
        red_mask = red_hsv & red_rgb & changed_mask

        # Bright neutral white damage text (low S, very high V, newly flashed when prev_frame given)
        white_mask = (s_ch <= 35) & (v_ch >= 225) & changed_mask

        red_pixels = int(np.count_nonzero(red_mask))
        white_pixels = int(np.count_nonzero(white_mask))

        def _centroid(mask):
            ys, xs = np.where(mask)
            if len(xs) == 0:
                return None
            return (float(x1 + np.mean(xs)), float(y1 + np.mean(ys)))

        min_red = 8
        min_white = 12 if prev_frame_rgb is not None else 25

        head_center = _centroid(red_mask) if red_pixels >= min_red else None
        body_center = _centroid(white_mask) if white_pixels >= min_white else None

        if red_pixels >= min_red and red_pixels >= white_pixels * 0.4:
            hit_type = "head"
        elif white_pixels >= min_white:
            hit_type = "body"
        else:
            hit_type = "none"

        return {
            "hit_type": hit_type,
            "red_pixels": red_pixels,
            "white_pixels": white_pixels,
            "head_damage_center": head_center,
            "body_damage_center": body_center,
        }
