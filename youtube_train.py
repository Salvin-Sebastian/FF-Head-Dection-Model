"""
Automated YouTube Free Fire MAX PC Gameplay Harvester & Trainer
================================================================
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
Searches YouTube for unedited 16:9 Free Fire MAX PC/emulator gameplay videos,
downloads focused 720p combat segments, extracts diverse frames, auto-labels
enemy heads + hard negatives (self-character head, enemy chest, background props),
merges with local live captures, and fine-tunes HeadDetectorCNN with a strict
validation gate.

Usage:
    python youtube_train.py                       # One harvest + train cycle (default 3 videos)
    python youtube_train.py --max-videos 5        # Harvest up to 5 new videos
    python youtube_train.py --loop --interval-min 60  # Unattended continuous training while PC is on
"""
import argparse
import hashlib
import json
import logging
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

if platform.system() == "Android" or "com.termux" in sys.prefix:
    os.environ.setdefault("YOLO_CONFIG_DIR", os.path.expanduser("~/.config"))

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import FreeFireSpecific, HeadDetection
from head_detector import DamageColorDetector, HeadDetectorCNN, HeadDetectionEngine, is_in_battle_world, is_self_character
from llm_controller import LLMDecisionEngine
from train_model import FreeFireHeadDataset, HeadDetectionTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("AimAssist.YouTubeTrain")

_SKIP_TITLE_KEYWORDS = (
    "how to",
    "install",
    "download",
    "sensitivity",
    "settings",
    "panel",
    "regedit",
    "hack",
    "cheat",
    "script",
    "shorts",
    "#shorts",
    "montage",
    "velocity",
    "status",
    "edit",
    "bgmi",
    "pubg",
    "codm",
    "cod mobile",
    "call of duty",
    "valorant",
    "fortnite",
    "apex",
)

DEFAULT_QUERIES = [
    "free fire max br ranked full gameplay pc bluestacks no commentary",
    "free fire max cs ranked full match pc gameplay bluestacks",
    "free fire max solo vs squad br ranked full match pc gameplay",
    "free fire max 1v4 clutch pc gameplay bluestacks no commentary",
    "free fire max squad wipe full match pc gameplay bluestacks",
    "free fire max br ranked 1v4 clutch solo vs squad pc gameplay",
    "free fire max clash squad pc gameplay bluestacks",
    "free fire max lone wolf pc gameplay no commentary",
]


def _clean_title(title: str) -> str:
    return (title or "").encode("ascii", "ignore").decode("ascii").strip()


def _is_clean_pc_gameplay(entry: dict) -> bool:
    title = (entry.get("title") or "").lower()
    dur = entry.get("duration") or 0
    # Full BR/CS Ranked matches & 1v4 clutch/squad-wipe PC games (3 min to 90 min)
    if dur < 180 or dur > 5400:
        return False
    if any(bad in title for bad in _SKIP_TITLE_KEYWORDS):
        return False
    return True


def search_gameplay_videos(
    queries: list, max_candidates: int = 12, cookies_file: str = None, proxy: str = None
) -> list:
    """Search YouTube via yt-dlp without downloading and return clean PC gameplay entries."""
    import yt_dlp

    found = []
    seen_ids = set()
    opts = {"quiet": True, "extract_flat": True, "skip_download": True}
    if cookies_file and os.path.isfile(cookies_file):
        opts["cookiefile"] = cookies_file
    if proxy:
        opts["proxy"] = proxy
    with yt_dlp.YoutubeDL(opts) as ydl:
        for query in queries:
            try:
                info = ydl.extract_info(f"ytsearch{max_candidates}:{query}", download=False)
            except Exception as e:
                logger.warning(f"YouTube search failed for '{query}': {e}")
                continue
            for entry in info.get("entries", []) or []:
                vid = entry.get("id")
                if not vid or vid in seen_ids:
                    continue
                if _is_clean_pc_gameplay(entry):
                    seen_ids.add(vid)
                    found.append({
                        "id": vid,
                        "url": entry.get("url") or f"https://www.youtube.com/watch?v={vid}",
                        "title": _clean_title(entry.get("title", "")),
                        "duration": int(entry.get("duration") or 0),
                    })
    return found


def _summarize_ytdlp_error(raw_msg: str, max_len: int = 380) -> str:
    """Extract informative ERROR/WARNING lines from yt-dlp output without bug-report boilerplate."""
    cleaned_lines = []
    for line in (raw_msg or "").splitlines():
        line = re.sub(r";\s*please report this issue.*$", "", line, flags=re.IGNORECASE).strip()
        if not line:
            continue
        if line.startswith(("ERROR:", "WARNING:")) or "http error" in line.lower() or "403" in line:
            cleaned_lines.append(line)
    summary = " | ".join(cleaned_lines[-3:]) if cleaned_lines else (raw_msg or "").strip()
    return summary[-max_len:] if len(summary) > max_len else summary


def _build_ytdlp_download_attempts(cookies_file: str = None) -> list:
    """Ordered (label, cookie_path, extractor_args) attempts for YouTube cloud/local resilience."""
    has_cookies = bool(cookies_file and os.path.isfile(cookies_file))
    attempts = []
    if has_cookies:
        attempts.append(("with cookies", cookies_file, None))
        attempts.append(("with cookies + mweb/tv", cookies_file, "youtube:player-client=mweb,tv"))
        attempts.append(("without cookies + mweb/tv", None, "youtube:player-client=mweb,tv"))
    else:
        attempts.append(("without cookies", None, None))
        attempts.append(("without cookies + mweb/tv", None, "youtube:player-client=mweb,tv"))
    return attempts


def download_gameplay_segments(
    video: dict,
    out_dir: str,
    clip_seconds: int = 60,
    segments_per_video: int = 3,
    cookies_file: str = None,
    status_out: dict = None,
    proxy: str = None,
) -> list:
    """
    Download multiple 720p landscape combat slices across a long BR/CS Ranked video
    (early, mid-game, and endgame zones) without downloading huge 40-min raw files.
    """
    vid = video["id"]
    dur = max(240, int(video.get("duration", 600)))
    if segments_per_video <= 1 or dur < 300:
        fractions = [0.22]
    elif segments_per_video == 2:
        fractions = [0.22, 0.65]
    else:
        fractions = [0.18, 0.48, 0.78]

    if status_out is not None:
        status_out["auth_blocked"] = False

    attempts = _build_ytdlp_download_attempts(cookies_file)
    bin_dir = os.path.dirname(os.path.abspath(sys.executable))
    js_args = []
    for rt in ("deno", "node"):
        rt_path = shutil.which(rt) or shutil.which(rt, path=bin_dir)
        if rt_path:
            js_args.extend(["--js-runtimes", f"{rt}:{rt_path}"])

    paths = []
    for seg_i, frac in enumerate(fractions[:max(1, segments_per_video)]):
        start_s = max(25, min(dur - clip_seconds - 10, int(dur * frac)))
        end_s = min(dur - 5, start_s + clip_seconds)
        section = f"*{start_s}-{end_s}"

        out_path = os.path.join(out_dir, f"yt_{vid}_s{seg_i}.mp4")
        if os.path.exists(out_path) and os.path.getsize(out_path) > 100_000:
            paths.append(out_path)
            continue

        downloaded = False
        attempt_errors = []
        logger.info(f"Downloading {vid} seg {seg_i+1}/{len(fractions)} ({section}): {video['title'][:60]}")

        for label, attempt_cookies, extractor_args in attempts:
            cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", *js_args]
            if proxy:
                cmd.extend(["--proxy", proxy])
            if attempt_cookies:
                cmd.extend(["--cookies", attempt_cookies])
            if extractor_args:
                cmd.extend(["--extractor-args", extractor_args])
            cmd.extend([
                "--download-sections",
                section,
                "-f",
                "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/best[height<=720]",
                "-o",
                out_path,
                video["url"],
            ])
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if res.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 100_000:
                paths.append(out_path)
                downloaded = True
                break
            for p in (out_path, out_path + ".part"):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            err_txt = (res.stderr or res.stdout or "").strip()
            attempt_errors.append((label, err_txt))

        if not downloaded:
            all_low = "\n".join(err for _, err in attempt_errors).lower()
            is_auth = any(k in all_low for k in (
                "not a bot", "--cookies", "sign in", "403: forbidden",
                "http error 403", "failed to extract any player response",
            ))
            if is_auth and status_out is not None:
                status_out["auth_blocked"] = True
            for label, err_txt in attempt_errors:
                logger.warning(
                    f"YouTube {'auth/403' if is_auth else 'download'} fail on {vid} seg {seg_i+1} ({label}): "
                    f"{_summarize_ytdlp_error(err_txt)}"
                )
            if not paths:
                break  # Skip rest of segments if first segment fails across all strategies
    return paths


def _extract_head_box(x1: float, y1: float, x2: float, y2: float, fw: int, fh: int):
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 14:
        return None
    head_ratio = max(0.13, min(0.22, FreeFireSpecific.HEADZONE_HEIGHT_RATIO))
    bh_norm = bh / max(1, fh)
    if bh_norm >= 0.25:
        ratio = min(0.17, head_ratio + 0.02)
    elif bh_norm >= 0.12:
        ratio = min(0.155, head_ratio + 0.005)
    else:
        ratio = min(0.145, head_ratio)

    hh = max(float(HeadDetection.MIN_HEAD_HEIGHT), bh * ratio)
    hw = max(float(HeadDetection.MIN_HEAD_WIDTH), min(bw * 0.60, hh * 1.10))
    cx = (x1 + x2) * 0.5
    hx1 = max(0.0, cx - hw * 0.5)
    hy1 = max(0.0, y1)
    hx2 = min(float(fw), hx1 + hw)
    hy2 = min(float(fh), hy1 + hh)
    w, h = hx2 - hx1, hy2 - hy1
    if w < HeadDetection.MIN_HEAD_WIDTH or h < HeadDetection.MIN_HEAD_HEIGHT:
        return None
    cy_norm = (hy1 + h * 0.5) / max(1, fh)
    if cy_norm < 0.18 or cy_norm > 0.68:
        return None
    return [round(hx1 / fw, 4), round(hy1 / fh, 4), round(w / fw, 4), round(h / fh, 4)]


def extract_and_annotate_video(
    video_path: str,
    vid: str,
    yt_data_dir: str,
    teacher,
    max_frames_per_video: int = 35,
    sample_every_s: float = 1.5,
    seg_tag: str = "",
) -> tuple:
    """
    Sample 16:9 active Battle-World frames from video_path, auto-label enemy heads
    with YOLO640 + is_self_character filter, and generate chest & self-head hard negatives.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * sample_every_s)))
    frames_dir = os.path.join(yt_data_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    new_anns = []
    saved_frames = 0
    prev_small = None
    prev_rgb = None
    frame_idx = 0
    dmg_detector = DamageColorDetector(roi_radius=FreeFireSpecific.DAMAGE_ROI_RADIUS_PX)

    while saved_frames < max_frames_per_video:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        frame_idx += 1

        fh, fw = bgr.shape[:2]
        # Reject portrait/cropped clips or low-res streams
        if fw < 960 or fh < 540 or fw <= fh:
            break

        # Skip YouTube menus, loading splash screens, and lobby views
        if not is_in_battle_world(bgr, is_rgb=False):
            continue

        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 90))
        if prev_small is not None and float(np.mean(cv2.absdiff(small, prev_small))) < 4.5:
            continue
        prev_small = small

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self_boxes = []
        enemies = []

        # Pass 1: full frame (higher confidence gate reduces background false positives)
        for r in teacher(rgb, imgsz=640, conf=0.40, iou=0.45, classes=[0], verbose=False):
            if r.boxes is None:
                continue
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                conf = float(b.conf[0].item())
                if is_self_character(x1, y1, x2, y2, fw, fh, clipped_bottom=False):
                    self_boxes.append((x1, y1, x2, y2))
                else:
                    # Reject facecam corners cleanly (bottom-left/right big close-ups)
                    xc_n, yc_n = (x1 + x2) * 0.5 / fw, (y1 + y2) * 0.5 / fh
                    bh_n = (y2 - y1) / fh
                    if bh_n > 0.35 and (xc_n < 0.22 or xc_n > 0.78) and yc_n > 0.60:
                        continue
                    enemies.append((x1, y1, x2, y2, conf))

        # Pass 2: zoomed horizon crop for mid/long distance enemies
        zx1, zy1, zx2, zy2 = int(fw * 0.22), int(fh * 0.22), int(fw * 0.82), int(fh * 0.70)
        zh = zy2 - zy1
        for r in teacher(rgb[zy1:zy2, zx1:zx2], imgsz=640, conf=0.38, iou=0.45, classes=[0], verbose=False):
            if r.boxes is None:
                continue
            for b in r.boxes:
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                if bx1 <= 4 or by1 <= 4:
                    continue
                x1, y1, x2, y2 = zx1 + bx1, zy1 + by1, zx1 + bx2, zy1 + by2
                conf = float(b.conf[0].item())
                if is_self_character(x1, y1, x2, y2, fw, fh, clipped_bottom=(by2 >= zh - 6)):
                    continue
                pcx, pcy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                if any(
                    sx1 <= pcx <= sx2 and sy1 <= pcy <= sy2 and ((y2 - y1) >= (sy2 - sy1) * 0.40)
                    for (sx1, sy1, sx2, sy2) in self_boxes
                ):
                    continue
                if any(
                    abs((ex1 + ex2) * 0.5 - pcx) < 25 and abs((ey1 + ey2) * 0.5 - pcy) < 25
                    for (ex1, ey1, ex2, ey2, _) in enemies
                ):
                    continue
                enemies.append((x1, y1, x2, y2, conf))

        # Keep frames that contain at least one confirmed enemy or foreground self-character
        if not enemies and not self_boxes:
            prev_rgb = rgb
            continue

        fname = f"yt_{vid}_{seg_tag}{saved_frames:04d}.png"
        fpath = os.path.join(frames_dir, fname)
        cv2.imwrite(fpath, bgr)
        rel_img = f"frames/{fname}"
        saved_frames += 1

        for (x1, y1, x2, y2, _) in enemies:
            hb = _extract_head_box(x1, y1, x2, y2, fw, fh)
            if hb is not None:
                ann_entry = {
                    "image_path": rel_img,
                    "bbox": hb,
                    "label": 1,
                    "source": f"yt_teacher_{vid}",
                }
                if prev_rgb is not None:
                    dmg = dmg_detector.analyze_damage(
                        rgb,
                        prev_frame_rgb=prev_rgb,
                        roi_box=(int(x1), int(y1), int(x2), int(y2)),
                    )
                    if dmg.get("hit_type") == "head" and dmg.get("head_damage_center") is not None:
                        bh_px = max(1.0, float(y2 - y1))
                        obs_ratio = (float(dmg["head_damage_center"][1]) - float(y1)) / bh_px
                        if 0.06 <= obs_ratio <= 0.24:
                            ann_entry["head_ratio"] = round(obs_ratio, 4)
                            ann_entry["confirmed_headshot"] = True
                new_anns.append(ann_entry)
                # Only add lower-torso hard negative when far enough below head (>36px) so 64x64 crop excludes the head
                torso_offset_px = (y2 - y1) * 0.45
                if torso_offset_px >= 36.0:
                    chest_y = round(min(0.92, (y1 + torso_offset_px) / fh), 4)
                    new_anns.append({
                        "image_path": rel_img,
                        "bbox": [hb[0], chest_y, hb[2], hb[3]],
                        "label": 0,
                        "source": "yt_hard_neg_chest",
                    })
        prev_rgb = rgb

    cap.release()
    return new_anns, saved_frames


_YT_FRAME_RE = re.compile(r"^yt_(.+?)(?:_s\d+)?_\d+\.png$")


def _extract_vid_from_image_path(image_path: str):
    """Extract YouTube video ID from a saved frame path like frames/yt_<vid>_s0_0000.png."""
    m = _YT_FRAME_RE.match(os.path.basename(image_path or ""))
    return m.group(1) if m else None


def _collect_harvested_video_ids(existing_anns: list) -> set:
    """Recover already-processed video IDs strictly from committed annotations."""
    vids = set()
    for ann in existing_anns:
        vid = _extract_vid_from_image_path(ann.get("image_path", ""))
        if vid:
            vids.add(vid)
        src = ann.get("source", "")
        if src.startswith("yt_teacher_") and len(src) > len("yt_teacher_"):
            vids.add(src[len("yt_teacher_"):])
    return vids


def _write_json_atomic(path: str, data) -> None:
    """Atomically persist JSON to disk so partial writes never corrupt state."""
    dir_name = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=dir_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _dedup_annotations(anns: list) -> list:
    """Deduplicate annotation records while preserving order."""
    seen = set()
    deduped = []
    for a in anns:
        key = (
            a.get("image_path", ""),
            tuple(a.get("bbox", [])),
            int(a.get("label", 0)),
            a.get("source", ""),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(a)
    return deduped


def _build_combined_samples(yt_dir: str, live_dir: str, max_live_frames: int = 120, brutal: bool = False):
    """Build video/session-grouped (leak-free) train/val sample lists from YouTube + auto_live data."""
    all_records = []  # (abs_img_path, bbox, label, group_key)

    def _append_unique(ann_items: list, base_dir: str, group_prefix: str):
        seen = set()
        for idx, a in enumerate(ann_items):
            p = os.path.join(base_dir, a["image_path"])
            if not os.path.exists(p):
                continue
            key = (p, tuple(a["bbox"]), int(a["label"]))
            if key not in seen:
                seen.add(key)
                if group_prefix == "yt":
                    vid = _extract_vid_from_image_path(a["image_path"])
                    gkey = f"yt_vid:{vid}" if vid else f"yt:{a['image_path']}"
                else:
                    # Group sequential live screenshots into 20-frame session blocks to avoid adjacent-frame leakage
                    gkey = f"live_blk:{idx // 20}"
                all_records.append((p, a["bbox"], int(a["label"]), gkey, a.get("source", "")))

    yt_ann = os.path.join(yt_dir, "annotations.json")
    if os.path.exists(yt_ann):
        with open(yt_ann, "r") as f:
            _append_unique(json.load(f), yt_dir, "yt")

    live_ann = os.path.join(live_dir, "annotations.json")
    if os.path.exists(live_ann):
        with open(live_ann, "r") as f:
            live_list = json.load(f)
        # Keep balanced/clean subset of live annotations (cap to avoid unbalanced live-only flood)
        _append_unique(live_list[-max_live_frames * 3:], live_dir, "live")

    if not all_records:
        return [], []

    pos_boxes_by_img = {}
    for p, bbox, label, _, _ in all_records:
        if label == 1 and bbox and len(bbox) == 4 and bbox[2] > 0 and bbox[3] > 0:
            pos_boxes_by_img.setdefault(p, []).append(bbox)

    # Filter out label-noise negatives:
    # - yt_hard_neg_self_head crops a 64x64 human head labeled 0 (is_self_character handles self-filtering at runtime)
    # - yt_hard_neg_chest boxes close to an enemy head still contain the head inside a 64x64 patch
    clean_records = []
    for p, bbox, label, gkey, src in all_records:
        if label == 0:
            if src == "yt_hard_neg_self_head":
                # Convert self-head frame to clean random background sample outside all enemy head boxes
                clean_records.append((p, bbox, 0, gkey, "converted_bg"))
                continue
            if src == "yt_hard_neg_chest" and bbox and len(bbox) == 4:
                cx, cy = bbox[0] + bbox[2] * 0.5, bbox[1] + bbox[3] * 0.5
                heads = pos_boxes_by_img.get(p, [])
                if any(abs((hx + hw * 0.5) - cx) < 0.03 and abs((hy + hh * 0.5) - cy) < 0.055 for hx, hy, hw, hh in heads):
                    continue
        clean_records.append((p, bbox, label, gkey, src))

    groups = sorted({r[3] for r in clean_records})
    pos_groups = sorted({r[3] for r in clean_records if r[2] == 1})
    neg_groups = [g for g in groups if g not in pos_groups]

    # Deterministic hash-based 20% validation split so every video/session stays strictly in train or val
    def _is_val_group(g: str) -> bool:
        return (int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16) % 5) == 0

    val_pos = [g for g in pos_groups if _is_val_group(g)] or pos_groups[:max(1, len(pos_groups) // 5)]
    val_neg = [g for g in neg_groups if _is_val_group(g)] or neg_groups[:max(1, len(neg_groups) // 5)]
    val_groups = set(val_pos + val_neg)

    train_samples, val_samples = [], []
    pos_mult = 4 if brutal else 3
    seen_bg_imgs = set()
    for p, bbox, label, gkey, src in clean_records:
        target = val_samples if gkey in val_groups else train_samples
        frame_heads = pos_boxes_by_img.get(p) or [bbox]
        if label == 1:
            mult = pos_mult if target is train_samples else 2
            for _ in range(mult):
                target.append({"image_path": p, "bbox": bbox, "label": 1, "mode": "jittered_head_crop"})
            bg_mult = 2 if target is train_samples else 2
            for _ in range(bg_mult):
                target.append({
                    "image_path": p,
                    "bbox": bbox,
                    "avoid_bboxes": frame_heads,
                    "label": 0,
                    "mode": "background_crop",
                })
        elif src == "converted_bg":
            if p not in seen_bg_imgs:
                seen_bg_imgs.add(p)
                target.append({
                    "image_path": p,
                    "bbox": bbox,
                    "avoid_bboxes": frame_heads,
                    "label": 0,
                    "mode": "background_crop",
                })
        else:
            target.append({"image_path": p, "bbox": bbox, "label": 0, "mode": "hard_negative_crop"})

    # Keep negative vs positive ratio balanced (~1.1x max) so BCE loss does not bias toward background
    if len(train_samples) > 0:
        tr_pos = [s for s in train_samples if s["label"] == 1]
        tr_neg = [s for s in train_samples if s["label"] == 0]
        max_tr_neg = max(len(tr_pos), int(len(tr_pos) * 1.15))
        if len(tr_neg) > max_tr_neg:
            step_idx = np.linspace(0, len(tr_neg) - 1, max_tr_neg, dtype=int)
            tr_neg = [tr_neg[i] for i in step_idx]
            train_samples = tr_pos + tr_neg

    return train_samples, val_samples


def _update_training_telemetry(
    result: dict,
    loss_history: list,
    val_loss_history: list,
    yt_dir: str,
    live_dir: str,
    processed_count: int,
    status_path: str = "logs/training_status.json",
    dashboard_path: str = "logs/training_dashboard.png",
) -> None:
    """Persist structured training history JSON and render a dark-mode mobile dashboard graph."""
    now_utc = datetime.now(timezone.utc)
    now_ist = now_utc + timedelta(hours=5, minutes=30)

    def _count_anns(path: str) -> tuple:
        if not os.path.exists(path):
            return 0, 0
        try:
            with open(path, "r") as f:
                rows = json.load(f)
            heads = sum(1 for r in rows if int(r.get("label", 0)) == 1)
            return len(rows), heads
        except Exception:
            return 0, 0

    yt_anns, yt_heads = _count_anns(os.path.join(yt_dir, "annotations.json"))
    live_anns, live_heads = _count_anns(os.path.join(live_dir, "annotations.json"))
    frames_dir = os.path.join(yt_dir, "frames")
    yt_frames_count = len([fn for fn in os.listdir(frames_dir) if fn.endswith(".png")]) if os.path.isdir(frames_dir) else 0

    prev = {}
    if os.path.exists(status_path):
        try:
            with open(status_path, "r") as f:
                prev = json.load(f)
        except Exception:
            prev = {}

    history = list(prev.get("history", []))
    entry = {
        "ts_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_ist": now_ist.strftime("%d %b %H:%M IST"),
        "val_acc": round(float(result.get("val_acc", 0.0)), 4),
        "best_val_loss": round(float(result.get("best_val_loss", 0.0)), 4),
        "deployed": bool(result.get("deployed", False)),
        "new_videos": int(result.get("new_videos", 0)),
        "new_frames": int(result.get("new_frames", 0)),
        "total_yt_anns": yt_anns,
        "total_live_anns": live_anns,
    }
    history.append(entry)
    history = history[-60:]

    payload = {
        "updated_utc": entry["ts_utc"],
        "updated_ist": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "latest": {
            "val_acc": entry["val_acc"],
            "best_val_loss": entry["best_val_loss"],
            "deployed": entry["deployed"],
            "train_samples": int(result.get("train_samples", 0)),
            "val_samples": int(result.get("val_samples", 0)),
            "new_videos": entry["new_videos"],
            "new_frames": entry["new_frames"],
            "total_yt_frames": yt_frames_count,
            "total_yt_anns": yt_anns,
            "total_yt_heads": yt_heads,
            "total_live_anns": live_anns,
            "total_live_heads": live_heads,
            "processed_videos": int(processed_count),
            "val_split": str(result.get("val_split", "video_level_leak_free")),
            "precision": round(float(result.get("precision", 0.0)), 4),
            "recall": round(float(result.get("recall", 0.0)), 4),
            "f1": round(float(result.get("f1", 0.0)), 4),
            "fpr": round(float(result.get("fpr", 0.0)), 4),
            "inference_ms_per_patch": round(float(result.get("inference_ms_per_patch", 0.0)), 4),
            "confusion_matrix": result.get("confusion_matrix", {}),
            "loss_history": [round(float(x), 4) for x in (loss_history or [])],
            "val_loss_history": [round(float(x), 4) for x in (val_loss_history or [])],
        },
        "history": history,
    }
    _write_json_atomic(status_path, payload)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(os.path.dirname(dashboard_path) or ".", exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="#0b1220")
        for ax in (ax1, ax2):
            ax.set_facecolor("#111a2e")
            ax.tick_params(colors="#cbd5e1", labelsize=9)
            for spine in ax.spines.values():
                spine.set_color("#334155")
            ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.7)

        # Panel 1: Epoch Train vs Validation Loss
        if loss_history:
            ep = list(range(1, len(loss_history) + 1))
            ax1.plot(ep, loss_history, color="#38bdf8", linewidth=2.2, label="Train Loss")
            if val_loss_history:
                ax1.plot(list(range(1, len(val_loss_history) + 1)), val_loss_history, color="#f472b6", linewidth=2.2, label="Val Loss")
        ax1.set_title("Latest Training Cycle Loss", color="#f8fafc", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Epoch", color="#94a3b8")
        ax1.set_ylabel("Loss", color="#94a3b8")
        ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

        # Panel 2: Validation Accuracy Across Runs
        run_idx = list(range(1, len(history) + 1))
        accs = [h["val_acc"] * 100.0 for h in history]
        ax2.plot(run_idx, accs, color="#22c55e", marker="o", markersize=5, linewidth=2.2, label="Val Accuracy (%)")
        ax2.axhline(80.0, color="#f59e0b", linestyle="--", linewidth=1.3, label="Deploy Gate (80%)")
        ax2.set_ylim(max(0.0, min(accs + [75.0]) - 5.0), 102.0)
        ax2.set_title("Model Accuracy History (All Runs)", color="#f8fafc", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Training Run #", color="#94a3b8")
        ax2.set_ylabel("Validation Accuracy (%)", color="#94a3b8")
        ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

        badge = "DEPLOYED" if entry["deployed"] else "KEPT PREV"
        f1_v = float(result.get("f1", 0.0))
        prec_v = float(result.get("precision", 0.0))
        rec_v = float(result.get("recall", 0.0))
        fpr_v = float(result.get("fpr", 0.0))
        ms_v = float(result.get("inference_ms_per_patch", 0.0))
        fig.suptitle(
            f"FF HeadDetectorCNN Live Monitor  |  Unseen-Video Val Acc: {entry['val_acc']:.1%} ({badge})  |  "
            f"P={prec_v:.1%} R={rec_v:.1%} F1={f1_v:.1%} FPR={fpr_v:.1%} ({ms_v:.2f}ms/patch)\n"
            f"Data: {yt_anns + live_anns} anns ({yt_frames_count} YT frames)  |  {payload['updated_ist']}",
            color="#f8fafc",
            fontsize=10.5,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.89])
        tmp_png = dashboard_path + ".tmp.png"
        plt.savefig(tmp_png, dpi=140, facecolor=fig.get_facecolor())
        plt.close(fig)
        os.replace(tmp_png, dashboard_path)
    except Exception as e:
        logger.warning(f"Could not render training dashboard image: {e}")


def run_youtube_training_cycle(
    queries: list = None,
    max_videos: int = 5,
    clip_seconds: int = 45,
    segments_per_video: int = 3,
    epochs: int = 18,
    batch_size: int = 16,
    save_path: str = "models/head_detector.pth",
    yt_dir: str = "training_data/youtube",
    live_dir: str = "training_data/auto_live",
    keep_videos: bool = False,
    min_val_acc: float = 0.80,
    max_stored_frames: int = 320,
    cookies_file: str = None,
    require_new_videos: bool = False,
    skip_download: bool = False,
    harvest_only: bool = False,
    device: str = "auto",
    proxy: str = None,
    brutal: bool = False,
) -> dict:
    """Harvest new YouTube Free Fire PC gameplay videos (unless skip_download=True) and train HeadDetectorCNN."""
    os.makedirs(yt_dir, exist_ok=True)
    ann_path = os.path.join(yt_dir, "annotations.json")
    proc_path = os.path.join(yt_dir, "processed_videos.json")

    existing_anns = []
    if os.path.exists(ann_path):
        try:
            with open(ann_path, "r") as f:
                existing_anns = json.load(f)
        except Exception:
            existing_anns = []

    processed_ids = set()
    if os.path.exists(proc_path):
        try:
            with open(proc_path, "r") as f:
                processed_ids = set(json.load(f))
        except Exception:
            processed_ids = set()

    # Fallback safeguard: even if IDs were removed from processed_videos.json, skip videos
    # that already have committed annotations in annotations.json (ignore orphan frames on disk
    # so interrupted runs with uncommitted frames stay eligible for retry).
    frames_dir = os.path.join(yt_dir, "frames")
    processed_ids |= _collect_harvested_video_ids(existing_anns)

    total_new_frames = 0
    total_new_anns = 0
    harvested_videos = 0
    auth_blocked = False

    if not skip_download:
        from ultralytics import YOLO

        queries = queries or DEFAULT_QUERIES
        candidates = search_gameplay_videos(queries, max_candidates=12, cookies_file=cookies_file, proxy=proxy)
        # Prefer long full-map BR Ranked / CS Ranked matches first
        candidates.sort(key=lambda c: c.get("duration", 0), reverse=True)
        new_candidates = [c for c in candidates if c["id"] not in processed_ids]

        teacher = YOLO("yolov8n.pt")
        tmp_dir = tempfile.mkdtemp(prefix="ff_yt_")
        consecutive_auth_blocks = 0

        try:
            for vid_info in new_candidates:
                if harvested_videos >= max_videos:
                    break
                try:
                    dl_status = {}
                    vpaths = download_gameplay_segments(
                        vid_info,
                        tmp_dir,
                        clip_seconds=clip_seconds,
                        segments_per_video=segments_per_video,
                        cookies_file=cookies_file,
                        status_out=dl_status,
                        proxy=proxy,
                    )
                    if dl_status.get("auth_blocked"):
                        auth_blocked = True
                    if not vpaths:
                        if dl_status.get("auth_blocked"):
                            consecutive_auth_blocks += 1
                            if consecutive_auth_blocks >= 2:
                                logger.error(
                                    "Stopping downloads early: YouTube is gating this IP with a bot/cookies check. "
                                    "Add a YT_COOKIES secret in GitHub Actions or run youtube_train.py locally."
                                )
                                break
                        continue
                    consecutive_auth_blocks = 0
                    vid_frames = 0
                    vid_heads = 0
                    for seg_i, vpath in enumerate(vpaths):
                        new_anns, n_frames = extract_and_annotate_video(
                            vpath, vid_info["id"], yt_dir, teacher=teacher,
                            max_frames_per_video=30, seg_tag=f"s{seg_i}_",
                        )
                        # Idempotent annotation update: replace any prior records for the same image_path
                        new_paths = {a.get("image_path") for a in new_anns}
                        if new_paths:
                            existing_anns = [a for a in existing_anns if a.get("image_path") not in new_paths]
                        existing_anns.extend(new_anns)
                        vid_frames += n_frames
                        vid_heads += sum(1 for a in new_anns if a["label"] == 1)
                        total_new_frames += n_frames
                        total_new_anns += len(new_anns)
                        if not keep_videos and os.path.exists(vpath):
                            try:
                                os.remove(vpath)
                            except OSError:
                                pass
                    processed_ids.add(vid_info["id"])
                    harvested_videos += 1
                    # Persist annotations and processed IDs immediately after each video so partial runs never lose progress
                    existing_anns = _dedup_annotations(existing_anns)
                    _write_json_atomic(ann_path, existing_anns)
                    _write_json_atomic(proc_path, sorted(processed_ids))
                    logger.info(
                        f"Extracted {vid_frames} Battle-World frames ({vid_heads} heads) from {vid_info['id']} ({vid_info['duration']}s)"
                    )
                except Exception as vid_err:
                    logger.warning(f"Skipping video {vid_info.get('id')} after error: {vid_err}")
                    continue
        finally:
            if not keep_videos and os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)

    # Cap stored YouTube frames so unattended 24/7 cloud runs do not grow disk endlessly
    pruned = False
    if max_stored_frames > 0 and os.path.exists(frames_dir):
        all_yt = sorted(
            [os.path.join(frames_dir, fn) for fn in os.listdir(frames_dir) if fn.endswith(".png")],
            key=lambda p: os.path.getmtime(p),
        )
        if len(all_yt) > max_stored_frames:
            to_drop = all_yt[:len(all_yt) - max_stored_frames]
            drop_rel = {f"frames/{os.path.basename(p)}" for p in to_drop}
            for p in to_drop:
                try:
                    os.remove(p)
                except OSError:
                    pass
            existing_anns = [a for a in existing_anns if a.get("image_path") not in drop_rel]
            pruned = True
            logger.info(f"Pruned {len(to_drop)} oldest YouTube frames (cap={max_stored_frames})")

    if not skip_download and require_new_videos and harvested_videos == 0:
        if pruned:
            existing_anns = _dedup_annotations(existing_anns)
            _write_json_atomic(ann_path, existing_anns)
            _write_json_atomic(proc_path, sorted(processed_ids))
        logger.warning(
            "Skipping training: 0 new YouTube videos downloaded this run%s.",
            " (YouTube cookies required/invalid on cloud IP)" if auth_blocked else "",
        )
        return {
            "new_videos": 0,
            "new_frames": 0,
            "new_anns": 0,
            "trained": False,
            "auth_blocked": auth_blocked,
        }

    if not skip_download or pruned:
        existing_anns = _dedup_annotations(existing_anns)
        _write_json_atomic(ann_path, existing_anns)
        _write_json_atomic(proc_path, sorted(processed_ids))

    if harvest_only or epochs <= 0:
        return {
            "new_videos": harvested_videos,
            "new_frames": total_new_frames,
            "new_anns": total_new_anns,
            "trained": False,
            "auth_blocked": auth_blocked,
        }

    train_samples, val_samples = _build_combined_samples(
        yt_dir,
        live_dir,
        max_live_frames=260 if brutal else 120,
        brutal=brutal,
    )
    if len(train_samples) < 16 or len(val_samples) < 8:
        logger.warning(f"Insufficient combined samples (train={len(train_samples)}, val={len(val_samples)})")
        return {
            "new_videos": harvested_videos,
            "new_frames": total_new_frames,
            "new_anns": total_new_anns,
            "trained": False,
            "auth_blocked": auth_blocked,
        }

    train_ds = FreeFireHeadDataset(yt_dir, augment=True, samples=train_samples, brutal=brutal)
    val_ds = FreeFireHeadDataset(yt_dir, augment=False, samples=val_samples)
    # Increase cache cap so combined YouTube + local frames stay cached in RAM
    train_ds._max_cached_images = 1200 if brutal else 400
    val_ds._max_cached_images = 600 if brutal else 200

    train_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    tr_pos_cnt = sum(1 for s in train_samples if s["label"] == 1)
    tr_neg_cnt = sum(1 for s in train_samples if s["label"] == 0)
    pos_weight = max(1.0, min(2.0, tr_neg_cnt / max(1, tr_pos_cnt)))

    def _eval_model(m: HeadDetectorCNN, return_details: bool = False):
        m.eval()
        m.to(train_device)
        eval_helper = HeadDetectionTrainer(m, device=train_device, learning_rate=0.0005, pos_weight=pos_weight)
        tp = fp = tn = fn = 0
        loss_sum = 0.0
        infer_sec = 0.0
        tot = 0
        with torch.no_grad():
            for vp, vb, vl in val_loader:
                vp = vp.to(train_device)
                vb = vb.to(train_device)
                vl = vl.to(train_device)
                t0 = time.perf_counter()
                outs = m(vp)
                infer_sec += time.perf_counter() - t0
                vloss, logits = eval_helper._compute_loss(outs, vb, vl)
                loss_sum += float(vloss.item())
                preds = (torch.sigmoid(logits) >= 0.5).float()
                tp += int(((preds == 1) & (vl == 1)).sum().item())
                fp += int(((preds == 1) & (vl == 0)).sum().item())
                tn += int(((preds == 0) & (vl == 0)).sum().item())
                fn += int(((preds == 0) & (vl == 1)).sum().item())
                tot += vl.size(0)
        acc = (tp + tn) / max(1, tot)
        avg_loss = loss_sum / max(1, len(val_loader))
        if not return_details:
            return acc, avg_loss
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-8, prec + rec)
        fpr = fp / max(1, fp + tn)
        ms_per_patch = (infer_sec * 1000.0) / max(1, tot)
        return {
            "val_acc": acc,
            "val_loss": avg_loss,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "fpr": fpr,
            "ms_per_patch": ms_per_patch,
        }

    model = HeadDetectorCNN()
    has_prev = False
    prev_val_acc = 0.0
    prev_val_loss = float("inf")
    if os.path.exists(save_path):
        try:
            model.load_state_dict(torch.load(save_path, map_location="cpu", weights_only=True))
            has_prev = True
            prev_val_acc, prev_val_loss = _eval_model(model)
            logger.info(
                f"Fine-tuning from existing weights: {save_path} "
                f"(baseline Val Acc={prev_val_acc:.2%}, Loss={prev_val_loss:.4f})"
            )
        except Exception:
            has_prev = False

    logger.info(
        f"Training HeadDetectorCNN on device={train_device} "
        f"(brutal={brutal}, train={len(train_samples)}, val={len(val_samples)}, epochs={epochs}, batch={batch_size})"
    )

    tmp_save = save_path + ".candidate.pth"
    if has_prev:
        lr = 0.00018 if brutal else 0.00025
        warmup_epochs = 3
        patience = 18
    else:
        lr = 0.0005 if brutal else 0.0007
        warmup_epochs = 3 if brutal else 0
        patience = 22

    trainer = HeadDetectionTrainer(
        model,
        device=train_device,
        learning_rate=lr,
        weight_decay=1e-3,
        pos_weight=pos_weight,
    )
    trainer.train(
        train_ds,
        val_dataset=val_ds,
        epochs=epochs,
        batch_size=batch_size,
        save_path=tmp_save,
        use_cosine=brutal and (not has_prev),
        patience=patience,
        warmup_epochs=warmup_epochs,
    )

    # Evaluate final best candidate accuracy on the exact same unseen-video validation split
    if os.path.exists(tmp_save):
        model.load_state_dict(torch.load(tmp_save, map_location=trainer.device, weights_only=True))
    cand_metrics = _eval_model(model, return_details=True)
    val_acc = cand_metrics["val_acc"]
    cand_val_loss = cand_metrics["val_loss"]
    logger.info(
        f"Candidate unseen-video validation: Acc={val_acc:.2%} | Prec={cand_metrics['precision']:.2%} | "
        f"Rec={cand_metrics['recall']:.2%} | F1={cand_metrics['f1']:.2%} | FPR={cand_metrics['fpr']:.2%} | "
        f"Latency={cand_metrics['ms_per_patch']:.2f}ms/patch | "
        f"CM=[TP={cand_metrics['tp']}, FP={cand_metrics['fp']}, TN={cand_metrics['tn']}, FN={cand_metrics['fn']}]"
    )

    improved_over_prev = (
        not has_prev
        or val_acc > prev_val_acc
        or (abs(val_acc - prev_val_acc) < 1e-6 and min(trainer.best_loss, cand_val_loss) <= prev_val_loss)
    )
    deployed = False
    if val_acc >= min_val_acc and improved_over_prev:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        model.to("cpu")
        torch.save(model.state_dict(), save_path)
        if os.path.exists(tmp_save):
            os.remove(tmp_save)
        deployed = True
        logger.info(
            f"Deployed updated model -> {save_path} "
            f"(Val Acc: {val_acc:.2%} vs prev {prev_val_acc:.2%}, Best Loss: {trainer.best_loss:.4f})"
        )
    else:
        if os.path.exists(tmp_save):
            os.remove(tmp_save)
        logger.warning(
            f"Kept existing model; candidate Val Acc={val_acc:.2%} (Loss={trainer.best_loss:.4f}) "
            f"did not beat baseline Val Acc={prev_val_acc:.2%} (Loss={prev_val_loss:.4f}) or gate {min_val_acc:.0%}"
        )

    # Adapt LLMDecisionEngine strategy from the deployed CNN's validation performance & confirmed headshots
    eval_model = model
    eval_acc = val_acc
    if not deployed and os.path.exists(save_path):
        eval_model = HeadDetectorCNN()
        eval_model.load_state_dict(torch.load(save_path, map_location="cpu", weights_only=True))
        eval_acc = prev_val_acc
    try:
        head_ratios = [
            float(a["head_ratio"])
            for a in existing_anns
            if a.get("confirmed_headshot") and a.get("head_ratio") is not None
            and 0.06 <= float(a["head_ratio"]) <= 0.24
        ]
        llm_eng = LLMDecisionEngine()
        strat_res = llm_eng.calibrate_strategy_from_validation(
            eval_model,
            val_loader,
            device=trainer.device if deployed else "cpu",
            base_conf_threshold=HeadDetection.CONFIDENCE_THRESHOLD,
            confirmed_head_ratios=head_ratios,
            val_acc=eval_acc,
        )
        logger.info(f"Updated LLM strategy after training -> {strat_res}")
    except Exception as e:
        logger.debug(f"Could not calibrate LLM strategy in cloud cycle: {e}")

    final_metrics = cand_metrics if deployed else (_eval_model(eval_model, return_details=True) if os.path.exists(save_path) else cand_metrics)
    trainer.plot_loss("logs/training_loss.png")
    result = {
        "new_videos": harvested_videos,
        "new_frames": total_new_frames,
        "new_anns": total_new_anns,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "best_val_loss": float(trainer.best_loss),
        "val_acc": float(final_metrics["val_acc"]),
        "val_split": "video_level_leak_free",
        "precision": float(final_metrics["precision"]),
        "recall": float(final_metrics["recall"]),
        "f1": float(final_metrics["f1"]),
        "fpr": float(final_metrics["fpr"]),
        "inference_ms_per_patch": float(final_metrics["ms_per_patch"]),
        "confusion_matrix": {
            "tp": int(final_metrics["tp"]),
            "fp": int(final_metrics["fp"]),
            "tn": int(final_metrics["tn"]),
            "fn": int(final_metrics["fn"]),
        },
        "deployed": deployed,
        "trained": True,
        "auth_blocked": auth_blocked,
    }
    _update_training_telemetry(
        result,
        trainer.loss_history,
        trainer.val_loss_history,
        yt_dir=yt_dir,
        live_dir=live_dir,
        processed_count=len(processed_ids),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Harvest YouTube Free Fire MAX PC gameplay and train HeadDetectorCNN")
    parser.add_argument("--query", type=str, action="append", help="Custom YouTube search query (can repeat)")
    parser.add_argument("--max-videos", type=int, default=5, help="New YouTube videos per cycle")
    parser.add_argument("--clip-seconds", type=int, default=45, help="Seconds per segment slice")
    parser.add_argument("--segments-per-video", type=int, default=3, help="Segments sampled across early/mid/late game")
    parser.add_argument("--epochs", type=int, default=18, help="Training epochs per cycle")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--max-stored-frames", type=int, default=320, help="Max rolling YouTube frames kept on disk")
    parser.add_argument("--save-path", type=str, default="models/head_detector.pth", help="Target model weights path")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"), help="Training device")
    parser.add_argument("--cookies", type=str, default=None, help="Path to Netscape cookies.txt for yt-dlp")
    parser.add_argument("--proxy", type=str, default=None, help="Optional HTTP/SOCKS proxy URL for yt-dlp")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip YouTube search/download and train directly on committed training_data/ (ideal for Colab GPU or offline cloud training)",
    )
    parser.add_argument(
        "--harvest-only",
        action="store_true",
        help="Only download and annotate new frames without running local CNN training",
    )
    parser.add_argument(
        "--require-new-videos",
        action="store_true",
        help="Skip training if 0 new YouTube videos were downloaded",
    )
    parser.add_argument(
        "--fail-on-auth-block",
        action="store_true",
        help="Exit non-zero when 0 new videos were harvested due to a YouTube auth/bot block",
    )
    parser.add_argument("--keep-videos", action="store_true", help="Keep downloaded temporary mp4 clips")
    parser.add_argument(
        "--brutal",
        action="store_true",
        help="Brutal cloud training mode: 5x crop diversity, blur/noise/contrast augmentations, CosineAnnealingLR, and strict baseline comparison",
    )
    parser.add_argument("--loop", action="store_true", help="Run continuously while machine is powered on")
    parser.add_argument("--interval-min", type=int, default=60, help="Minutes to wait between cycles in --loop mode")
    args = parser.parse_args()

    while True:
        res = run_youtube_training_cycle(
            queries=args.query or DEFAULT_QUERIES,
            max_videos=args.max_videos,
            clip_seconds=args.clip_seconds,
            segments_per_video=args.segments_per_video,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_path=args.save_path,
            keep_videos=args.keep_videos,
            max_stored_frames=args.max_stored_frames,
            cookies_file=args.cookies,
            require_new_videos=args.require_new_videos,
            skip_download=args.skip_download,
            harvest_only=args.harvest_only,
            device=args.device,
            proxy=args.proxy,
            brutal=args.brutal,
        )
        logger.info(f"YouTube training cycle summary: {res}")
        if args.fail_on_auth_block and res.get("auth_blocked") and res.get("new_videos", 0) == 0:
            logger.error("Exiting non-zero because YouTube blocked downloads (check YT_COOKIES secret).")
            sys.exit(2)
        if not args.loop:
            break
        logger.info(f"Sleeping {args.interval_min} min before next YouTube training cycle (PC must remain on)...")
        time.sleep(max(60, args.interval_min * 60))


if __name__ == "__main__":
    main()
