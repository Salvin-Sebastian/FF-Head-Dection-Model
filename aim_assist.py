"""
Free Fire Headshot Aim Assist - Main Entry Point
LLM-powered aim assist for Free Fire on MSI Game Booster
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)

Architecture:
┌─────────────────────────────────────────────────────┐
│                    AIM ASSIST ENGINE                  │
├─────────────┬──────────────┬──────────────┬─────────┤
│  Screen     │  Head        │  LLM         │ Human   │
│  Capture    │  Detection   │  Controller  │ Mouse   │
│             │  (CNN)       │  (Decision)  │ (Movement)│
├─────────────┴──────────────┴──────────────┴─────────┤
│              Anti-Detection Layer                    │
│  (Dynamic threshold, randomization, fatigue, etc.)   │
├─────────────────────────────────────────────────────┤
│              Free Fire Specific                      │
│  (Recoil, burst fire, headzone, crosshair)           │
└─────────────────────────────────────────────────────┘

Usage:
    python aim_assist.py          # Start aim assist
    python aim_assist.py --debug  # Start with debug overlay
    python aim_assist.py --train  # Enter training mode
"""
import ctypes
import ctypes.wintypes as wt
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
import pyautogui


# Win32 SendInput relative mouse movement (required for HD-Player / BlueStacks locked-cursor FPS aiming)
_MOUSEEVENTF_MOVE = 0x0001
_INPUT_MOUSE = 0


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class _INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT)]

    _anonymous_ = ("_u",)
    _fields_ = [
        ("type", wt.DWORD),
        ("_u", _U),
    ]


class _CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("flags", wt.DWORD),
        ("hCursor", wt.HANDLE),
        ("ptScreenPos", wt.POINT),
    ]


def _get_cursor_screen_pos():
    """Return (visible: bool, x: int, y: int) of the Windows mouse pointer."""
    if sys.platform != "win32":
        return False, 0, 0
    try:
        ci = _CURSORINFO()
        ci.cbSize = ctypes.sizeof(_CURSORINFO)
        if ctypes.windll.user32.GetCursorInfo(ctypes.byref(ci)):
            return bool(ci.flags & 1), int(ci.ptScreenPos.x), int(ci.ptScreenPos.y)
    except Exception:
        pass
    return False, 0, 0


def _is_left_mouse_down() -> bool:
    """Return True if the user's left mouse button (VK_LBUTTON) is currently pressed."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000)
    except Exception:
        return False


def _is_right_mouse_down() -> bool:
    """Return True if right mouse button (VK_RBUTTON scope/ADS) is currently pressed."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x02) & 0x8000)
    except Exception:
        return False


def _send_relative_mouse(dx: int, dy: int):
    """Send raw relative hardware mouse delta (works inside MSI App Player / HD-Player FPS mode)."""
    if dx == 0 and dy == 0:
        return
    if sys.platform == "win32":
        inp = _INPUT(
            type=_INPUT_MOUSE,
            mi=_MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=_MOUSEEVENTF_MOVE, time=0, dwExtraInfo=None),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))
    else:
        pyautogui.moveRel(dx, dy, duration=0)

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import *
from screen_capture import ScreenCaptureEngine, FrameBuffer, load_freefire_msi_config
from head_detector import DamageColorDetector, HeadDetectionEngine
from llm_controller import LLMDecisionEngine
from human_mouse import HumanMouseController
from anti_detection import AntiDetectionLayer


class FreeFireAimAssist:
    """
    Main aim assist engine for Free Fire
    
    Orchestrates all components:
    1. Captures screen from MSI Game Booster
    2. Detects enemy heads using CNN
    3. LLM controller decides when/how to aim
    4. Human mouse controller generates natural movements
    5. Anti-detection layer ensures stealth
    """
    
    def __init__(self, debug=False, auto_train=True, auto_train_interval=20.0,
                 manual_region=None, start_active=True, target_fps=None,
                 auto_fire=False, mouse_locked_only=True):
        self.debug = debug
        self.auto_train = auto_train
        self.auto_fire = auto_fire
        self.mouse_locked_only = mouse_locked_only
        self._running = False
        self._pause = False
        
        # Initialize components (locks onto HD-Player screen unless manual_region provided)
        self.capture = ScreenCaptureEngine(strict_window=True, manual_region=manual_region)
        if target_fps is not None and target_fps > 0:
            ScreenCapture.CAPTURE_FPS = int(target_fps)
        self.target_fps = max(30, int(ScreenCapture.CAPTURE_FPS))
        self.frame_buffer = FrameBuffer()
        self.head_detector = HeadDetectionEngine()
        self.damage_detector = DamageColorDetector(
            roi_radius=FreeFireSpecific.DAMAGE_ROI_RADIUS_PX
        )
        self.llm_controller = LLMDecisionEngine()
        self.head_detector.apply_llm_strategy(self.llm_controller)
        self.human_mouse = HumanMouseController()
        self.anti_detection = AntiDetectionLayer()
        self.background_trainer = None
        self._auto_load_default_model()

        # Async detection pipeline so main aim/capture loop runs at full MSI-matched FPS
        self._det_queue = queue.Queue(maxsize=1)
        self._det_lock = threading.Lock()
        self._latest_detections = []
        self._latest_det_time = 0.0
        self._latest_crosshair = None
        self._prev_frame_dets = []
        self._det_fps = 0.0
        self._det_thread = None

        if self.auto_train:
            from auto_live_train import BackgroundLiveTrainer
            save_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "models", "head_detector.pth"
            )
            self.background_trainer = BackgroundLiveTrainer(
                head_detector=self.head_detector,
                llm_controller=self.llm_controller,
                save_path=save_path,
                retrain_interval_s=auto_train_interval,
            )
        
        # Load exact Free Fire MAX MSI profile (sensitivity X/Y, crosshair pos, acceleration)
        self.ff_msi_profile = load_freefire_msi_config()
        AntiDetection.WINDOWS_MOUSE_ACCELERATION = self.ff_msi_profile["mouse_acceleration"]

        # State tracking & single-head lock + sensitivity-calibrated zero-circling controller
        self.aim_active = start_active
        self.aim_target = None
        self.current_head = None
        self._locked_head = None
        self._locked_head_time = 0.0
        self._smooth_head_xy = None
        self._last_consumed_det_time = 0.0
        self._kx = float(self.ff_msi_profile["sensitivity_x"])
        self._ky = float(self.ff_msi_profile["sensitivity_y"])
        self._kx_calibrated = False
        self._ky_calibrated = False
        self._manual_yield_until = 0.0
        self._prev_head_pos = None
        self._head_vel_xy = (0.0, 0.0)
        self._crosshair_norm = tuple(self.ff_msi_profile["crosshair_norm"])
        self._move_budget_x = 0.0
        self._move_budget_y = 0.0
        self._move_chunks_left = 0
        self._prev_det_err = None
        self._prev_raw_err = None
        self._sent_since_last_det_x = 0.0
        self._sent_since_last_det_y = 0.0
        self._mouse_locked_now = False
        self.correction_queue = deque(maxlen=10)
        self.last_aim_correction = (0, 0)
        self._subpixel_x = 0.0
        self._subpixel_y = 0.0
        self._prev_lbutton_down = False
        self._last_shot_track_time = 0.0
        self._pending_shots = deque(maxlen=6)
        self._last_toggle_time = 0.0
        self._last_pause_time = 0.0
        self._last_overlay_time = 0.0
        self.total_play_time = 0
        self.shots_recorded = 0
        self.hits_recorded = 0
        
        # Setup logging
        self._setup_logging()
        
        # Setup pyautogui safety
        pyautogui.FAILSAFE = True  # Move mouse to corner to stop
        
        logger = logging.getLogger("AimAssist.Main")
        logger.info("Free Fire Aim Assist initialized")
        logger.info(f"Screen: {ScreenCapture.WINDOW_WIDTH}x{ScreenCapture.WINDOW_HEIGHT}")
        logger.info(
            f"Target FPS: {self.target_fps} "
            f"(MSI max={self.capture.fps_info['msi_max_fps']}, "
            f"Display={self.capture.fps_info['display_hz']}Hz)"
        )
        logger.info(
            f"Free Fire Profile [{self.ff_msi_profile['scheme_name']}]: "
            f"SensX={self._kx:.2f}, SensY={self._ky:.2f}, "
            f"Crosshair=({self._crosshair_norm[0]*100:.2f}%, {self._crosshair_norm[1]*100:.2f}%), "
            f"Accel={self.ff_msi_profile['mouse_acceleration']}"
        )
        logger.info(f"Head Detection Zone: y={ScreenCapture.HEAD_ZONE_TOP}-{ScreenCapture.HEAD_ZONE_BOTTOM}")

    def _auto_load_default_model(self):
        """Load trained CNN or YOLO head model if available in models/"""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for rel_path in ("models/yolo_head.pt", "models/head_detector.pth"):
            candidate = os.path.join(base_dir, rel_path)
            if os.path.exists(candidate):
                self.head_detector.load_model(candidate)
                return
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, "aim_assist.log")
        
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(),
            ]
        )
    
    def start(self):
        """Start the aim assist loop"""
        logger = logging.getLogger("AimAssist.Main")
        logger.info("Starting Free Fire Aim Assist...")
        logger.info("Press CTRL+Shift+Q to quit")
        logger.info("Press CTRL+Shift+A to toggle aim assist")
        logger.info("Press CTRL+Shift+P to pause")
        
        self._running = True
        self._start_time = time.time()
        self._det_thread = threading.Thread(
            target=self._detection_worker, name="AsyncHeadDetector", daemon=True
        )
        self._det_thread.start()
        if self.background_trainer is not None:
            self.background_trainer.start()
            logger.info("Automated background live training enabled")
        
        try:
            self._main_loop()
        except KeyboardInterrupt:
            logger.info("Aim assist stopped by user")
        finally:
            self.stop()

    def _detection_worker(self):
        """Run head detection asynchronously so main capture + aim loop matches MSI FPS."""
        det_times = deque(maxlen=20)
        while self._running:
            try:
                frame = self._det_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                ch_pos = self._latest_crosshair
                dets = self.head_detector.detect_heads(
                    frame, ScreenCapture.WINDOW_WIDTH, ScreenCapture.WINDOW_HEIGHT,
                    crosshair_pos=ch_pos,
                )
                now = time.perf_counter()
                det_times.append(now)
                det_fps = 0.0
                if len(det_times) >= 2 and (det_times[-1] - det_times[0]) > 0:
                    det_fps = (len(det_times) - 1) / (det_times[-1] - det_times[0])
                with self._det_lock:
                    self._latest_detections = dets
                    self._latest_det_time = time.time()
                    self._det_fps = det_fps
                if self.background_trainer is not None:
                    self.background_trainer.submit_frame(frame, dets)
            except Exception as e:
                logging.getLogger("AimAssist.Main").debug(f"Async detection error: {e}")

    def _main_loop(self):
        """Main game loop paced to MSI-matched target FPS"""
        frame_count = 0
        decision_cooldown = 0
        target_frame_time = 1.0 / max(1, self.target_fps)
        frame_ms = target_frame_time * 1000.0
        
        while self._running:
            frame_start = time.perf_counter()

            # Check for pause
            if self._pause:
                time.sleep(0.1)
                continue
            
            # Capture frame exclusively from HD-Player
            frame = self.capture.capture_frame()
            if frame is None:
                if self.debug:
                    cv2.imshow("Free Fire Aim Assist", self.capture.make_waiting_frame(bgr=True))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self._running = False
                time.sleep(0.1)
                continue
            frame_count += 1
            
            # Scan and aim ONLY inside the active Battle World with locked gaming cursor
            self._mouse_locked_now = (
                self.capture.is_mouse_locked_for_gaming()
                if self.mouse_locked_only
                else True
            )
            in_battle = self.capture.is_in_battle_world(frame, is_rgb=True)

            # Outside battle world or when cursor is unlocked, keep mouse 100% free and skip scanning
            if not (self._mouse_locked_now and in_battle):
                self._locked_head = None
                self._smooth_head_xy = None
                self._prev_head_pos = None
                self._head_vel_xy = (0.0, 0.0)
                self._move_budget_x = 0.0
                self._move_budget_y = 0.0
                self._move_chunks_left = 0
                self._prev_det_err = None
                self._prev_raw_err = None
                self._sent_since_last_det_x = 0.0
                self._sent_since_last_det_y = 0.0
                self._subpixel_x = 0.0
                self._subpixel_y = 0.0
                self.current_head = None
                if self.debug:
                    state_action = "waiting_battle_world" if self._mouse_locked_now else "mouse_free_unlocked"
                    self._draw_overlay(frame, [], {"action": state_action, "correction": (0, 0), "confidence": 0.0})
                elapsed = time.perf_counter() - frame_start
                sleep_time = max(0.0, target_frame_time - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                continue

            # Determine aim origin (center crosshair in locked FPS mode, or cursor when unlocked)
            crosshair_x, crosshair_y, is_pointer_mode = self._get_aim_origin(frame)
            self._latest_crosshair = (crosshair_x, crosshair_y)
            
            # Submit newest frame to async detector without blocking high-FPS loop
            if self._det_queue.full():
                try:
                    self._det_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._det_queue.put_nowait(frame)
            except queue.Full:
                pass

            with self._det_lock:
                detections = list(self._latest_detections)
                det_time = self._latest_det_time
            det_age = time.time() - det_time
            if det_age > 0.085:
                detections = []

            # Lock onto ONE head at a time; yield cleanly if user manually pulled mouse away
            prev_det_time = self._last_consumed_det_time
            prev_locked = self._locked_head
            is_firing_now = _is_left_mouse_down()
            if time.time() < self._manual_yield_until and not is_firing_now:
                self._locked_head = None
                self.current_head = None
            else:
                self.current_head = self._select_locked_head(detections, crosshair_x, crosshair_y)
            active_detections = [self.current_head] if self.current_head is not None else []
            new_det_arrived = (det_time != prev_det_time)

            if new_det_arrived:
                self._last_consumed_det_time = det_time
                self.head_detector.apply_llm_strategy(self.llm_controller)
                if self.current_head is not None:
                    raw_hx, raw_hy = self.head_detector.get_head_center(self.current_head)
                    head_y_bias = max(-10.0, min(0.0, float(getattr(self.llm_controller, "_head_y_bias", 0.0))))
                    raw_hy = max(
                        self.current_head["y"] + 1.0,
                        min(self.current_head["y"] + self.current_head["h"] * 0.55, raw_hy + head_y_bias),
                    )
                    same_target = (prev_locked is not None and self._smooth_head_xy is not None)

                    # Manual pull-away detection: release lock immediately if user actively flicks mouse away
                    raw_err_x = raw_hx - crosshair_x
                    raw_err_y = raw_hy - crosshair_y
                    if same_target and self._prev_raw_err is not None and not is_firing_now:
                        prev_dist = math.hypot(self._prev_raw_err[0], self._prev_raw_err[1])
                        curr_dist = math.hypot(raw_err_x, raw_err_y)
                        head_shift = (
                            math.hypot(raw_hx - self._prev_head_pos[0], raw_hy - self._prev_head_pos[1])
                            if self._prev_head_pos is not None else 0.0
                        )
                        # Only yield when crosshair deliberately pulls away (>24px jump in one cycle while enemy isn't sprinting)
                        if curr_dist > prev_dist + 24.0 and head_shift < 14.0:
                            self._manual_yield_until = time.time() + 0.40
                            self._locked_head = None
                            self.current_head = None
                            active_detections = []
                            self._smooth_head_xy = None
                            self._prev_head_pos = None
                            self._head_vel_xy = (0.0, 0.0)
                            self._move_budget_x = 0.0
                            self._move_budget_y = 0.0
                            self._move_chunks_left = 0
                            self._prev_det_err = None
                            self._prev_raw_err = None
                            self._sent_since_last_det_x = 0.0
                            self._sent_since_last_det_y = 0.0
                            same_target = False

                    if self.current_head is not None:
                        # Calibrate real MSI screen pixels per SendInput count before clearing sent deltas
                        if same_target and self._prev_raw_err is not None:
                            if abs(self._sent_since_last_det_x) >= 1.5:
                                obs_dx = self._prev_raw_err[0] - raw_err_x
                                if obs_dx * self._sent_since_last_det_x > 0 and abs(obs_dx) >= 1.5:
                                    k_x = max(0.5, min(30.0, abs(obs_dx) / abs(self._sent_since_last_det_x)))
                                    self._kx = (0.60 * self._kx + 0.40 * k_x) if self._kx_calibrated else k_x
                                    self._kx_calibrated = True
                            if abs(self._sent_since_last_det_y) >= 1.5:
                                obs_dy = self._prev_raw_err[1] - raw_err_y
                                if obs_dy * self._sent_since_last_det_y > 0 and abs(obs_dy) >= 1.5:
                                    k_y = max(0.5, min(30.0, abs(obs_dy) / abs(self._sent_since_last_det_y)))
                                    self._ky = (0.60 * self._ky + 0.40 * k_y) if self._ky_calibrated else k_y
                                    self._ky_calibrated = True

                        # Estimate camera-compensated enemy velocity; reset immediately on strafe reversal or stop
                        if same_target and self._prev_head_pos is not None:
                            cam_dx = self._sent_since_last_det_x * self._kx
                            cam_dy = self._sent_since_last_det_y * self._ky
                            true_dvx = (raw_hx - self._prev_head_pos[0]) + cam_dx
                            true_dvy = (raw_hy - self._prev_head_pos[1]) + cam_dy
                            if abs(true_dvx) <= 45.0 and abs(true_dvy) <= 35.0:
                                old_vx, old_vy = self._head_vel_xy
                                if true_dvx * old_vx < 0:
                                    vx = true_dvx
                                elif abs(true_dvx) < 0.8:
                                    vx = 0.20 * old_vx
                                else:
                                    vx = 0.45 * old_vx + 0.55 * true_dvx
                                if true_dvy * old_vy < 0:
                                    vy = true_dvy
                                elif abs(true_dvy) < 0.8:
                                    vy = 0.20 * old_vy
                                else:
                                    vy = 0.45 * old_vy + 0.55 * true_dvy
                                self._head_vel_xy = (vx, vy)
                            else:
                                self._head_vel_xy = (0.0, 0.0)
                        else:
                            self._head_vel_xy = (0.0, 0.0)
                        self._prev_head_pos = (raw_hx, raw_hy)
                        self._prev_raw_err = (raw_err_x, raw_err_y)

                        self._sent_since_last_det_x = 0.0
                        self._sent_since_last_det_y = 0.0
                        # Predictive running lead so aim tracks a sprinting enemy's head smoothly instead of trailing behind
                        lead_x = max(-16.0, min(16.0, self._head_vel_xy[0] * 0.75)) if abs(self._head_vel_xy[0]) >= 1.2 else 0.0
                        lead_y = max(-8.0, min(8.0, self._head_vel_xy[1] * 0.45)) if abs(self._head_vel_xy[1]) >= 1.2 else 0.0
                        aim_hx = raw_hx + lead_x
                        aim_hy = max(
                            self.current_head["y"] + 1.0,
                            min(self.current_head["y"] + self.current_head["h"] * 0.55, raw_hy + lead_y),
                        )
                        self._smooth_head_xy = (aim_hx, aim_hy)

                        # Point crosshair smoothly to the head dot without overshooting
                        if self.aim_active and self._mouse_locked_now:
                            err_x = aim_hx - crosshair_x
                            err_y = aim_hy - crosshair_y
                            err_dist = math.hypot(err_x, err_y)
                            inner_deadzone = max(2.0, min(self.current_head["w"], self.current_head["h"]) * 0.14)
                            dead_x = max(inner_deadzone, 0.55 * self._kx)
                            dead_y = max(inner_deadzone, 0.55 * self._ky)
                            if abs(err_x) > dead_x or abs(err_y) > dead_y:
                                if err_dist <= 18.0:
                                    gain = getattr(FreeFireSpecific, "AIM_SETTLE_GAIN", 0.58)
                                elif is_firing_now:
                                    gain = getattr(FreeFireSpecific, "AIM_LOCK_STRENGTH", 0.72)
                                else:
                                    gain = getattr(FreeFireSpecific, "AIM_SOFT_ASSIST_GAIN", 0.55)
                                if not (self._kx_calibrated and self._ky_calibrated):
                                    gain = min(gain, 0.45)
                                llm_gain = max(0.85, min(1.25, float(getattr(self.llm_controller, "_aim_gain", 1.0))))
                                gain = min(0.92, gain * llm_gain)
                                if _is_right_mouse_down():
                                    gain *= getattr(FreeFireSpecific, "SCOPE_DAMPING_FACTOR", 0.65)
                                bx = (err_x * gain) / self._kx if abs(err_x) > dead_x else 0.0
                                by = (err_y * gain) / self._ky if abs(err_y) > dead_y else 0.0
                                bmag = math.hypot(bx, by)
                                max_b = float(AntiDetection.MAX_PX_PER_FRAME) if (self._kx_calibrated and self._ky_calibrated) else 6.0
                                if bmag > max_b:
                                    bx *= max_b / bmag
                                    by *= max_b / bmag
                                self._move_budget_x = bx
                                self._move_budget_y = by
                                # Instant single-tick pre-fire snap onto the head dot before player presses fire
                                self._move_chunks_left = 1 if (not is_firing_now and err_dist <= 55.0) or bmag <= 8.0 else 2
                                self._prev_det_err = (err_x, err_y)
                            else:
                                self._move_budget_x = 0.0
                                self._move_budget_y = 0.0
                                self._move_chunks_left = 0
                                self._prev_det_err = None
                        else:
                            self._move_budget_x = 0.0
                            self._move_budget_y = 0.0
                            self._move_chunks_left = 0
                            self._prev_det_err = None
                else:
                    self._smooth_head_xy = None
                    self._prev_head_pos = None
                    self._head_vel_xy = (0.0, 0.0)
                    self._move_budget_x = 0.0
                    self._move_budget_y = 0.0
                    self._move_chunks_left = 0
                    self._prev_det_err = None
                    self._prev_raw_err = None
                    self._sent_since_last_det_x = 0.0
                    self._sent_since_last_det_y = 0.0
            
            # Detect manual bullet firing (VK_LBUTTON press) and resolve pending shot feedback
            if self._mouse_locked_now:
                self._track_manual_shot_outcomes(frame, crosshair_x, crosshair_y, is_pointer_mode)

            # Update frame buffer
            self.frame_buffer.add_frame(frame)
            
            # Update LLM state (strictly single locked head only)
            self.llm_controller.update_state(
                detections=active_detections,
                crosshair_pos=(crosshair_x, crosshair_y),
                weapon="unknown",
                is_aiming=(self.aim_active and self._mouse_locked_now),
            )
            
            decision = {"action": "hold", "correction": (0, 0), "confidence": 0.0}
            if self.current_head is not None and self._mouse_locked_now:
                if decision_cooldown > 0:
                    decision_cooldown -= 1
                else:
                    decision = self.llm_controller.make_decision()
                    wait_ms = decision.get("wait_ms", 0)
                    decision_cooldown = int(wait_ms / frame_ms) if wait_ms > 0 else 0

            action = decision.get("action", "hold")

            # Spend the bounded budget smoothly across 3 ticks, then hold until next detector frame
            if not (self.aim_active and self._mouse_locked_now and self.current_head is not None):
                self._move_budget_x = 0.0
                self._move_budget_y = 0.0
                self._move_chunks_left = 0
                self._subpixel_x = 0.0
                self._subpixel_y = 0.0
                if self.aim_active and not self._mouse_locked_now:
                    decision = {"action": "standby_unlocked", "correction": (0, 0), "confidence": 0.0}
            elif self._move_chunks_left > 0 and (abs(self._move_budget_x) > 0.05 or abs(self._move_budget_y) > 0.05):
                step_dx = self._move_budget_x / self._move_chunks_left
                step_dy = self._move_budget_y / self._move_chunks_left
                self._move_budget_x -= step_dx
                self._move_budget_y -= step_dy
                self._move_chunks_left -= 1
                mx, my = self._apply_correction({"dx": step_dx, "dy": step_dy})
                self._sent_since_last_det_x += mx
                self._sent_since_last_det_y += my
                self.anti_detection.record_movement(mx, my)
                decision = {
                    "action": "aim_correction",
                    "correction": (mx, my),
                    "confidence": self.current_head.get("confidence", 0.0),
                }
            elif self._prev_det_err is None:
                decision = {
                    "action": "locked_on_head",
                    "correction": (0, 0),
                    "confidence": self.current_head.get("confidence", 0.0),
                }

            if self.auto_fire and action == "shoot" and self.aim_active:
                pre_frame = frame
                self._fire_shot()
                self.shots_recorded += 1
                time.sleep(0.035)
                post_frame = self.capture.capture_frame()
                if post_frame is None:
                    post_frame = frame
                dmg = self.damage_detector.analyze_damage(
                    post_frame, pre_frame, center=(crosshair_x, crosshair_y)
                )
                hit_type = dmg["hit_type"]
                if hit_type == "none":
                    aligned = (
                        self.current_head is not None
                        and self.head_detector.is_head_in_view(
                            self.current_head, crosshair_x, crosshair_y,
                            tolerance=max(12, int(self.current_head["w"] * 0.7))
                        )
                    )
                    hit_type = "head" if aligned else "miss"
                hit = hit_type in ("head", "body")
                if hit_type == "head":
                    self.hits_recorded += 1
                self.llm_controller.record_hit(hit, hit_type=hit_type)
                self.anti_detection.record_shot(time.time(), hit=hit)
            
            elif self.auto_fire and action == "burst_fire" and self.aim_active:
                pre_frame = frame
                for _ in range(FreeFireSpecific.BURST_SHOT_COUNT):
                    self._fire_shot()
                    self.shots_recorded += 1
                    time.sleep(FreeFireSpecific.BURST_INTERVAL_MS / 1000)
                post_frame = self.capture.capture_frame()
                if post_frame is None:
                    post_frame = frame
                dmg = self.damage_detector.analyze_damage(
                    post_frame, pre_frame, center=(crosshair_x, crosshair_y)
                )
                hit_type = dmg["hit_type"]
                if hit_type == "none":
                    aligned = (
                        self.current_head is not None
                        and self.head_detector.is_head_in_view(
                            self.current_head, crosshair_x, crosshair_y,
                            tolerance=max(12, int(self.current_head["w"] * 0.7))
                        )
                    )
                    hit_type = "head" if aligned else "miss"
                hit = hit_type in ("head", "body")
                if hit_type == "head":
                    self.hits_recorded += FreeFireSpecific.BURST_SHOT_COUNT
                for _ in range(FreeFireSpecific.BURST_SHOT_COUNT):
                    self.anti_detection.record_shot(time.time(), hit=hit)
                self.llm_controller.record_hit(hit, hit_type=hit_type)
            
            # Update play time
            self.total_play_time = time.time() - self._start_time
            
            # Debug overlay (render only the single active locked head)
            if self.debug:
                self._draw_overlay(frame, active_detections, decision)
            
            # Sleep to match MSI App Player target FPS
            elapsed = time.perf_counter() - frame_start
            sleep_time = max(0.0, target_frame_time - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    def _select_locked_head(self, detections: list, crosshair_x: float, crosshair_y: float):
        """
        Lock onto ONE confirmed enemy head inside the crosshair FOV cone.
        Requires 2-frame consistency (or high confidence >= 0.60) on new targets so
        single-frame false positives never drag the mouse away from the real enemy.
        """
        now = time.time()
        cfg_fov = float(getattr(FreeFireSpecific, "AIM_FOV_RADIUS_PX", 80))
        view_w = float(self.capture.capture_region.get("width", 1226)) if hasattr(self, "capture") else 1226.0
        base_fov = max(cfg_fov, view_w * 0.068)
        follow_fov = base_fov + 45.0 if self._locked_head is not None else base_fov
        in_fov = []
        for det in detections:
            hx, hy = self.head_detector.get_head_center(det)
            if math.hypot(hx - crosshair_x, hy - crosshair_y) <= follow_fov:
                in_fov.append(det)

        is_moving_target = math.hypot(self._head_vel_xy[0], self._head_vel_xy[1]) >= 2.0
        hold_s = 0.065 if is_moving_target else 0.035

        if not in_fov:
            if self._locked_head is not None and (now - self._locked_head_time) < hold_s:
                lx, ly = self.head_detector.get_head_center(self._locked_head)
                if math.hypot(lx - crosshair_x, ly - crosshair_y) <= follow_fov:
                    self._prev_frame_dets = list(in_fov)
                    return self._locked_head
            self._locked_head = None
            self._prev_frame_dets = list(in_fov)
            return None

        if self._locked_head is not None:
            lx, ly = self.head_detector.get_head_center(self._locked_head)
            match_radius = max(75.0, max(self._locked_head["w"], self._locked_head["h"]) * 3.0)
            best_match = None
            best_match_dist = float("inf")
            for det in in_fov:
                dx, dy = self.head_detector.get_head_center(det)
                d = math.hypot(dx - lx, dy - ly)
                if d <= match_radius and d < best_match_dist:
                    best_match_dist = d
                    best_match = det
            if best_match is not None:
                self._locked_head = best_match
                self._locked_head_time = now
                self._prev_frame_dets = list(in_fov)
                return best_match
            if (now - self._locked_head_time) < hold_s:
                self._prev_frame_dets = list(in_fov)
                return self._locked_head

        # Restrict new target acquisition strictly to base_fov (only active follow uses follow_fov)
        in_fov = [
            det for det in in_fov
            if math.hypot(
                self.head_detector.get_head_center(det)[0] - crosshair_x,
                self.head_detector.get_head_center(det)[1] - crosshair_y,
            ) <= base_fov
        ]
        if not in_fov:
            self._locked_head = None
            self._prev_frame_dets = []
            return None

        # Confirm new target immediately when high-conf (>=0.62) or across 2 frames
        confirmed_candidates = []
        for det in in_fov:
            if det.get("confidence", 0.0) >= 0.62:
                confirmed_candidates.append(det)
                continue
            dx, dy = self.head_detector.get_head_center(det)
            if any(
                math.hypot(dx - (p["x"] + p["w"] * 0.5), dy - (p["y"] + p["h"] * 0.44)) <= 45.0
                for p in self._prev_frame_dets
            ):
                confirmed_candidates.append(det)

        self._prev_frame_dets = list(in_fov)
        best = self.head_detector.get_best_head_target(confirmed_candidates, crosshair_x, crosshair_y)
        if best is not None:
            self._locked_head = best
            self._locked_head_time = now
        return best

    def _get_aim_origin(self, frame: np.ndarray) -> tuple:
        """
        Use the visible mouse pointer inside HD-Player if cursor is unlocked,
        otherwise use viewport center (Free Fire locked-cursor FPS mode).
        Returns (x, y, is_pointer_mode).
        """
        h, w = frame.shape[:2]
        visible, px, py = _get_cursor_screen_pos()
        if visible:
            reg = self.capture.capture_region
            left, top = reg["left"], reg["top"]
            if left <= px < left + w and top <= py < top + h:
                rel_x, rel_y = px - left, py - top
                if math.hypot(rel_x - w * 0.5, rel_y - h * 0.5) > 8.0:
                    return (int(rel_x), int(rel_y), True)
        return (int(round(w * self._crosshair_norm[0])), int(round(h * self._crosshair_norm[1])), False)

    def _track_manual_shot_outcomes(
        self, frame: np.ndarray, crosshair_x: float, crosshair_y: float, is_pointer_mode: bool
    ):
        """
        When the player fires a bullet, track the exact head position & red/white damage
        popup right after the shot to calibrate aim bias and train the CNN on verified headshots.
        """
        now = time.time()
        lbutton_down = _is_left_mouse_down()
        shot_edge = lbutton_down and not self._prev_lbutton_down
        self._prev_lbutton_down = lbutton_down

        # On fire-button click, immediately snap any tiny remaining offset onto head before logging pre_frame
        if (
            shot_edge
            and self.aim_active
            and not is_pointer_mode
            and self.current_head is not None
            and self._smooth_head_xy is not None
        ):
            rem_x = self._smooth_head_xy[0] - crosshair_x
            rem_y = self._smooth_head_xy[1] - crosshair_y
            rem_dist = math.hypot(rem_x, rem_y)
            dead = max(1.5, min(self.current_head["w"], self.current_head["h"]) * 0.12)
            if rem_dist > dead and abs(self._sent_since_last_det_x) < 1.0 and abs(self._sent_since_last_det_y) < 1.0:
                gain = getattr(FreeFireSpecific, "AIM_LOCK_STRENGTH", 0.72)
                max_snap = float(AntiDetection.MAX_PX_PER_FRAME) if (self._kx_calibrated and self._ky_calibrated) else 6.0
                bx = max(-max_snap, min(max_snap, (rem_x * gain) / self._kx))
                by = max(-max_snap, min(max_snap, (rem_y * gain) / self._ky))
                mx, my = self._apply_correction({"dx": bx, "dy": by})
                self._sent_since_last_det_x += mx
                self._sent_since_last_det_y += my
                self._move_budget_x = 0.0
                self._move_budget_y = 0.0
                self._move_chunks_left = 0

        # Record pre-shot snapshot when firing in-game (FPS mode or actively locked onto a head)
        if shot_edge and self.aim_active and (not is_pointer_mode or self.current_head is not None):
            if now - self._last_shot_track_time >= 0.10:
                self._last_shot_track_time = now
                self.shots_recorded += 1
                self.llm_controller.state.shots_fired += 1
                self.llm_controller.state.last_shot_time = now
                self._pending_shots.append({
                    "shot_time": now,
                    "pre_frame": frame.copy(),
                    "crosshair": (crosshair_x, crosshair_y),
                    "locked_head": dict(self.current_head) if self.current_head is not None else None,
                    "smooth_xy": self._smooth_head_xy,
                    "resolved": False,
                })

        # Evaluate pending shots 35ms..200ms after firing for red (head) or white (body) damage
        h_img, w_img = frame.shape[:2]
        remaining = deque(maxlen=6)
        for shot in self._pending_shots:
            if shot["resolved"]:
                continue
            age = now - shot["shot_time"]
            if age < 0.035:
                remaining.append(shot)
                continue

            eval_center = shot["smooth_xy"] if shot["smooth_xy"] is not None else shot["crosshair"]
            dmg = self.damage_detector.analyze_damage(frame, shot["pre_frame"], center=eval_center)
            hit_type = dmg["hit_type"]

            if hit_type == "head":
                shot["resolved"] = True
                self.hits_recorded += 1
                self.llm_controller.calibrate_head_from_shot(
                    "head",
                    locked_head=shot["locked_head"],
                    damage_center=dmg["head_damage_center"],
                    crosshair_pos=shot["crosshair"],
                )
                self.anti_detection.record_shot(shot["shot_time"], hit=True)
                if self.background_trainer is not None:
                    verified_box = shot["locked_head"]
                    if verified_box is None and dmg["head_damage_center"] is not None:
                        rx, ry = dmg["head_damage_center"]
                        verified_box = {
                            "x": max(0.0, rx - 14.0),
                            "y": max(0.0, ry - 14.0),
                            "w": min(float(w_img), 28.0),
                            "h": min(float(h_img), 28.0),
                        }
                    if verified_box is not None:
                        self.background_trainer.record_verified_shot(
                            shot["pre_frame"], verified_box, is_headshot=True
                        )
            elif hit_type == "body":
                shot["resolved"] = True
                self.llm_controller.calibrate_head_from_shot(
                    "body",
                    locked_head=shot["locked_head"],
                    damage_center=dmg["body_damage_center"],
                    crosshair_pos=shot["crosshair"],
                )
                self.anti_detection.record_shot(shot["shot_time"], hit=True)
                if self.background_trainer is not None and dmg["body_damage_center"] is not None:
                    bx, by = dmg["body_damage_center"]
                    body_box = {"x": bx - 16.0, "y": by - 16.0, "w": 32.0, "h": 32.0}
                    self.background_trainer.record_verified_shot(
                        frame, body_box, is_headshot=False
                    )
            elif age <= 0.20:
                remaining.append(shot)
            else:
                # Expired with neither red nor white damage -> miss if a head was locked
                if shot["locked_head"] is not None:
                    self.llm_controller.calibrate_head_from_shot("miss")
                    self.anti_detection.record_shot(shot["shot_time"], hit=False)

        self._pending_shots = remaining

    def _apply_correction(self, correction: dict) -> tuple:
        """Apply mouse correction to aim at target; returns integer (move_x, move_y) sent."""
        dx = correction.get("dx", 0)
        dy = correction.get("dy", 0)
        
        # Apply fatigue factor & accumulate sub-pixel deltas so small moves aren't dropped
        fatigue = self.anti_detection.get_fatigue_factor()
        self._subpixel_x += dx * fatigue
        self._subpixel_y += dy * fatigue

        move_x = int(round(self._subpixel_x))
        move_y = int(round(self._subpixel_y))
        self._subpixel_x -= move_x
        self._subpixel_y -= move_y

        if move_x == 0 and move_y == 0:
            return (0, 0)

        try:
            _send_relative_mouse(move_x, move_y)
            return (move_x, move_y)
        except Exception as e:
            logger = logging.getLogger("AimAssist.Main")
            logger.debug(f"Mouse move error: {e}")
            return (0, 0)
    
    def _fire_shot(self):
        """Simulate a shot (left click)"""
        try:
            pyautogui.click()
        except Exception as e:
            logger = logging.getLogger("AimAssist.Main")
            logger.debug(f"Shot error: {e}")
    
    def _draw_overlay(self, frame: np.ndarray, detections: list, decision: dict):
        """Draw debug overlay on screen"""
        if not VisualFeedback.SHOW_OVERLAY:
            return
        
        # Throttle OpenCV preview rendering to ~45 Hz so GUI never bottlenecks 144 FPS aim
        now_ui = time.perf_counter()
        if (now_ui - self._last_overlay_time) < 0.022:
            return
        self._last_overlay_time = now_ui

        overlay = frame.copy()
        
        # Draw detected enemy bodies and heads (self-character already excluded)
        for det in detections:
            if det.get("body_box"):
                bx, by, bw, bh = [int(v) for v in det["body_box"]]
                cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), VisualFeedback.BODY_BOX_COLOR, 1)

            x = int(det["x"])
            y = int(det["y"])
            w = int(det["w"])
            h = int(det["h"])
            
            # Draw box
            color = VisualFeedback.HEAD_BOX_COLOR
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
            
            # Draw confidence text
            conf_text = f"{det['confidence']:.2f}"
            cv2.putText(overlay, conf_text, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw headshot target point (upper head crown)
            hcx, hcy = self.head_detector.get_head_center(det)
            cv2.circle(overlay, (int(hcx), int(hcy)), 3, (255, 0, 0), -1)
        
        # Draw crosshair-locked model view & aim-assist FOV circle around crosshair
        fov_r = int(getattr(FreeFireSpecific, "AIM_FOV_RADIUS_PX", 120))
        ch_x, ch_y, _ = self._get_aim_origin(frame)
        cv2.circle(overlay, (ch_x, ch_y), fov_r, (120, 120, 120), 1)
        h_img, w_img = overlay.shape[:2]
        roi_w = max(280, int(w_img * 0.34))
        roi_h = max(240, int(h_img * 0.44))
        zx1 = max(0, min(w_img - roi_w, int(ch_x - roi_w * 0.5)))
        zy1 = max(0, min(h_img - roi_h, int(ch_y - roi_h * 0.5)))
        cv2.rectangle(overlay, (zx1, zy1), (zx1 + roi_w, zy1 + roi_h), (0, 180, 180), 1)

        # Draw crosshair dot (exact point steered to the detected head dot)
        cv2.circle(overlay, (ch_x, ch_y), 4, (0, 0, 0), -1)
        cv2.circle(overlay, (ch_x, ch_y), 3, (255, 255, 255), -1)

        # Draw aim line from crosshair dot to locked head dot
        if self.aim_active and self.current_head:
            cx, cy = self._smooth_head_xy if self._smooth_head_xy is not None else self.head_detector.get_head_center(self.current_head)
            cv2.line(overlay, (ch_x, ch_y),
                    (int(cx), int(cy)), VisualFeedback.AIM_LINE_COLOR, 2)
            # Highlight the locked single head target with a distinct ring
            cv2.circle(overlay, (int(cx), int(cy)), 6, (0, 255, 255), 2)

        # 2x Magnified Crosshair Zoom Inset (top-right corner) for clear visual head lock
        h_img, w_img = overlay.shape[:2]
        if w_img >= 480 and h_img >= 360:
            crop_r = 90
            mx1 = max(0, min(w_img - 2 * crop_r, ch_x - crop_r))
            my1 = max(0, min(h_img - 2 * crop_r, ch_y - crop_r))
            zoom_src = overlay[my1:my1 + 2 * crop_r, mx1:mx1 + 2 * crop_r]
            if zoom_src.size > 0:
                pip_sz = 220
                pip = cv2.resize(zoom_src, (pip_sz, pip_sz), interpolation=cv2.INTER_LINEAR)
                cv2.rectangle(pip, (0, 0), (pip_sz - 1, pip_sz - 1), (0, 255, 255), 2)
                cv2.putText(pip, "2x Crosshair Zoom", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                px_off = w_img - pip_sz - 10
                overlay[10:10 + pip_sz, px_off:px_off + pip_sz] = pip
        
        # Draw FPS (capture FPS matched to MSI / display + async detector FPS)
        fps = self.capture.get_fps()
        cv2.putText(overlay, f"FPS: {fps:.1f} / {self.target_fps} (MSI) | Det: {self._det_fps:.1f}", (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        
        # Draw decision info
        decision_text = f"Action: {decision.get('action', 'N/A')}"
        cv2.putText(overlay, decision_text, (10, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Draw aim assist & MSI mouse-lock status
        if not self.aim_active:
            status = "OFF"
            status_color = (0, 0, 255)
        elif self.mouse_locked_only and not self._mouse_locked_now:
            status = "MOUSE FREE (Unlocked in MSI)"
            status_color = (0, 200, 255)
        else:
            status = f"ACTIVE (Kx={self._kx:.2f}, Ky={self._ky:.2f})"
            status_color = (0, 255, 0)
        cv2.putText(overlay, f"Aim: {status}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
        
        # Show overlay (convert RGB capture -> BGR for OpenCV imshow)
        cv2.imshow("Free Fire Aim Assist", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self._running = False
    
    def toggle_aim(self):
        """Toggle aim assist on/off (debounced to prevent key-repeat bounce)"""
        now = time.time()
        if now - self._last_toggle_time < 0.35:
            return
        self._last_toggle_time = now
        self.aim_active = not self.aim_active
        logger = logging.getLogger("AimAssist.Main")
        logger.info(f"Aim assist {'activated' if self.aim_active else 'deactivated'}")
        
        if not self.aim_active:
            self._locked_head = None
            self._smooth_head_xy = None
            self._move_budget_x = 0.0
            self._move_budget_y = 0.0
            self._move_chunks_left = 0
            self._prev_det_err = None
            self._sent_since_last_det_x = 0.0
            self._sent_since_last_det_y = 0.0
            self._subpixel_x = 0.0
            self._subpixel_y = 0.0
            self.llm_controller.reset()
            self.human_mouse.reset()
            self.anti_detection.reset()
    
    def toggle_pause(self):
        """Toggle pause (debounced to prevent key-repeat bounce)"""
        now = time.time()
        if now - self._last_pause_time < 0.35:
            return
        self._last_pause_time = now
        self._pause = not self._pause
        logger = logging.getLogger("AimAssist.Main")
        logger.info(f"Aim assist {'paused' if self._pause else 'resumed'}")
    
    def stop(self):
        """Stop the aim assist"""
        self._running = False
        if self.background_trainer is not None:
            self.background_trainer.stop()
        self.capture.release()
        
        # Close overlay window
        if self.debug:
            cv2.destroyAllWindows()
        
        logger = logging.getLogger("AimAssist.Main")
        logger.info("Aim assist stopped")
    
    def get_status(self) -> dict:
        """Get current status of the aim assist"""
        return {
            "running": self._running,
            "aim_active": self.aim_active,
            "paused": self._pause,
            "fps": self.capture.get_fps(),
            "detections": 1 if self.current_head else 0,
            "shots": self.shots_recorded,
            "hits": self.hits_recorded,
            "play_time": self.total_play_time,
            "decision": self.llm_controller.get_decision_summary(),
            "movement_stats": self.anti_detection.get_movement_stats(),
            "shot_pattern": self.anti_detection.check_shot_pattern(),
        }


# ==================== KEYBOARD HANDLER ====================
import threading
import keyboard


class KeyboardHandler:
    """Handles keyboard shortcuts for aim assist control"""
    
    def __init__(self, aim_assist: FreeFireAimAssist):
        self.aim_assist = aim_assist
        self._running = False
    
    def start(self):
        """Start listening for keyboard shortcuts"""
        self._running = True
        
        # Register hotkeys
        keyboard.add_hotkey('ctrl+shift+q', self._on_quit, suppress=True)
        keyboard.add_hotkey('ctrl+shift+a', self._on_toggle_aim, suppress=True)
        keyboard.add_hotkey('ctrl+shift+p', self._on_pause, suppress=True)
        
        logger = logging.getLogger("AimAssist.Keyboard")
        logger.info("Keyboard shortcuts registered")
        logger.info("  CTRL+Shift+Q - Quit")
        logger.info("  CTRL+Shift+A - Toggle Aim Assist")
        logger.info("  CTRL+Shift+P - Pause/Resume")
        
        # Keep running
        while self._running:
            time.sleep(0.1)
    
    def _on_quit(self):
        logger = logging.getLogger("AimAssist.Keyboard")
        logger.info("Quit shortcut pressed")
        self._running = False
        self.aim_assist.stop()
    
    def _on_toggle_aim(self):
        self.aim_assist.toggle_aim()
    
    def _on_pause(self):
        self.aim_assist.toggle_pause()
    
    def stop(self):
        self._running = False
        keyboard.unhook_all()


# ==================== MAIN ====================
def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Free Fire Headshot Aim Assist")
    parser.add_argument("--debug", action="store_true", help="Enable debug overlay")
    parser.add_argument("--on", action="store_true", help="Start with aim assist activated (default)")
    parser.add_argument("--off", action="store_true", help="Start with aim assist deactivated")
    parser.add_argument("--auto-fire", action="store_true", help="Enable automatic left-click shooting (default: mouse aim assist only)")
    parser.add_argument("--allow-unlocked", action="store_true",
                       help="Allow assist even when mouse is unlocked (default: only when mouse is locked in MSI)")
    parser.add_argument("--fps", type=int, default=None,
                       help="Override capture/aim FPS (default: auto-match MSI App Player & display Hz)")
    parser.add_argument("--train", action="store_true", help="Enter training mode")
    parser.add_argument("--auto-train", action="store_true",
                       help="Continuously auto-label and train in background during live gameplay (default)")
    parser.add_argument("--no-auto-train", action="store_true",
                       help="Disable automatic background training while playing")
    parser.add_argument("--auto-train-interval", type=float, default=20.0,
                       help="Seconds between background retraining cycles")
    parser.add_argument("--model", type=str, default=None, help="Path to trained model")
    parser.add_argument("--window", nargs=4, type=int, default=None,
                       help="Window position and size: left top width height")
    
    args = parser.parse_args()
    
    # Custom window settings
    manual_region = None
    if args.window:
        ScreenCapture.WINDOW_LEFT = args.window[0]
        ScreenCapture.WINDOW_TOP = args.window[1]
        ScreenCapture.WINDOW_WIDTH = args.window[2]
        ScreenCapture.WINDOW_HEIGHT = args.window[3]
        manual_region = {
            "left": args.window[0],
            "top": args.window[1],
            "width": args.window[2],
            "height": args.window[3],
        }
    
    # Training mode
    if args.train:
        from train_model import main as train_main
        train_main()
        return
    
    # Create aim assist (auto-trains in background while playing unless --no-auto-train is set)
    aim_assist = FreeFireAimAssist(
        debug=args.debug,
        auto_train=(not args.no_auto_train),
        auto_train_interval=args.auto_train_interval,
        manual_region=manual_region,
        start_active=(not args.off),
        target_fps=args.fps,
        auto_fire=args.auto_fire,
        mouse_locked_only=(not args.allow_unlocked),
    )
    
    # Load custom model if provided
    if args.model:
        aim_assist.head_detector.load_model(args.model)
    
    # Start keyboard handler in separate thread
    kb_handler = KeyboardHandler(aim_assist)
    kb_thread = threading.Thread(target=kb_handler.start, daemon=True)
    kb_thread.start()
    
    # Start aim assist
    aim_assist.start()
    
    # Cleanup
    kb_handler.stop()


if __name__ == "__main__":
    main()
