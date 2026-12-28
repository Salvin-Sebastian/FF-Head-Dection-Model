"""
Screen Capture Module for MSI Game Booster / BlueStacks (HD-Player) + Free Fire
Automatically locates and captures ONLY the HD-Player emulator viewport,
preventing desktop/terminal/training UI windows from appearing in training or inference.
"""
import ctypes
import ctypes.wintypes as wt
import json
import logging
import os
import re
import time
from collections import deque

import cv2
import mss
import numpy as np

from config import ScreenCapture

logger = logging.getLogger("AimAssist.ScreenCapture")

# Win32 constants
_PW_RENDERFULLCONTENT = 2
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_DIB_RGB_COLORS = 0
_BI_RGB = 0
_ENUM_CURRENT_SETTINGS = -1


def ensure_dpi_aware():
    """Make process DPI-aware so Win32 client rects and mss grab use physical pixels."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


ensure_dpi_aware()


class _CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("flags", wt.DWORD),
        ("hCursor", wt.HANDLE),
        ("ptScreenPos", wt.POINT),
    ]


class _DEVMODEW(ctypes.Structure):
    _fields_ = [
        ("dmDeviceName", wt.WCHAR * 32),
        ("dmSpecVersion", wt.WORD),
        ("dmDriverVersion", wt.WORD),
        ("dmSize", wt.WORD),
        ("dmDriverExtra", wt.WORD),
        ("dmFields", wt.DWORD),
        ("dmPosition_x", wt.LONG),
        ("dmPosition_y", wt.LONG),
        ("dmDisplayOrientation", wt.DWORD),
        ("dmDisplayFixedOutput", wt.DWORD),
        ("dmColor", wt.SHORT),
        ("dmDuplex", wt.SHORT),
        ("dmYResolution", wt.SHORT),
        ("dmTTOption", wt.SHORT),
        ("dmCollate", wt.SHORT),
        ("dmFormName", wt.WCHAR * 32),
        ("dmLogPixels", wt.WORD),
        ("dmBitsPerPel", wt.DWORD),
        ("dmPelsWidth", wt.DWORD),
        ("dmPelsHeight", wt.DWORD),
        ("dmDisplayFlags", wt.DWORD),
        ("dmDisplayFrequency", wt.DWORD),
    ]


def get_display_refresh_rate() -> int:
    """Return active Windows monitor refresh rate in Hz (fallback 60)."""
    try:
        dm = _DEVMODEW()
        dm.dmSize = ctypes.sizeof(_DEVMODEW)
        if ctypes.windll.user32.EnumDisplaySettingsW(None, _ENUM_CURRENT_SETTINGS, ctypes.byref(dm)):
            if 30 <= dm.dmDisplayFrequency <= 360:
                return int(dm.dmDisplayFrequency)
    except Exception:
        pass
    return 60


def detect_msi_fps() -> dict:
    """
    Detect MSI App Player / BlueStacks configured FPS from bluestacks.conf
    and match against the active display refresh rate.
    """
    display_hz = get_display_refresh_rate()
    msi_max_fps = None
    high_fps = False
    conf_source = None

    candidate_confs = []
    try:
        import winreg
        for subkey in ("SOFTWARE\\BlueStacks_msi5", "SOFTWARE\\BlueStacks_nxt", "SOFTWARE\\BlueStacks"):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey) as key:
                    for val_name in ("UserDefinedDir", "DataDir"):
                        try:
                            val, _ = winreg.QueryValueEx(key, val_name)
                            if val:
                                candidate_confs.append(os.path.join(val, "bluestacks.conf"))
                                candidate_confs.append(os.path.join(os.path.dirname(val.rstrip("\\/")), "bluestacks.conf"))
                        except OSError:
                            pass
            except OSError:
                pass
    except Exception:
        pass

    prog_data = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
    for folder in ("BlueStacks_msi5", "BlueStacks_nxt", "BlueStacks"):
        candidate_confs.append(os.path.join(prog_data, folder, "bluestacks.conf"))

    for conf_path in candidate_confs:
        if not os.path.isfile(conf_path):
            continue
        try:
            with open(conf_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            high_m = re.findall(r'enable_high_fps="(\d+)"', text)
            max_m = re.findall(r'bst\.instance\.[^.]+\.max_fps="(\d+)"', text)
            if not max_m:
                max_m = re.findall(r'max_fps="(\d+)"', text)
            if high_m:
                high_fps = any(v == "1" for v in high_m)
            if max_m:
                vals = [int(v) for v in max_m if 15 <= int(v) <= 360]
                if vals:
                    msi_max_fps = max(vals)
                    conf_source = conf_path
                    break
        except Exception:
            continue

    if msi_max_fps is None:
        msi_max_fps = display_hz
    if not high_fps and msi_max_fps > 60 and conf_source is not None:
        msi_max_fps = 60

    matched_fps = max(30, min(msi_max_fps, display_hz))
    return {
        "msi_max_fps": int(msi_max_fps),
        "display_hz": int(display_hz),
        "matched_fps": int(matched_fps),
        "high_fps": bool(high_fps),
        "source": conf_source or "display_hz",
    }


def load_freefire_msi_config() -> dict:
    """
    Learn sensitivity, crosshair position, mouse acceleration, and display profile
    directly from MSI App Player's Free Fire MAX InputMapper config (com.dts.freefiremax.cfg)
    and bluestacks.conf.
    """
    profile = {
        "scheme_name": "default",
        "sensitivity_x": 2.0,
        "sensitivity_y": 2.0,
        "sensitivity_ratio_y": 1.0,
        "mouse_acceleration": False,
        "crosshair_norm": (0.5, 0.5),
        "dpi": 440,
        "fb_size": (1920, 1080),
        "source": None,
    }

    base_dirs = []
    try:
        import winreg
        for subkey in ("SOFTWARE\\BlueStacks_msi5", "SOFTWARE\\BlueStacks_nxt", "SOFTWARE\\BlueStacks"):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey) as key:
                    for val_name in ("UserDefinedDir", "DataDir"):
                        try:
                            val, _ = winreg.QueryValueEx(key, val_name)
                            if val:
                                base_dirs.append(val.rstrip("\\/"))
                                base_dirs.append(os.path.dirname(val.rstrip("\\/")))
                        except OSError:
                            pass
            except OSError:
                pass
    except Exception:
        pass

    prog_data = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
    for folder in ("BlueStacks_msi5", "BlueStacks_nxt", "BlueStacks"):
        base_dirs.append(os.path.join(prog_data, folder))

    # Read fb_width, fb_height, dpi from bluestacks.conf if present
    for bdir in base_dirs:
        conf_path = os.path.join(bdir, "bluestacks.conf")
        if os.path.isfile(conf_path):
            try:
                with open(conf_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                w_m = re.findall(r'fb_width="(\d+)"', text)
                h_m = re.findall(r'fb_height="(\d+)"', text)
                d_m = re.findall(r'\.dpi="(\d+)"', text)
                if w_m and h_m:
                    profile["fb_size"] = (int(w_m[-1]), int(h_m[-1]))
                if d_m:
                    profile["dpi"] = int(d_m[-1])
                break
            except Exception:
                pass

    # Prefer UserFiles\com.dts.freefiremax.cfg (user's custom MY_CONFIG), then default InputMapper
    cfg_candidates = []
    for bdir in base_dirs:
        for eng_sub in ("Engine", ""):
            root = os.path.join(bdir, eng_sub) if eng_sub else bdir
            cfg_candidates.append(os.path.join(root, "UserData", "InputMapper", "UserFiles", "com.dts.freefiremax.cfg"))
            cfg_candidates.append(os.path.join(root, "UserData", "InputMapper", "com.dts.freefiremax.cfg"))
            cfg_candidates.append(os.path.join(root, "UserData", "InputMapper", "UserFiles", "com.dts.freefireth.cfg"))
            cfg_candidates.append(os.path.join(root, "UserData", "InputMapper", "com.dts.freefireth.cfg"))

    for cfg_path in cfg_candidates:
        if not os.path.isfile(cfg_path):
            continue
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            schemes = data.get("ControlSchemes", [])
            selected = next((s for s in schemes if s.get("Selected")), schemes[0] if schemes else None)
            if not selected:
                continue
            pan = next((c for c in selected.get("GameControls", []) if c.get("Type") == "Pan"), None)
            if not pan:
                continue
            sx = float(pan.get("Sensitivity", 2.0))
            ratio_y = float(pan.get("SensitivityRatioY", 1.0))
            sy = max(0.3, sx * ratio_y)
            cx = float(pan.get("CrosshairX", 50.0)) / 100.0
            cy = float(pan.get("CrosshairY", 50.0)) / 100.0
            profile.update({
                "scheme_name": selected.get("Name", "Selected"),
                "sensitivity_x": round(sx, 4),
                "sensitivity_y": round(sy, 4),
                "sensitivity_ratio_y": round(ratio_y, 4),
                "mouse_acceleration": bool(pan.get("MouseAcceleration", False)),
                "crosshair_norm": (
                    max(0.45, min(0.55, cx)),
                    max(0.45, min(0.55, cy)),
                ),
                "source": cfg_path,
            })
            break
        except Exception:
            continue

    return profile

_EMULATOR_PROCESS_NAMES = ("hd-player.exe", "bluestacks.exe", "msiappplayer.exe")
_EMULATOR_TITLE_KEYWORDS = ("msi app player", "bluestacks", "hd-player", "free fire")
_IGNORED_TITLE_KEYWORDS = (
    "automated live training",
    "live training",
    "yolo training",
    "free fire aim assist",
    "free fire head annotator",
    "zero-training aim assist",
)


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD),
        ("biWidth", wt.LONG),
        ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD),
        ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wt.DWORD * 3),
    ]


def _get_process_basename(hwnd: int) -> str:
    """Return lowercase executable basename for a window handle, or ''."""
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        hproc = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not hproc:
            return ""
        try:
            buf_len = wt.DWORD(512)
            buf = ctypes.create_unicode_buffer(512)
            if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(buf_len)):
                return buf.value.rsplit("\\", 1)[-1].lower()
        finally:
            kernel32.CloseHandle(hproc)
    except Exception:
        pass
    return ""


def _get_client_screen_rect(hwnd: int) -> dict:
    """Return screen-space client rectangle {'left', 'top', 'width', 'height'} for hwnd."""
    user32 = ctypes.windll.user32
    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    pt = wt.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return {"left": int(pt.x), "top": int(pt.y), "width": int(w), "height": int(h)}


def _find_render_child_hwnd(parent_hwnd: int, parent_rect: dict) -> int:
    """
    Find the inner Android render viewport child window inside HD-Player / MSI App Player
    so emulator title bars and side toolbars are excluded when possible.
    """
    user32 = ctypes.windll.user32
    parent_area = max(1, parent_rect["width"] * parent_rect["height"])
    best_child = parent_hwnd
    best_area = 0

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def child_cb(chwnd, _):
        nonlocal best_child, best_area
        if not user32.IsWindowVisible(chwnd):
            return True
        crect = _get_client_screen_rect(chwnd)
        if not crect:
            return True
        area = crect["width"] * crect["height"]
        # Pick largest child viewport covering >= 60% of parent (excludes tiny sidebars/buttons)
        if area < parent_area * 0.995 and area >= parent_area * 0.60 and area > best_area:
            best_area = area
            best_child = chwnd
        return True

    user32.EnumChildWindows(parent_hwnd, child_cb, 0)
    return best_child


def find_hd_player_window() -> tuple:
    """
    Locate the running HD-Player / MSI App Player / BlueStacks window.

    Returns:
        (target_hwnd, client_rect_dict) or (None, None) if not found/minimized.
    """
    try:
        user32 = ctypes.windll.user32
    except Exception:
        return None, None

    candidates = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def enum_cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True

        length = user32.GetWindowTextLengthW(hwnd)
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value

        title_lower = title.lower()
        if any(bad in title_lower for bad in _IGNORED_TITLE_KEYWORDS):
            return True

        proc_name = _get_process_basename(hwnd)
        is_proc_match = proc_name in _EMULATOR_PROCESS_NAMES
        is_title_match = any(kw in title_lower for kw in _EMULATOR_TITLE_KEYWORDS)

        if not (is_proc_match or is_title_match):
            return True

        crect = _get_client_screen_rect(hwnd)
        if not crect or crect["width"] < 200 or crect["height"] < 150:
            return True

        score = (2 if is_proc_match else 1) * crect["width"] * crect["height"]
        candidates.append((score, hwnd, crect, title))
        return True

    user32.EnumWindows(enum_cb, 0)
    if not candidates:
        return None, None

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, top_hwnd, top_rect, _ = candidates[0]
    render_hwnd = _find_render_child_hwnd(top_hwnd, top_rect)
    render_rect = _get_client_screen_rect(render_hwnd) or top_rect
    return render_hwnd, render_rect


class ScreenCaptureEngine:
    """Captures ONLY the HD-Player / MSI Game Booster viewport"""

    def __init__(self, strict_window: bool = True, manual_region: dict = None):
        self.sct = mss.mss()
        self.strict_window = strict_window
        self.manual_region = dict(manual_region) if manual_region else None
        self.capture_region = dict(self.manual_region) if self.manual_region else {
            "left": ScreenCapture.WINDOW_LEFT,
            "top": ScreenCapture.WINDOW_TOP,
            "width": ScreenCapture.WINDOW_WIDTH,
            "height": ScreenCapture.WINDOW_HEIGHT,
        }
        self._target_hwnd = None
        self._last_window_scan = 0.0
        self._printwindow_broken = set()
        self._frame_times = deque(maxlen=40)
        self.current_fps = 0.0
        self._running = False
        self._timer_period_set = False

        # Match capture FPS to MSI App Player + display refresh rate
        self.fps_info = detect_msi_fps()
        if getattr(ScreenCapture, "AUTO_MATCH_MSI_FPS", True):
            ScreenCapture.CAPTURE_FPS = self.fps_info["matched_fps"]
        self.target_fps = ScreenCapture.CAPTURE_FPS

        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            self._timer_period_set = True
        except Exception:
            pass

        if not self.manual_region:
            self._refresh_target_window(force=True)

    @property
    def has_target_window(self) -> bool:
        return self.manual_region is not None or self._target_hwnd is not None

    def is_hd_player_foreground(self) -> bool:
        """Return True ONLY when HD-Player / MSI App Player is the active foreground window."""
        if self._target_hwnd is None:
            return False
        try:
            user32 = ctypes.windll.user32
            fg = user32.GetForegroundWindow()
            if not fg:
                return False
            GA_ROOT = 2
            fg_root = user32.GetAncestor(fg, GA_ROOT)
            target_root = user32.GetAncestor(self._target_hwnd, GA_ROOT)
            if fg != self._target_hwnd and fg_root != target_root:
                if _get_process_basename(fg) not in _EMULATOR_PROCESS_NAMES:
                    return False
            return True
        except Exception:
            return False

    def is_mouse_locked_for_gaming(self) -> bool:
        """
        Return True ONLY when HD-Player / MSI App Player is the active foreground
        window AND the cursor is hidden (locked in MSI gaming/shooting mode).
        As soon as the mouse is unlocked (cursor visible), returns False so the mouse is free.
        """
        if not self.is_hd_player_foreground():
            return False
        try:
            user32 = ctypes.windll.user32
            # Only locked when cursor is hidden (when cursor is visible, mouse is unlocked/free)
            ci = _CURSORINFO()
            ci.cbSize = ctypes.sizeof(_CURSORINFO)
            if user32.GetCursorInfo(ctypes.byref(ci)):
                return (ci.flags & 1) == 0
        except Exception:
            return False
        return False

    @staticmethod
    def is_in_battle_world(frame: np.ndarray, is_rgb: bool = True) -> bool:
        """
        Verify Free Fire MAX is inside the active Battle World (Training Grounds /
        Clash Squad / Battle Royale) rather than Lobby, Guild menu, Store, or Loading screen.
        Checks minimap, top/right combat HUD, and bottom-center weapon HUD (<0.25ms).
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

    def _refresh_target_window(self, force: bool = False):
        if self.manual_region is not None:
            return
        now = time.time()
        if not force and (now - self._last_window_scan) < 1.0:
            if self._target_hwnd is not None:
                user32 = ctypes.windll.user32
                if user32.IsWindow(self._target_hwnd) and user32.IsWindowVisible(self._target_hwnd) and not user32.IsIconic(self._target_hwnd):
                    rect = _get_client_screen_rect(self._target_hwnd)
                    if rect:
                        self._update_region(rect)
                        return
        self._last_window_scan = now
        hwnd, rect = find_hd_player_window()
        if hwnd and rect:
            if hwnd != self._target_hwnd:
                logger.info(
                    f"Locked onto HD-Player screen: {rect['width']}x{rect['height']} at ({rect['left']}, {rect['top']})"
                )
            self._target_hwnd = hwnd
            self._update_region(rect)
        else:
            self._target_hwnd = None

    def _update_region(self, rect: dict):
        self.capture_region = rect
        ScreenCapture.WINDOW_LEFT = rect["left"]
        ScreenCapture.WINDOW_TOP = rect["top"]
        ScreenCapture.WINDOW_WIDTH = rect["width"]
        ScreenCapture.WINDOW_HEIGHT = rect["height"]
        ScreenCapture.HEAD_ZONE_TOP = int(rect["height"] * 0.15)
        ScreenCapture.HEAD_ZONE_BOTTOM = int(rect["height"] * 0.70)
        ScreenCapture.ROI_LEFT = int(rect["width"] * 0.30)
        ScreenCapture.ROI_RIGHT = int(rect["width"] * 0.70)

    def _grab_hwnd_printwindow(self, hwnd: int, width: int, height: int) -> np.ndarray:
        """Capture only the target window buffer using Win32 PrintWindow (BGR uint8)."""
        try:
            user32 = ctypes.windll.user32
            gdi32 = ctypes.windll.gdi32
            hwnd_dc = user32.GetDC(hwnd)
            if not hwnd_dc:
                return None
            mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
            bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
            old_obj = gdi32.SelectObject(mem_dc, bmp)
            try:
                ok = user32.PrintWindow(hwnd, mem_dc, _PW_RENDERFULLCONTENT)
                if not ok:
                    return None
                bmi = _BITMAPINFO()
                bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                bmi.bmiHeader.biWidth = width
                bmi.bmiHeader.biHeight = -height  # top-down DIB
                bmi.bmiHeader.biPlanes = 1
                bmi.bmiHeader.biBitCount = 32
                bmi.bmiHeader.biCompression = _BI_RGB

                buf = np.empty((height, width, 4), dtype=np.uint8)
                bits = gdi32.GetDIBits(
                    mem_dc, bmp, 0, height, buf.ctypes.data, ctypes.byref(bmi), _DIB_RGB_COLORS
                )
                if bits == 0:
                    return None
                bgr = buf[:, :, :3]
                # Reject blank/black GPU-rendered canvases (e.g. OpenGL/DirectX HD-Player surface)
                ch1, ch2 = height // 6, (5 * height) // 6
                cw1, cw2 = width // 6, (5 * width) // 6
                center = bgr[ch1:ch2, cw1:cw2] if (ch2 > ch1 and cw2 > cw1) else bgr
                if int(center.max()) < 10 or float(np.mean(center == 0)) > 0.97:
                    self._printwindow_broken.add(hwnd)
                    logger.info("PrintWindow returned blank GPU surface for HD-Player; using fast mss viewport capture")
                    return None
                return np.ascontiguousarray(bgr)
            finally:
                gdi32.SelectObject(mem_dc, old_obj)
                gdi32.DeleteObject(bmp)
                gdi32.DeleteDC(mem_dc)
                user32.ReleaseDC(hwnd, hwnd_dc)
        except Exception:
            return None

    def capture_bgr(self) -> np.ndarray:
        """
        Capture a single BGR frame exclusively from the HD-Player viewport.
        Returns None when strict_window=True and HD-Player is not visible/found.
        """
        self._refresh_target_window()

        if self._target_hwnd is None and self.manual_region is None:
            if self.strict_window:
                return None

        bgr = None
        if self._target_hwnd is not None and self._target_hwnd not in self._printwindow_broken:
            w = self.capture_region["width"]
            h = self.capture_region["height"]
            bgr = self._grab_hwnd_printwindow(self._target_hwnd, w, h)

        if bgr is None:
            # Clamp mss capture region to virtual monitor bounds
            monitor = self.sct.monitors[0]
            left = max(monitor["left"], self.capture_region["left"])
            top = max(monitor["top"], self.capture_region["top"])
            right = min(monitor["left"] + monitor["width"], self.capture_region["left"] + self.capture_region["width"])
            bottom = min(monitor["top"] + monitor["height"], self.capture_region["top"] + self.capture_region["height"])
            if right <= left or bottom <= top:
                return None
            screenshot = self.sct.grab({
                "left": left,
                "top": top,
                "width": right - left,
                "height": bottom - top,
            })
            bgr = np.ascontiguousarray(np.array(screenshot)[:, :, :3])

        now = time.perf_counter()
        self._frame_times.append(now)
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 0:
                self.current_fps = (len(self._frame_times) - 1) / span

        return bgr

    def capture_frame(self) -> np.ndarray:
        """Capture a single RGB frame from the HD-Player viewport (or None if waiting)."""
        bgr = self.capture_bgr()
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def make_waiting_frame(self, width: int = 800, height: int = 450, bgr: bool = True) -> np.ndarray:
        """Create a placeholder frame when HD-Player window is not yet open."""
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(
            canvas,
            "Waiting for HD-Player (MSI App Player) screen...",
            (40, height // 2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 255),
            2,
        )
        cv2.putText(
            canvas,
            "Open Free Fire in HD-Player so only the game screen is captured.",
            (40, height // 2 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
        )
        return canvas if bgr else cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    def get_head_detection_zone(self, frame: np.ndarray) -> np.ndarray:
        """Extract the region where enemies' heads typically appear"""
        top = min(frame.shape[0], ScreenCapture.HEAD_ZONE_TOP)
        bottom = min(frame.shape[0], ScreenCapture.HEAD_ZONE_BOTTOM)
        return frame[top:bottom, :]

    def get_roi_center(self, frame: np.ndarray) -> tuple:
        """Get center of region of interest (where crosshair usually is)"""
        h, w = frame.shape[:2]
        return (w // 2, h // 2)

    def get_fps(self) -> float:
        return self.current_fps

    def release(self):
        """Clean up resources"""
        if self._timer_period_set:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
            self._timer_period_set = False
        if self.sct:
            self.sct.close()
        logger.info("Screen capture released")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class FrameBuffer:
    """Stores recent frames for LLM context analysis"""

    def __init__(self, max_frames=5):
        self.buffer = []
        self.max_frames = max_frames

    def add_frame(self, frame: np.ndarray):
        self.buffer.append(frame)
        if len(self.buffer) > self.max_frames:
            self.buffer.pop(0)

    def get_recent_frames(self) -> list:
        return list(self.buffer)

    def get_last_frame(self) -> np.ndarray:
        if self.buffer:
            return self.buffer[-1]
        return None

    def clear(self):
        self.buffer.clear()

    @property
    def size(self):
        return len(self.buffer)
