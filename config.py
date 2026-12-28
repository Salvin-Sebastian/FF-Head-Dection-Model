"""
Configuration for Free Fire Headshot Aim Assist
All settings tuned for MSI Game Booster emulator + Free Fire
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)
"""

# ==================== SCREEN CAPTURE ====================
class ScreenCapture:
    # MSI Game Booster default window resolution
    WINDOW_LEFT = 0
    WINDOW_TOP = 0
    WINDOW_WIDTH = 1280
    WINDOW_HEIGHT = 720
    
    # Head detection zone (bottom portion of screen where enemies appear)
    HEAD_ZONE_TOP = int(WINDOW_HEIGHT * 0.15)
    HEAD_ZONE_BOTTOM = int(WINDOW_HEIGHT * 0.70)
    
    # Capture FPS (auto-matched to MSI App Player / display refresh rate when AUTO_MATCH_MSI_FPS is True)
    CAPTURE_FPS = 60
    AUTO_MATCH_MSI_FPS = True
    
    # Region of interest - center focus area
    ROI_LEFT = int(WINDOW_WIDTH * 0.3)
    ROI_RIGHT = int(WINDOW_WIDTH * 0.7)


# ==================== HEAD DETECTION MODEL ====================
class HeadDetection:
    # Model confidence threshold (rejects background props so mouse isn't dragged away)
    CONFIDENCE_THRESHOLD = 0.36
    
    # Minimum head size in pixels (5px supports long-distance enemies)
    MIN_HEAD_WIDTH = 5
    MIN_HEAD_HEIGHT = 5
    
    # Maximum head size (220px supports very close enemies)
    MAX_HEAD_WIDTH = 220
    MAX_HEAD_HEIGHT = 220
    
    # NMS (Non-Maximum Suppression) IoU threshold
    NMS_IOU = 0.4
    
    # How many consecutive frames an enemy must be visible before triggering aim assist
    CONSECUTIVE_FRAMES_REQUIRED = 3


# ==================== LLM AIM CONTROLLER ====================
class LLMController:
    # Decision tick interval in ms (LLM evaluates every N ms)
    DECISION_INTERVAL_MS = 50
    
    # How many recent frames to feed to the LLM for context
    CONTEXT_FRAMES = 5
    
    # LLM "temperature" - randomness in decision making (0.0 = deterministic, 1.0 = random)
    TEMPERATURE = 0.35
    
    # Maximum aim correction per tick (degrees)
    MAX_CORRECTION_DEGREES = 8.0
    
    # Minimum time between shots (ms) - mimics human reaction
    MIN_SHOT_INTERVAL_MS = 180
    MAX_SHOT_INTERVAL_MS = 350
    
    # When to activate aim assist (game state)
    ACTIVATION_MODE = "always"  # "always", "only_when_aiming_down", "only_when_enemy_visible"


# ==================== HUMAN-LIKE MOUSE MOVEMENT ====================
class HumanMouse:
    # Movement profile - mimics human hand
    MOVEMENT_SPEED_BASE = 40      # pixels per second (base)
    MOVEMENT_SPEED_VARIANCE = 15  # random variance
    
    # Jerk / micro-movements (humans don't move in straight lines)
    JERK_INTENSITY = 0.3          # 0 = perfect straight, 1 = very shaky
    JERK_FREQUENCY = 8            # Hz of micro-jitters
    
    # Acceleration curve (humans accelerate and decelerate)
    ACCELERATION_PHASE = 0.25     # 25% of movement is acceleration
    DECELERATION_PHASE = 0.25     # 25% of movement is deceleration
    
    # Reaction time (ms) - how fast the mouse responds after detection
    REACTION_TIME_BASE = 150
    REACTION_TIME_VARIANCE = 80
    
    # Saccade-like movements (humans make small jumps, not smooth sweeps)
    SACCADE_ENABLED = True
    SACCADE_MIN_INTERVAL_MS = 40
    SACCADE_MAX_INTERVAL_MS = 120
    SACCADE_SIZE_RANGE = (1, 4)   # pixels per saccade
    
    # Breath-like micro-movement (humans breathe while playing)
    BREATH_ENABLED = True
    BREATH_CYCLE_MS = 4000        # ~15 breaths per minute
    BREATH_INTENSITY = 0.5        # pixels of drift
    
    # Human-like mouse trail (curved, not straight)
    CURVE_ENABLED = True
    CURVE_MAX_DEVIATION = 3       # max pixels of curve deviation


# ==================== ANTI-DETECTION ====================
class AntiDetection:
    # Randomize aim assist activation (False = consistent head tracking when active)
    RANDOMIZE_ACTIVATION = False
    ACTIVATION_PROBABILITY = 1.0
    
    # Vary the detection confidence threshold dynamically
    DYNAMIC_THRESHOLD = True
    THRESHOLD_VARIANCE = 0.05
    
    # Add random pause between aim corrections (human doesn't correct every frame)
    RANDOM_PAUSE_ENABLED = True
    PAUSE_MIN_MS = 20
    PAUSE_MAX_MS = 150
    
    # Mimic human mouse acceleration curve (matches MouseAcceleration=False in Free Fire cfg)
    WINDOWS_MOUSE_ACCELERATION = False
    
    # Vary sensitivity based on distance to target
    DISTANCE_SENSITIVITY = True
    
    # Deadzone (small movements ignored, like human hand)
    DEADZONE_PX = 2
    
    # Max mouse counts per frame (prevents overshoot / jumping past target in MSI)
    MAX_PX_PER_FRAME = 18
    
    # Simulate natural hand fatigue over time (False = consistent pinpoint accuracy)
    FATIGUE_ENABLED = False
    FATIGUE_START_MS = 300000       # Start showing fatigue after 5 minutes
    FATIGUE_MAX_INTENSITY = 0.4     # Max additional jitter from fatigue


# ==================== FREE FIRE SPECIFIC ====================
class FreeFireSpecific:
    # Headshot-only zone on enemy model (top 15% keeps shots strictly on head above chest magnetism)
    HEADZONE_HEIGHT_RATIO = 0.15    # Top 15% of detected body is "head"
    
    # Crosshair color detection (optional - detect if crosshair is on target)
    CROSSHAIR_COLOR = [255, 255, 255]  # White crosshair RGB
    CROSSHAIR_TOLERANCE = 30
    
    # Recoil pattern (Free Fire specific - vertical then slight horizontal)
    RECOIL_PATTERN_ENABLED = True
    RECOIL_VERTICAL_DRAG = 0.6        # pixels per shot (downward)
    RECOIL_HORIZONTAL_DRIFT = 0.15    # pixels per shot (side-to-side)
    RECOIL_RESET_DELAY_MS = 500       # time before recoil reset
    
    # Burst fire detection (Free Fire players often burst)
    BURST_FIRE_ENABLED = True
    BURST_SHOT_COUNT = 3
    BURST_INTERVAL_MS = 80

    # Damage popup color semantics in Free Fire:
    # Red damage numbers = head hit; White damage numbers = body hit
    RED_DAMAGE_IS_HEAD = True
    WHITE_DAMAGE_IS_BODY = True
    DAMAGE_ROI_RADIUS_PX = 110
    BODY_SHOT_HEAD_LIFT_PX = 5.0
    SCOPE_DAMPING_FACTOR = 0.65

    # Self-character exclusion & crosshair-only magnified view
    SELF_FILTER_ENABLED = True
    LONG_DISTANCE_ZOOM_ENABLED = True
    CROSSHAIR_ONLY_VIEW = True
    CROSSHAIR_MAGNIFY_SCALE = 2.0

    # Focused crosshair FOV cone (split-second pre-fire snap onto head dot)
    AIM_FOV_RADIUS_PX = 80
    AIM_SOFT_ASSIST_GAIN = 0.72
    AIM_LOCK_STRENGTH = 0.78
    AIM_SETTLE_GAIN = 0.68


# ==================== UI / VISUAL ====================
class VisualFeedback:
    # Show detection overlay on screen
    SHOW_OVERLAY = True
    
    # Overlay colors
    HEAD_BOX_COLOR = (0, 255, 0)      # Green for detected head
    BODY_BOX_COLOR = (0, 150, 255)    # Orange for body
    AIM_LINE_COLOR = (255, 0, 0)      # Red for aim line
    CROSSHAIR_COLOR = (255, 255, 255) # White
    
    # Font size for overlay text
    FONT_SIZE = 14
    
    # Show FPS counter
    SHOW_FPS = True


# ==================== LOGGING ====================
class Logging:
    ENABLED = True
    LOG_FILE = "logs/aim_assist.log"
    LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
