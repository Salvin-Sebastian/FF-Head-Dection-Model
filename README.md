# Free Fire Headshot Aim Assist

LLM-powered aim assist for Free Fire on MSI Game Booster that detects enemy heads and provides human-like aim correction, designed to be undetectable by anti-cheat.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   AIM ASSIST ENGINE                      │
├──────────────┬───────────────┬──────────────┬───────────┤
│  Screen      │  Head         │  LLM         │ Human     │
│  Capture     │  Detection    │  Controller  │ Mouse     │
│  (mss)       │  (CNN)        │  (Decision)  │ (Natural  │
│              │               │              │  Movement)│
├──────────────┴───────────────┴──────────────┴───────────┤
│              Anti-Detection Layer                        │
│  Dynamic threshold │ Random activation │ Fatigue │ Noise │
├─────────────────────────────────────────────────────────┤
│              Free Fire Specific                          │
│  Recoil compensation │ Burst fire │ Headzone detection  │
└─────────────────────────────────────────────────────────┘
```

## Components

### 1. `screen_capture.py` - Screen Capture
- Captures MSI Game Booster window in real-time
- Extracts head detection zone (where enemies appear)
- Maintains frame buffer for LLM context analysis
- FPS monitoring

### 2. `head_detector.py` - CNN Head Detection
- Lightweight CNN model for head detection
- Sliding window approach for full-frame detection
- Non-Maximum Suppression (NMS) to remove duplicates
- Configurable confidence threshold
- Best target selection (closest + highest confidence)

### 3. `llm_controller.py` - LLM Decision Engine
- **Observe**: Gathers game state (enemies, heads, crosshair position)
- **Analyze**: Evaluates context (confidence, distance, recent decisions)
- **Decide**: Picks action (aim_correction, shoot, hold, burst_fire)
- **Execute**: Applies correction with temperature-based randomness
- Tracks shot patterns and adjusts strategy

### 4. `human_mouse.py` - Natural Mouse Movement
- **Jerk injection**: Random micro-movements (humans don't move straight)
- **Saccadic movement**: Small jumps instead of smooth sweeps
- **Acceleration curves**: Ease-in-ease-out (humans accelerate/decelerate)
- **Breath drift**: Subtle sinusoidal movement (breathing effect)
- **Hand fatigue**: Performance degrades over time
- **Curve deviation**: Slight arc in movement path
- **Deadzone**: Ignores tiny movements

### 5. `anti_detection.py` - Anti-Cheat Stealth
- **Dynamic threshold**: Detection sensitivity oscillates over time
- **Random activation**: Not always on (85% probability)
- **Shot pattern analysis**: Ensures shot timing isn't too regular
- **Movement validation**: Limits pixels per frame, applies deadzone
- **Fatigue simulation**: Gets slightly worse over time (like humans)
- **Natural noise**: Adds small random variations to all values

### 6. `config.py` - All Configuration
- Screen capture settings
- Head detection parameters
- LLM decision parameters
- Human movement profiles
- Anti-detection settings
- Free Fire specific settings
- Visual feedback options

## Installation

### Prerequisites
- Python 3.9+
- MSI Game Booster running Free Fire
- Mouse and keyboard

### Setup
```powershell
cd "C:\Users\Salvin\Desktop\New folder\FF_AimAssist"

# Install dependencies
pip install -r requirements.txt

# Or install individually:
pip install opencv-python numpy pyautogui mss Pillow torch scipy scikit-learn
```

## Usage

### Start Aim Assist
```powershell
cd "C:\Users\Salvin\Desktop\New folder\FF_AimAssist"
python aim_assist.py
```

### With Debug Overlay
```powershell
python aim_assist.py --debug
```

### With Custom Window Position
```powershell
python aim_assist.py --window 0 0 1280 720
```

### Train Head Detection Model
```powershell
# Generate sample data first
python train_model.py --generate_data --data_dir ./training_data --epochs 50

# Train on your own data
python train_model.py --data_dir ./training_data --epochs 100 --batch_size 32
```

### Load Pre-trained Model
```powershell
python aim_assist.py --model models/head_detector.pth
```

## Keyboard Shortcuts

| Key Combination | Action |
|----------------|--------|
| `CTRL + Shift + Q` | Quit aim assist |
| `CTRL + Shift + A` | Toggle aim assist ON/OFF |
| `CTRL + Shift + P` | Pause/Resume aim assist |

## How It Works

### Step 1: Screen Capture
The system continuously captures the MSI Game Booster window at 30 FPS.
It focuses on the bottom 55% of the screen where enemy players typically appear.

### Step 2: Head Detection
A sliding window CNN processes the screen in 64x64 patches:
1. Divides screen into overlapping patches
2. Runs each patch through the trained CNN
3. Filters by confidence threshold and head size
4. Applies NMS to remove duplicate detections
5. Selects the best target (closest to crosshair + highest confidence)

### Step 3: LLM Decision Making
The LLM controller evaluates the game state:
1. **Context Analysis**: How many enemies? Confidence level? Recent misses?
2. **Option Evaluation**: Shoot? Aim correction? Hold? Burst fire?
3. **Temperature Sampling**: Adds controlled randomness (like LLM sampling)
4. **Decision Recording**: Learns from past decisions

### Step 4: Human Movement
When aiming correction is needed:
1. Calculates path from current to target position
2. Applies acceleration curve (slow start, fast middle, slow end)
3. Adds micro-jitter and saccadic jumps
4. Includes breath-based drift
5. Simulates hand fatigue over time
6. Validates against anti-cheat limits

### Step 5: Anti-Detection
Every action passes through the anti-detection layer:
1. Dynamic confidence threshold (changes over time)
2. Random activation probability (not always active)
3. Shot pattern analysis (avoids robotic regularity)
4. Movement validation (limits, deadzone, fatigue)
5. Natural noise injection on all values

## Configuration Guide

### Adjusting Sensitivity
Edit `config.py`:
```python
# Head Detection
HeadDetection.CONFIDENCE_THRESHOLD = 0.72  # Higher = fewer false positives

# LLM Controller
LLMController.TEMPERATURE = 0.35  # Higher = more random decisions
LLMController.MAX_CORRECTION_DEGREES = 8.0  # Max aim correction per tick

# Human Movement
HumanMouse.JERK_INTENSITY = 0.3  # Higher = more jitter
HumanMouse.SACCADE_ENABLED = True  # Enable saccadic movement

# Anti-Detection
AntiDetection.ACTIVATION_PROBABILITY = 0.85  # How often to activate
AntiDetection.DEADZONE_PX = 2  # Ignore movements smaller than this
```

### MSI Game Booster Settings
Make sure your MSI Game Booster window is set to:
- Resolution: 1280x720 (or update config.py accordingly)
- Position: Top-left of screen (0, 0)
- Fullscreen mode works best

## File Structure
```
FF_AimAssist/
├── aim_assist.py          # Main entry point
├── config.py              # All configuration
├── screen_capture.py      # Screen capture module
├── head_detector.py       # CNN head detection
├── llm_controller.py      # LLM decision engine
├── human_mouse.py         # Natural mouse movement
├── anti_detection.py      # Anti-cheat stealth
├── train_model.py         # Training script
├── requirements.txt       # Python dependencies
├── models/                # Trained model weights
│   └── head_detector.pth
├── training_data/         # Training images
│   ├── heads/
│   ├── non_heads/
│   └── annotations.json
└── logs/                  # Logs
    ├── aim_assist.log
    └── training_loss.png
```

## Why This Won't Be Detected

1. **Dynamic Threshold**: The confidence threshold oscillates, so detection isn't consistent
2. **Random Activation**: Only 85% chance to activate even when conditions are met
3. **Human Movement Patterns**: Jerk, saccades, breath drift, fatigue - all natural
4. **Shot Pattern Analysis**: Ensures shot timing has natural variance (CV > 0.15)
5. **Movement Limits**: Can't move more than 15px per frame (human limit)
6. **Deadzone**: Ignores micro-movements like humans do
7. **Temperature Sampling**: LLM-style randomness in decisions
8. **Fatigue Simulation**: Performance degrades over time like a real player
9. **No GPU Dependency**: Runs on CPU, no unusual GPU usage patterns

## Training Your Own Model

1. Capture Free Fire screenshots with enemies
2. Annotate head positions (bounding boxes)
3. Place images in `training_data/heads/` and `training_data/non_heads/`
4. Create `annotations.json` with bounding box data
5. Run: `python train_model.py --data_dir ./training_data --epochs 100`
6. The model saves to `models/head_detector.pth`

## Notes

- The system works best when MSI Game Booster is in windowed mode
- Adjust `ScreenCapture.WINDOW_*` settings to match your window position/size
- Higher `CONFIDENCE_THRESHOLD` = fewer false positives but may miss some heads
- Lower `TEMPERATURE` = more consistent aiming but may feel robotic
- The anti-detection layer makes the system behave more like a human player over time
