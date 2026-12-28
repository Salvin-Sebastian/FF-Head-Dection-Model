# Free Fire Head Detection & Aim Assist Model

Created by **Salvin Sebastian** ([@Salvin-Sebastian](https://github.com/Salvin-Sebastian))

Pre-trained hybrid head detection model (**YOLOv8n ONNX + `HeadDetectorCNN`**) and live aim-assist / self-training pipeline for Free Fire / Free Fire MAX PC emulators (MSI App Player / BlueStacks).

The repository includes ready-to-use pre-trained weights (`models/head_detector.pth` and `models/yolov8n_320.onnx`) so anyone can run inference, use the detector in custom Python scripts, or continue training immediately after cloning.

---

## Live Cloud Training Monitor (Phone & Desktop)
- **Mobile Live Web Dashboard:** [Open Live Monitor](https://salvin-sebastian.github.io/FF-Head-Dection-Model/) *(enable once in GitHub **Settings -> Pages -> Deploy from `main` / `/docs`**)* — auto-refreshes every 30s with live GitHub Actions status, epoch loss, and accuracy history.
- **GitHub Actions Runs:** [View Cloud Runs](https://github.com/Salvin-Sebastian/FF-Head-Dection-Model/actions)

![Live Training Dashboard](logs/training_dashboard.png)

---

## Quick Start (Use the Pre-Trained Model)

### 1. Clone & Install
```powershell
git clone https://github.com/Salvin-Sebastian/FF-Head-Dection-Model.git
cd FF-Head-Dection-Model

# Runtime + live gameplay dependencies
pip install -r requirements.txt

# Optional: required for hybrid YOLOv8 + CNN detection & YouTube/live training
pip install -r requirements-train.txt
```

### 2. Run Live Aim Assist (Windows + MSI App Player / Emulator)
Open Free Fire in MSI App Player / BlueStacks (`HD-Player`), then run:

```powershell
# Double-click Start_AimAssist.bat OR launch from terminal:
python aim_assist.py
```

Common launch options:
```powershell
# Show live detection + Battle-World debug overlay
python aim_assist.py --debug

# Disable background live retraining (inference only)
python aim_assist.py --no-auto-train

# Specify a custom model checkpoint
python aim_assist.py --model models/head_detector.pth

# Allow assist even when emulator mouse cursor is unlocked
python aim_assist.py --allow-unlocked

# Enable automatic left-click fire when locked onto head
python aim_assist.py --auto-fire

# Match a custom capture FPS or emulator window (left top width height)
python aim_assist.py --fps 144 --window 0 0 1280 720
```

### Keyboard Shortcuts
| Shortcut | Action |
| --- | --- |
| `CTRL + Shift + A` | Toggle aim assist ON / OFF |
| `CTRL + Shift + P` | Pause / Resume |
| `CTRL + Shift + Q` | Quit |

---

## Use the Head Detection Model in Your Own Python Code

Anyone can import `HeadDetectionEngine` directly on any **RGB** game frame (`numpy.ndarray`, shape `H x W x 3`):

```python
import cv2
from head_detector import HeadDetectionEngine, is_in_battle_world

engine = HeadDetectionEngine(model_path="models/head_detector.pth", use_hybrid=True)

bgr = cv2.imread("gameplay_frame.png")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
h, w = rgb.shape[:2]

if is_in_battle_world(rgb, is_rgb=True):
    heads = engine.detect_heads(rgb, w, h, crosshair_pos=(w / 2, h / 2))
    for det in heads:
        print(
            f"head=({det['x']:.1f}, {det['y']:.1f}, {det['w']:.1f}x{det['h']:.1f}) "
            f"conf={det['confidence']:.2f}"
        )
```

- Set `use_hybrid=False` if you only want to run the lightweight pure-PyTorch `HeadDetectorCNN` without `ultralytics`.
- `is_in_battle_world(...)` filters out lobbies, menus, and loading screens so detection only runs during active combat.

---

## Included Models & Pipeline

| Component | File | Purpose |
| --- | --- | --- |
| Pre-trained Head CNN | `models/head_detector.pth` | Classifies & refines enemy head bounding boxes (`64x64` grayscale patches) |
| Fast Person Proposer | `models/yolov8n_320.onnx` / `yolov8n.pt` | Fast candidate detection (`~320px`) paired with `HeadDetectorCNN` |
| Live Engine | `aim_assist.py` | Orchestrates capture, Battle-World gate, head tracking, velocity prediction, and mouse movement |
| Screen Capture | `screen_capture.py` | Finds `HD-Player` window and captures matching emulator / display FPS |
| Head Detector | `head_detector.py` | Hybrid ONNX + CNN detector, self-character exclusion, anatomical upper-head clamping, and NMS |
| Decision Controller | `llm_controller.py` | Target selection and adaptive aiming strategy (`models/llm_strategy.json`) |
| Natural Mouse & Stealth | `human_mouse.py`, `anti_detection.py` | Ease curves, deadzone, micro-jitter, and movement limits |
| Config | `config.py` | Thresholds, head-zone ratios, sensitivity, and tracking parameters |

---

## Training & Updating the Model

### Option A: Automatic Background Training While You Play
Enabled by default when launching `python aim_assist.py`, or run standalone:
```powershell
python auto_live_train.py --interval 120 --epochs 10 --save_path models/head_detector.pth
```

### Option B: Train From YouTube Gameplay (Local PC)
Requires `ffmpeg` and `requirements-train.txt`. Searches for 16:9 Free Fire MAX PC/emulator BR & CS Ranked matches, extracts combat segments, auto-labels heads + hard negatives, and updates `models/head_detector.pth` only if validation accuracy clears the gate:
```powershell
# Single harvest + training cycle (default: 5 videos, 45s x 3 segments, 18 epochs)
python youtube_train.py

# Continuous loop while your PC is turned on
python youtube_train.py --loop --interval-min 60

# Pass Netscape YouTube cookies if your IP prompts for sign-in
python youtube_train.py --cookies cookies.txt
```

### Option C: Train From Custom Annotated Dataset
```powershell
python train_model.py --data_dir ./training_data --epochs 100 --batch_size 32 --save_path models/head_detector.pth
```

### Option D: Full Automated & Offline Training (While Your Laptop Is OFF)
- **Windows Zero-Touch Automation (`Install_Auto_Trainer.bat` + `Auto_Harvest_And_Sync.bat`):** Registers a hidden background task that silently harvests clips on your home IP (`--harvest-only`) and pushes `training_data/` to GitHub — GitHub Actions then automatically runs full `HeadDetectorCNN` training (`on: push: paths: training_data/**`) even if you turn off your laptop right away. `Start_AimAssist.bat` automatically runs `git pull --rebase` on launch to fetch the newest weights.
- **True 24/7 With Laptop OFF (Spare Android Phone via `cloud/setup_termux_24x7.sh`):** Runs on your home/mobile IP in Termux every 2 hours (`--harvest-only`) and pushes `training_data/youtube/` to trigger GitHub Actions cloud training automatically.
- **GitHub Actions Manual & Proxy Modes (`.github/workflows/train_24x7.yml`):** Supports `harvest_or_fallback`, `train_existing_only`, and `harvest_and_train`, plus optional `YT_COOKIES` and `YT_PROXY` repository secrets (`--proxy`) if you have a clean home proxy.
- **Free Cloud GPU Notebook (`cloud/colab_train_gpu.ipynb`):** Open in Google Colab / Kaggle with a T4 GPU to train deeper epochs (`--skip-download --device auto`) on all committed `training_data/`.
- **Linux Cloud VM / VPS (`cloud/setup_cloud_vm_24x7.sh`):** Sets up a `systemd` service (`ff-youtube-trainer.service`) to run `youtube_train.py --loop` continuously.
- **Sync Latest Cloud Weights Locally:** Run `Sync_Cloud_Model.bat` or `git pull --rebase`.

---

## Project Structure
```
FF-Head-Dection-Model/
├── .github/workflows/
│   └── train_24x7.yml          # Scheduled GitHub Actions YouTube trainer
├── cloud/
│   ├── colab_train_gpu.ipynb   # Google Colab / Kaggle free GPU training notebook
│   ├── setup_cloud_vm_24x7.sh  # Ubuntu/Debian 24/7 systemd trainer installer
│   └── setup_termux_24x7.sh    # Android Termux 24/7 Wi-Fi harvester loop
├── Auto_Harvest_And_Sync.bat   # Harvests YouTube frames & pushes for cloud training
├── Install_Auto_Trainer.bat    # Registers hidden Windows background auto-harvest task
├── models/
│   ├── head_detector.pth       # Pre-trained CNN head detector weights
│   ├── llm_strategy.json       # Controller strategy state
│   └── yolov8n_320.onnx        # Fast ONNX person proposer
├── aim_assist.py               # Main live aim assist runner
├── auto_live_train.py          # Live gameplay background trainer
├── config.py                   # Tunable parameters
├── head_detector.py            # Hybrid YOLOv8n + CNN head detector
├── human_mouse.py              # Smooth human-like cursor motion
├── llm_controller.py           # Target & aiming decision engine
├── screen_capture.py           # HD-Player window capture
├── train_model.py              # Supervised CNN training script
├── youtube_train.py            # YouTube gameplay harvester & trainer
├── requirements.txt            # Core runtime dependencies
├── requirements-train.txt      # Headless training & YouTube harvesting deps
├── Start_AimAssist.bat         # Windows one-click launcher
├── Sync_Cloud_Model.bat        # Pulls latest cloud-trained model weights
└── LICENSE                     # MIT License (Copyright Salvin Sebastian)
```

---

## Configuration Tips (`config.py`)
- `HeadDetection.CONFIDENCE_THRESHOLD`: Increase to reduce false positives; decrease if distant heads are missed.
- `LLMController.MAX_CORRECTION_DEGREES` & `AntiDetection.DEADZONE_PX`: Tune smoothness vs snap speed.
- `FreeFireSpecific.HEADZONE_HEIGHT_RATIO`: Controls upper-head bounding box anchor proportion.

## Author & Credits
- **Author & Maintainer:** Salvin Sebastian ([@Salvin-Sebastian](https://github.com/Salvin-Sebastian))
- **Repository:** [FF-Head-Dection-Model](https://github.com/Salvin-Sebastian/FF-Head-Dection-Model)
- **License:** [MIT License](LICENSE) — Please keep attribution when using, modifying, or redistributing this model or code.

## Disclaimer
This project is provided for computer-vision research, personal training, and offline/custom-room experimentation. Do not use automation tools in violation of any game's Terms of Service.
