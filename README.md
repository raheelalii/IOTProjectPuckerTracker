# Pool White Ball Tracker (RealSense + GPU)

## Setup
1. Install Intel RealSense SDK (Windows) and plug D435i.
2. Python 3.10+ recommended.
3. Create venv and install deps:
```
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```
Note: OpenCV CUDA is optional. Pip wheels usually lack CUDA. If you have a CUDA build of OpenCV, GPU path will be used; otherwise CPU fallback is automatic.

## Run
```
python -m src.main
```
Keys: [c] calibrate (click TL, TR, BR, BL), [s] save, [l] load, [q] quit

## What it does
- Captures RealSense color stream
- Calibrates table via homography to meters
- Detects white ball (HSV low S, high V) with GPU-accelerated preprocessing if available
- Estimates velocity (m/s) via 2D constant-velocity Kalman filter
- Predicts first cushion impact point and overlays it
