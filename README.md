# SmartFlow: AI Traffic Brain (v1)

AI-based adaptive traffic signal prototype for a single intersection approach. It detects and tracks vehicles queued near a stop line using YOLOv8 + ByteTrack + OpenCV, classifies queue density (`LOW` / `MEDIUM` / `HIGH`), and recommends an adaptive green-signal duration compared against a fixed 30s baseline.

## Features (v1)
- **Vehicle Detection & Tracking**: YOLOv8n (`yolov8n.pt`) filtered to `car`, `motorcycle`, `bus`, and `truck` with ByteTrack (`bytetrack.yaml`) persistent IDs.
- **Stop-Line Queue Zone (ROI)**: Normalized polygon zone with interactive first-frame placement preview in the UI.
- **Stationary vs. Moving Separation**: 1-second centroid displacement check (`still_ratio`) to isolate waiting vehicles from moving traffic.
- **Anti-Flicker Smoothing**: Rolling-window average (`window_s`) before mapping density to green times (`20s` / `40s` / `60s` by default).
- **Dual Execution Modes**: Headless CLI batch runner (`smartflow_core.py`) and interactive Streamlit dashboard (`app.py`).
- **Analytics & Exports**: Per-second CSV logs, summary statistics, Matplotlib dual-axis charts, and annotated MP4 video output.

## Tech Stack
- Python 3
- `ultralytics` (YOLOv8 + ByteTrack)
- `opencv-python`
- `streamlit`
- `numpy`, `pandas`, `matplotlib`

## Setup
```bash
pip install -r requirements.txt
```

## Usage

### Streamlit Web UI
```bash
streamlit run app.py
```

### CLI Mode
```bash
python smartflow_core.py path/to/video.mp4 --out smartflow_output.mp4 --csv smartflow_log.csv
```

Optional CLI flags:
- `--roi X1 Y1 X2 Y2` (default: `0.0 0.45 1.0 0.95`)
- `--conf` (default: `0.35`)
- `--show` (display live OpenCV preview window)

## Documentation
See [`SmartFlow_Project_Report.pdf`](SmartFlow_Project_Report.pdf) for the full v1 architecture, algorithms, parameterization matrix, and feature breakdown.
