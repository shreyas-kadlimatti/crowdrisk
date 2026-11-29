# CrowdRisk AI — Intelligent Crowd Monitoring System

Real-time crowd density estimation, optical-flow motion analysis, and temporal risk classification using **React + Vite** and **FastAPI**, powered by **PyTorch (Apple Silicon MPS / CUDA / CPU)** and **OpenCV**.

For historical dataset audits, offline training experiments, and research limitations, see [PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md) and [project_info.md](project_info.md). For a detailed UI and streaming system breakdown, see [FRONTEND_AUDIT_REPORT.md](FRONTEND_AUDIT_REPORT.md).

---

## Final Architecture

- **Frontend (`frontend/`):** React 18, Vite 6, Recharts, and Lucide Icons. Displays a continuous MJPEG video feed inside an isolated `<img>` element (`GET /api/video-stream`) and receives live metrics (~8–9 Hz) and throttled trend history/alerts (~1 Hz) via WebSocket (`WS /ws/metrics`).
- **Backend (`backend/`):** FastAPI + Uvicorn managing a single thread-safe `InferenceSession` worker outside the `asyncio` event loop.
- **Shared ML & Inference Core (`crowdrisk/`):**
  - **Crowd Density & Counting:** CSRNet (`CSRNetB` architecture; matched `partA` default or `partB` via `CROWDRISK_VARIANT=partB`) on Apple Silicon MPS / CUDA / CPU.
  - **Motion Analysis:** Farneback Dense Optical Flow + SSIM scene change (`crowdrisk/features.py`) executed concurrently with CSRNet.
  - **Normalization & Temporal Classification:** Training-fitted `StandardScaler` + 16-frame rolling buffer (stride 4) + 1-layer `RiskLSTM` on CPU.
  - **Alert Modes:** `Original Raw` (immediate `risk_score >= threshold`) and optional `Confirmed Alert` (`NORMAL` / `MONITORING` / `RISK` temporal confirmation state machine).

---

## Requirements & Installation

### 1. Python Environment (Backend + ML)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements_web.txt
```

### 2. Node.js Dependencies (React Frontend)
Requires Node.js (v18+ / tested on v24.14.0) and npm:
```bash
cd frontend
npm install
cd ..
```

### 3. Required Model Artifacts & Optional Sample Video
- CSRNet Part A checkpoint: `checkpoints/partA/best_csrnet_A_mae.pth` (and/or Part B: `checkpoints/partB/best_csrnet_b_mae.pth`)
- RiskLSTM checkpoint: `outputs/umn_risk/lstm/best_lstm_model.pth` (or Part B matched: `outputs/umn_risk/lstm_partB/best_lstm_model_partB.pth`)
- Fitted StandardScaler: `outputs/umn_risk/normalized/scaler_A.pkl` (or Part B matched: `outputs/umn_risk/normalized/scaler_B.pkl`)
- Optional UMN bundled demo video: `datasets/UMN/Crowd-Activity-All.avi` and `outputs/umn_risk/labels/umn_sequence_info.csv`

---

## Launching the Application

### Combined Launch (Recommended)
```bash
cd /Users/shreyaskadlimatti/Downloads/final-project
./run_dashboard.sh
```
Open **`http://localhost:5173`** in your browser. Press `Ctrl + C` to shut down both servers cleanly.

To run with the matched CSRNet Part B pipeline instead of the default Part A pipeline:
```bash
CROWDRISK_VARIANT=partB ./run_dashboard.sh
```

### Manual Launch (Two Terminals)
1. **FastAPI Backend (`http://127.0.0.1:8000`):**
   ```bash
   .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
2. **React + Vite Frontend (`http://localhost:5173`):**
   ```bash
   cd frontend && npm run dev -- --host 127.0.0.1 --port 5173
   ```

---

## Using the Dashboard

- **Uploaded Video (`Upload`):** Drag-and-drop or upload `.mp4`, `.avi`, or `.mov` files. Frames are decoded and streamed progressively as inference runs. Keep `Auto-detect UMN sequence boundaries` enabled when replaying `Crowd-Activity-All.avi`.
- **Bundled UMN Demo (`UMN`):** Select any sequence (`Seq 01`–`Seq 11`) to replay UMN footage with automatic sequence-boundary resets.
- **Live Webcam (`Webcam`):** Select `Camera Index` (`0` for built-in Mac camera, `1+` for external cameras) and click `Start Inference`. Grant macOS camera permissions if prompted. Click `Stop` or `Reset Session` to release the camera immediately.
- **Apple Silicon MPS:** Automatically enabled for CSRNet when `torch.backends.mps.is_available()` is `True`, while the tiny `RiskLSTM` runs on CPU (`~0.20 ms`) to avoid GPU transfer overhead.

---

## Known Limitations

- **Research Prototype Disclaimer:** Model predictions reflect learned transitions from the UMN Crowd Activity dataset and are **not** calibrated or validated for real-world emergency or stampede prevention.
- **Motion Sensitivity on Close-Range Webcams:** Because UMN features come from distant `320×240` surveillance cameras (`motion_ratio` normal mean `0.0032`), ordinary close-range gestures in front of a webcam can trigger elevated raw risk scores. Using **Confirmed Alert** mode reduces transient false alarms; domain-specific adaptation requires labeled local clips (`scripts/record_custom_clips.py` and `scripts/retrain_custom_lstm.py`).
- **False Positives:** Even on the untouched UMN test split (`Part A`, threshold `0.50`), the model produces `89` false positives (`46.06%` precision, `100.0%` recall, `83.05%` accuracy, `0.9895` ROC-AUC).
