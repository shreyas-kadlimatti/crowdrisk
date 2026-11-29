# CrowdRisk AI — React + FastAPI Dashboard

High-performance local monitoring dashboard built on **FastAPI + MJPEG + WebSocket** and **React + Vite**, reusing the shared `crowdrisk` inference package (`CSRNet`, Farneback Dense Optical Flow, `StandardScaler`, and `RiskLSTM`).

## Quick Start

```bash
cd /Users/shreyaskadlimatti/Downloads/final-project
./run_dashboard.sh
```

Then open **`http://localhost:5173`** in your browser.

To run with the matched Part B pipeline (`best_csrnet_b_mae.pth` + `scaler_B.pkl` + `best_lstm_model_partB.pth`):
```bash
CROWDRISK_VARIANT=partB ./run_dashboard.sh
```

### Manual Launch (Two Terminals)

Terminal 1 — FastAPI Backend:
```bash
cd /Users/shreyaskadlimatti/Downloads/final-project
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — React + Vite Frontend:
```bash
cd /Users/shreyaskadlimatti/Downloads/final-project/frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

## Architecture Highlights
- **Video Channel (`GET /api/video-stream`)**: Continuous `multipart/x-mixed-replace` binary JPEG stream driven by a condition-variable latest-frame buffer (zero base64 overhead, zero React state per frame, automatic display frame dropping without altering the ML temporal pipeline).
- **Metrics & Charts Channel (`WS /ws/metrics`)**: Decoupled JSON WebSocket pushing scalar metrics at ~8–9 Hz and chart history at ~1 Hz.
- **M2 Optimizations**: Concurrent CSRNet (Apple Silicon MPS) + Farneback/SSIM (CPU), tiny LSTM executed on CPU (`0.20 ms` vs `1.26 ms` on MPS), and direct NumPy StandardScaler math (`0.0016 ms`).
- **Modes**: **Original UMN Pipeline Mode** (CSRNet every frame, step 1, 320px width, window 16, stride 4, threshold 0.50), optional **Fast Demo Mode** (CSRNet interval 2–4), and **Alert Policy** (`Original Raw` vs `Confirmed Alert`).
