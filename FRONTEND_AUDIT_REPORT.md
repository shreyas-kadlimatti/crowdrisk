# CrowdRisk AI — Complete Frontend, Backend & Inference Audit Report

**Application Title:** CrowdRisk AI — Intelligent Crowd Monitoring System  
**Frontend Stack:** React 18 + Vite 6 + Recharts + Lucide Icons (`frontend/`)  
**Backend Stack:** FastAPI + Uvicorn + OpenCV + PyTorch (`backend/`)  
**Shared Inference Core:** `crowdrisk/` (`CSRNet Part A/B` matched pipelines + `Farneback Optical Flow` + `StandardScaler` + `RiskLSTM` + optional `AlertConfirmationPolicy`)  
**One-Command Launcher:** `./run_dashboard.sh` (`http://localhost:5173`)

---

## 1. Executive Summary & Why This Architecture Exists

CrowdRisk AI is a local real-time crowd activity monitoring system built on top of the project's pre-trained deep learning and computer-vision models using a **decoupled React + FastAPI architecture** optimized for smooth playback on **Apple Silicon (Mac M2)**:

- **Why FastAPI + Uvicorn (Backend):** Keeps the PyTorch models (`CSRNetB` and `RiskLSTM`) loaded once in memory, runs video decoding and ML inference in a dedicated background thread (`InferenceSession`) outside the `asyncio` event loop, exposes clean REST controls, and serves video + telemetry over two separate non-blocking channels.
- **Why MJPEG over HTTP `<img>` (`GET /api/video-stream`):** Browser-native `multipart/x-mixed-replace` JPEG streaming displays frames directly inside a single persistent `<img>` element without React state updates, base64 encoding overhead, or DOM recreation per frame.
- **Why a Separate WebSocket (`WS /ws/metrics`):** Lightweight JSON telemetry (~8.6 Hz for metric cards, ~1 Hz for chart history and alerts) travels independently of binary video frames so heavy chart re-renders never stall video playback.
- **Why React + Vite + Recharts (`frontend/`):** Isolates `<MjpegStreamImage />` via `React.memo` so updating numbers and charts never touches the live video stream, while providing a responsive dark-themed surveillance UI.

---

## 2. Complete Walkthrough of Every Element Visible on the Dashboard

This section documents **every visible header element, sidebar control, video overlay, metric card, chart, alert table, and footer note** in the React dashboard (`http://127.0.0.1:5173`), explaining what it displays, how it works, and why it is used.

### 2.1 Top Header Bar
Located across the top of the interface (`frontend/src/App.jsx`):

1. **Brand Title & Subtitle:**
   - **Title:** `CrowdRisk AI — Intelligent Crowd Monitoring System`
   - **Subtitle:** `CSRNet (partB) + Farneback Optical Flow + RiskLSTM` (dynamically reflects the active CSRNet variant loaded by `/api/health`).
2. **System Status Pills (Right Side):**
   - **`Device: Apple Silicon MPS`** (or `CUDA (...)` / `CPU`): Reports the active PyTorch compute device selected at backend startup for CSRNet inference.
   - **`Models: partB + LSTM Ready`**: Confirms both neural networks (`best_csrnet_b_mae.pth` and `best_lstm_model.pth`) and `scaler_A.pkl` loaded cleanly into memory.
   - **Connection & Worker State Pill (`IDLE` / `RUNNING` / `STOPPED` / `COMPLETED` / `ERROR`):** Shows live WebSocket connectivity (green Wi-Fi icon when connected, red Wi-Fi-off icon if disconnected) alongside the current backend worker state.
   - **Global Classification Badge (`STANDBY` / `INITIALIZING (k/16)` / `NORMAL` / `RISK`):**
     - `STANDBY` (gray): No active frame classification yet.
     - `INITIALIZING (k/16)` (amber): Collecting the first 16 frames of a stream or UMN sequence (`1/16` to `15/16`). No fake prediction is shown during initialization.
     - `NORMAL` (green): Latest 16-frame window scored below the active threshold.
     - `RISK` (red): Latest 16-frame window scored at or above the active threshold.

---

### 2.2 Left Sidebar — Input Source, Actions, Operating Modes & Advanced Settings
Implemented in `frontend/src/components/SidebarControls.jsx`:

#### A. `INPUT SOURCE` (3 Modes)
1. **`Upload`** (Prerecorded Video Upload):
   - Drag-and-drop or file-picker dropzone accepting **`.mp4`**, **`.avi`**, and **`.mov`** files.
   - Uploading calls `POST /api/upload`, which saves a temporary copy, verifies it is non-empty, probes resolution/FPS/frame count with OpenCV (`cv2.VideoCapture`), and displays metadata (e.g., `320×240 • 60 frames`) before you click Start. Invalid or corrupted files are rejected immediately with `HTTP 400`.
   - **`Auto-detect UMN sequence boundaries`** checkbox (checked by default): If the uploaded file matches `Crowd-Activity-All.avi` (`7739` frames at `320×240` or matching filename), the engine automatically resets optical flow and the 16-frame buffer at scene transitions so temporal windows never cross unrelated UMN clips. Unrelated videos do not trigger UMN boundary resets.
2. **`UMN`** (Bundled Dataset Quick Demo):
   - Enabled automatically when `datasets/UMN/Crowd-Activity-All.avi` exists locally.
   - **`UMN SEQUENCE`** dropdown lets you start directly at any of the **11 UMN sequences** (`Seq 01`–`Seq 11`, showing scene type `Lawn` / `Indoor` / `Plaza` and global frame range, e.g., `Seq 09 — Plaza (frames 5597–6254)`). UMN boundary protection is enforced automatically.
3. **`Webcam`** (Live Laptop Camera):
   - **`CAMERA INDEX`** numeric input (default `0`; validated range `0–10` in both the UI input and FastAPI's `StartRequest` schema):
     - **What it is:** The zero-based OS device index passed directly to OpenCV `cv2.VideoCapture(camera_index)`.
     - **Typical mapping on macOS:** Index `0` is the built-in laptop FaceTime HD camera; `1`, `2`, etc. select secondary devices if attached (external USB webcams, iPhone Continuity Camera, or virtual camera devices).
     - **Why it is included:** Allows switching between built-in and external cameras without editing code or restarting the server.
     - **Runtime behavior & safety:** Opens the camera with `CAP_PROP_BUFFERSIZE = 1` to minimize capture lag, streams frames through the exact same inference engine, and immediately calls `cap.release()` when `Stop` or `Reset Session` is clicked or when switching to `Upload` / `UMN`.
     - **Error handling:** If a chosen index has no connected camera, lacks macOS camera permission, or stops returning frames for 25 consecutive reads (e.g., USB webcam unplugged mid-stream), `InferenceSession` cleanly transitions to `ERROR` and displays an actionable message in the dashboard instead of crashing.

#### B. Session Action Buttons
- **`Start Inference`** *(green primary button; changes to **`Restart`** while running)*: Calls `POST /api/start`, cleanly stopping any prior worker first (preventing duplicate threads or double webcam locks), resetting temporal state, and incrementing `streamKey` to open a fresh MJPEG stream.
- **`Stop`** *(red button)*: Calls `POST /api/stop`, sets the thread-safe stop event, joins the background worker, releases camera/video handles, and preserves the last frame/metrics/alerts on screen for inspection.
- **`Reset Session`**: Calls `POST /api/reset`, stops any running inference, deletes any staged/temporary uploaded file, clears all metric cards, trend charts, and alert history, and returns the UI to `IDLE` / `STANDBY`.

#### C. `OPERATING MODE` (`Original UMN` vs `Fast Demo`)
Explicitly distinguishes exact pipeline execution from approximate high-speed execution:
1. **`Original UMN` (Default):**
   - Runs **CSRNet on every frame** (`csrnet_interval = 1`), **frame step `1x`**, **`320px` inference width** (matching UMN's native `320×240`), **temporal window `16`**, **stride `4`**, **threshold `0.50`**.
   - Preserves exact original feature sampling behavior.
2. **`Fast Demo` (Optional):**
   - Sets **`CSRNet Interval = 2`** (configurable `2–4`), reusing the most recent CSRNet crowd count on intermediate frames (with `delta_count = 0.0` on reused frames) while **Farneback Optical Flow and RiskLSTM continue running every frame**.
   - Displays a visible amber warning callout in the sidebar: *"Fast Demo Mode: Reuses recent CSRNet count on intermediate frames... Alters original feature sampling; not identical to evaluated UMN accuracy."*
   - Note: Adjusting `CSRNet Interval` above `1` automatically switches the mode indicator to `Fast Demo`.

#### D. `ADVANCED SETTINGS` (Live-Updatable via `POST /api/settings`)
Every slider below updates the running worker immediately without needing to stop/restart:
1. **`RISK Threshold` (`0.10` – `0.95`, step `0.01`, default `0.50`):**
   - **What it is:** The probability cutoff applied to the LSTM's softmax output for the `RISK` class (`risk_score >= threshold` → `RISK`, otherwise `NORMAL`).
   - **Why `0.50` is default:** Matches the official training and untouched UMN test evaluation threshold (`83.05%` accuracy, `100%` recall, `46.06%` precision, `89` false positives).
   - **Preset buttons:**
     - **`Default (0.50)`**: Standard balanced binary softmax boundary.
     - **`Val Best-F1 (0.67)`**: Validation-derived threshold from `threshold_analysis_summary.json` (`98.82%` validation accuracy, `96.86%` validation RISK F1, reducing validation false positives from `5` to `1`). Provided for demonstration exploration without tuning on the test set.
   - **Important meaning:** `Model Risk Score` is the LSTM's learned classification score trained on UMN sequence transition labels—not a calibrated probability of a real-world stampede.
2. **`Inference Resolution` (`320px width`, `480px width`, `Original Full Resolution`):**
   - **What it controls:** Resizes a copy of the unannotated frame *only for inference* (preserving aspect ratio) when the source width exceeds the selected cap.
   - **Why `320px width (UMN Native / Fastest)` is default:** Native UMN footage is `320×240`, so `320px` leaves UMN completely untouched while accelerating `720p`/`1080p` MP4s and webcams by **~6–15×** compared to full HD inference.
3. **`CSRNet Interval` (`Every 1f` – `Every 4f`, default `1`):**
   - Controls how often CSRNet-B runs (`1` = every frame; `2–4` = every 2nd/3rd/4th frame). Useful when optical flow is fast (`~10 ms`) and you want higher FPS in `Fast Demo` mode.
4. **`Target Processing FPS` (`Uncapped` or `1` – `30` FPS, default `Uncapped`):**
   - When set to `Uncapped` (`0`), the worker processes frames as fast as the hardware allows. When set to `1–30 FPS`, the worker sleeps any remaining frame budget using `_stop_event.wait()`, capping processing speed smoothly without blocking `Stop`.
5. **`Uploaded Video Frame Step` (`1x` – `10x`, default `1x`):**
   - Applies to **uploaded/bundled video files only** (not live webcam). At `Nx`, after processing one frame, the worker fast-skips `N - 1` frames using `cap.grab()` so long or high-FPS videos advance faster. Left at `1x` by default to avoid silent frame skipping.

---

### 2.3 Center Video Monitoring Panel & OpenCV Overlays
Implemented in `frontend/src/components/VideoMonitor.jsx` and `crowdrisk/annotator.py`:

- **Before Starting:** Shows a dark standby stage (`Monitoring Feed Ready`) with usage instructions.
- **While Running / Completed:** Displays the MJPEG stream from `/api/video-stream?run=<streamKey>`.
- **Direct OpenCV Video Overlays (drawn onto a display copy after inference on the unannotated frame):**
  - **Full-frame colored border:** Green (`NORMAL`), Red (`RISK`), or Amber (`INITIALIZING`).
  - **Top-left translucent HUD card:**
    - `CROWDRISK AI`
    - `Crowd Count: <rounded integer>` (aggregate density-map estimate; no individual person bounding boxes are drawn because CSRNet is a density regressor, not an object detector)
    - `Status: INITIALIZING (k/16)` or `Status: NORMAL` / `Status: RISK`
    - `Model Risk Score: XX.X%` (omitted during `INITIALIZING`)
    - `Processing FPS: XX.X`
  - **Bottom Alert Banner (when `Status == RISK`):** Dark red bar with bright red border and white text: `WARNING: ABNORMAL CROWD MOVEMENT DETECTED`.
  - **Display scaling:** Small `320×240` frames are upscaled proportionally to `480px` height (`640×480`) for crisp text legibility; large HD frames are capped at `720px` display width (`max_display_w = 720`) to keep JPEG streaming fast.
- **Metadata Bar Below Video:** Shows active source name, current `Frame #`, `UMN Seq` (if active), `Boundary Guard ON` (if active), `Infer WxH`, `Backend <X> FPS`, and `Stream <Y> FPS`.
- **Progress Bar:** Shown for uploaded/bundled videos where `total_frames` is known (`Video progress: frame X / Y (Z%)`).

---

### 2.4 Right-Side Metric Cards (`frontend/src/components/MetricCards.jsx`)
Updated at ~8 Hz via WebSocket `/ws/metrics`:

1. **`ESTIMATED CROWD COUNT`:** Exact floating-point CSRNet (`partB`) density-map sum (e.g., `4.4`), with subtitle `CSRNet (partB) density sum`.
2. **`CLASSIFICATION`:** Current state (`STANDBY`, `INITIALIZING`, `NORMAL`, or `RISK`) color-coded gray/amber/green/red, with subtitle `Threshold ≥ 0.50` (updates live with threshold slider).
3. **`MODEL RISK SCORE`:** LSTM `RISK`-class softmax percentage (e.g., `61.4%`), or `Init (k/16)` while the 16-frame window fills.
4. **`MEAN MOTION MAGNITUDE`:** Raw mean Farneback dense optical flow pixel displacement (`mean_magnitude`, e.g., `0.249`). Displays actual numeric magnitude without arbitrary Low/Medium/High labels.
5. **`PROCESSING / STREAM FPS`:**
   - Primary value: **Backend `processing_fps`** (measured over a sliding window of 15 processed frames in `CrowdRiskEngine`).
   - Subtitle: **`MJPEG delivery: X.X fps`** (measured by `DeliveryRateTracker` as frames are written to the HTTP MJPEG stream).
6. **`ELAPSED / FRAME / VIDEO TS`:** Wall-clock elapsed time since inference started (`s`), current frame index (`#`), and source video timestamp (`s`).

---

### 2.5 Bottom Analytics Charts & Risk Alert History (`frontend/src/components/AnalyticsPanel.jsx`)
Throttled to update **once per second (~1 Hz)** over `/ws/metrics`, backed by a bounded `collections.deque(maxlen=360)` so long webcam sessions never leak memory:

1. **`Estimated Crowd Count vs Frame`:** Blue Recharts line chart tracking density count over the last 360 processed frames.
2. **`Model Risk Score (%) vs Frame`:** Red Recharts line chart (`0–100` Y-axis domain) plotting LSTM risk percentages once the 16-frame window is ready.
3. **`Mean Motion Magnitude vs Frame`:** Green Recharts line chart plotting Farneback optical flow intensity over time.
4. **`Risk Alert History (Transition-Triggered)`:**
   - In-memory table (capped at 100 latest events) showing `Alert Time`, `Frame`, `Video Time`, `Risk Score`, `Crowd Count`, and `Motion Mag`.
   - **Why transition-triggered:** An alert row is logged **only when the status transitions into `RISK`** (`prev_status != "RISK" and current_status == "RISK"`), preventing hundreds of duplicate rows during one continuous `RISK` episode while keeping the live video status and border strictly faithful to every window prediction.

---

### 2.6 Footer
Always visible at the bottom of the dashboard:
- **Left:** *"Research prototype for crowd activity monitoring. Model predictions are not verified emergency warnings."*
- **Right:** *"UMN Offline Test (Part A, thr 0.50): Acc 83.05% | Recall 100% | Prec 46.06% | ROC-AUC 0.9895 (89 FP)"* — explicitly framing historical dataset metrics separately from live accuracy.

---

## 3. Backend API, Streaming & Thread-Safety Audit

### 3.1 REST & WebSocket Endpoints (`backend/api.py`)
| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | `GET` | Returns model readiness, `device`, `lstm_device`, `csrnet_variant` (`partB`), checkpoint names, `lstm_epoch`, and `bundled_umn_available`. |
| `/api/status` | `GET` | Full snapshot including worker state, metrics, alerts, history, UMN sequence metadata, and staged upload filename. |
| `/api/upload` | `POST` | Streams uploaded `.mp4`/`.avi`/`.mov` to a temp file, validates non-empty & OpenCV decodability, returns `{filename, size_bytes, total_frames, source_fps, resolution}`. |
| `/api/start` | `POST` | Starts video, bundled UMN, or webcam inference via `asyncio.to_thread(...)`, stopping any previous worker first. |
| `/api/stop` | `POST` | Signals stop event, waits up to 5s for worker join, releases capture handles, returns final status + history. |
| `/api/reset` | `POST` | Stops worker, deletes staged/temp uploaded files, resets engine/metrics/history/alerts to `IDLE`. |
| `/api/settings` | `POST` | Live-updates `threshold`, `performance_mode`, `target_fps`, `frame_stride`, `max_inference_width`, and `csrnet_interval`. |
| `/api/video-stream` | `GET` | `StreamingResponse` (`multipart/x-mixed-replace; boundary=frame`, `Cache-Control: no-store`) yielding latest binary JPEG frames. |
| `/ws/metrics` | `WS` | Pushes JSON metrics every `0.125s` (~8 Hz) and includes `history` every `1.0s` or on state transitions. |

### 3.2 Concurrency, Resource Safety & Failure Handling
- **Non-blocking Event Loop:** `cv2.VideoCapture` reads, uploads/probing, and `session.wait_for_frame()` all execute in worker threads or `asyncio.to_thread`, never blocking FastAPI's event loop.
- **No Unbounded Queues:** `InferenceSession` holds only the latest `FrameResult` (`_latest_result`) plus bounded `history` (`maxlen=360`) and `alerts` (`maxlen=100`). Slow browsers skip stale display frames automatically via `frame_seq` without dropping frames from the ML temporal buffer.
- **No Reload Leakage:** `run_dashboard.sh` runs `uvicorn backend.main:app` without `--reload` so models are loaded once and webcam devices are never opened twice.
- **Clean Shutdown & Temp Cleanup:** `InferenceSession._run_loop` releases `cap.release()` in a `finally:` block, deletes temporary files when no longer staged, and `backend/main.py` calls `session.reset(clear_staged_upload=True)` on server shutdown.

---

## 4. Machine Learning Pipeline & M2 Optimizations (`crowdrisk/`)

### 4.1 Models & Artifacts Used (Matched Pipelines — Zero Mismatch)
1. **Default Matched Part A Pipeline (`CROWDRISK_VARIANT=partA`, default):**
   - **CSRNet Part A:** `checkpoints/partA/best_csrnet_A_mae.pth` (`MPS`)
   - **Scaler:** `outputs/umn_risk/normalized/scaler_A.pkl`
   - **Temporal Classifier:** `outputs/umn_risk/lstm/best_lstm_model.pth` (epoch `10`, `CPU`)
   - Selected as default after independent UMN validation (`98.11%` accuracy / `1.46%` FPR @ `0.50`; `98.82%` accuracy / `0.29%` FPR @ `0.67`).
2. **Matched Part B Pipeline (`CROWDRISK_VARIANT=partB`):**
   - **CSRNet Part B:** `checkpoints/partB/best_csrnet_b_mae.pth` (`MPS`)
   - **Scaler:** `outputs/umn_risk/normalized/scaler_B.pkl` (fitted exclusively on UMN Part B `TRAIN` frames)
   - **Temporal Classifier:** `outputs/umn_risk/lstm_partB/best_lstm_model_partB.pth` (epoch `17`, `CPU`)
   - Eliminated the prior `Part B + scaler_A` mismatch (`31.78%` VAL FPR → `5.25%` @ `0.50`, `2.04%` @ `0.87`), though Part A still generalizes better on unseen Plaza test sequences (`19.82%` vs `61.92%` TEST FPR).
3. **Farneback Dense Optical Flow, SSIM & Spatial Diagnostics (`crowdrisk/features.py`):**
   - Exact parameters from `Finaltraining/OpticalFlow/optical_flow_umn.py`: `pyramid_scale=0.5`, `levels=3`, `winsize=15`, `iterations=3`, `poly_n=5`, `poly_sigma=1.2`, `motion_threshold=1.0`, `entropy_bins=32`.
   - Extracts the 6 motion features (`mean_magnitude`, `motion_ratio`, `mean_acceleration`, `mean_divergence`, `scene_change`, `motion_entropy`) plus read-only UI diagnostic indicators (`spatial_coverage`, `active_region_fraction`, `direction_consistency`, `relative_motion_spike`).
4. **Optional Temporal Alert Confirmation (`crowdrisk/alert_policy.py`):**
   - Supports **`Original Raw`** mode (immediate `NORMAL`/`RISK`) and **`Confirmed Alert`** mode (`NORMAL` / `MONITORING` / `RISK` with entry threshold, sustained duration `0.25–2.0s`, exit threshold `0.45`, and `1.0s` recovery, advancing strictly on newly evaluated stride-4 LSTM windows).
5. **Custom Dataset Recording & Retraining Workflow:**
   - `scripts/record_custom_clips.py` records/registers labeled normal (`standing_still`, `hand_gestures`, `talking`, `walking`, etc.) and simulated abnormal clips into `datasets/custom/manifest.csv`.
   - `scripts/retrain_custom_lstm.py` splits strictly by `session_id` (zero window overlap leakage) and writes separate checkpoints under `outputs/custom_risk/`.

### 4.2 Why Concurrency, CPU LSTM, and Matched Pipelines Matter
- **Concurrent CSRNet + Optical Flow:** PyTorch MPS dispatch and OpenCV C++ Farneback both release Python's GIL, so running them concurrently in `ThreadPoolExecutor(max_workers=2)` overlaps CPU motion math (`~10.3 ms`) with GPU density estimation (`~38.6 ms`), yielding **`40.75 ms/frame` (`24.54 FPS`)** for Part A and **`40.99 ms/frame` (`24.39 FPS`)** for Part B.
- **CPU RiskLSTM:** Running `(1, 16, 8)` LSTM on CPU takes `0.203 ms` vs `1.260 ms` on MPS (max diff `2.98e-7`).

---

## 5. Complete File Inventory

| Path | Description |
|---|---|
| `backend/main.py` | FastAPI lifespan, single model-bundle startup, CORS config |
| `backend/api.py` | REST endpoints (`/api/*`) and metrics WebSocket (`/ws/metrics`) |
| `backend/streaming.py` | Async MJPEG generator and `DeliveryRateTracker` |
| `frontend/src/App.jsx` | Main dashboard shell, state orchestration, header & footer |
| `frontend/src/hooks/useCrowdRiskSocket.js` | Reconnecting `/ws/metrics` WebSocket hook |
| `frontend/src/components/VideoMonitor.jsx` | Memoized MJPEG `<img>` stage, progress bar, stream stats |
| `frontend/src/components/SidebarControls.jsx` | Input modes, upload dropzone, modes, threshold & FPS controls |
| `frontend/src/components/MetricCards.jsx` | 6 live telemetry metric cards |
| `frontend/src/components/AnalyticsPanel.jsx` | 3 Recharts trend plots + transition-triggered Alert History table |
| `frontend/src/styles/dashboard.css` | Dark surveillance dashboard styling |
| `frontend/vite.config.js` | Vite proxy (`/api` and `/ws` → `127.0.0.1:8000`) |
| `crowdrisk/models.py` | `CSRNetB`, `RiskLSTM`, `load_model_bundle()`, device selection |
| `crowdrisk/features.py` | Exact optical flow, divergence, SSIM, entropy formulas |
| `crowdrisk/inference.py` | `CrowdRiskEngine` (concurrent MPS+CPU inference & temporal buffer) |
| `crowdrisk/annotator.py` | OpenCV border/HUD/banner rendering + JPEG encoding |
| `crowdrisk/worker.py` | `InferenceSession` worker thread, condition variable, temp cleanup |
| `run_dashboard.sh` | Clean startup/shutdown script for FastAPI + React |
| `requirements_web.txt` | FastAPI/Uvicorn/WebSockets web dependencies |
| `README_REACT_DASHBOARD.md` | Developer launch & architecture documentation |

---

## 6. Observed Benchmarks & Verification Results

### 6.1 Mac M2 Isolated Stage Timings (`320×240` UMN, CSRNet-B on `mps:0`)
| Stage | Median | p95 |
|---|---:|---:|
| Video decode (`cap.read`) | `0.075 ms` | `0.137 ms` |
| Image prep + GPU tensor upload | `0.726 ms` | `0.925 ms` |
| CSRNet-B (`mps:0`, synced) | `38.571 ms` | `38.897 ms` |
| Farneback Optical Flow (CPU) | `6.323 ms` | `6.902 ms` |
| SSIM + motion stats (CPU) | `3.994 ms` | `4.430 ms` |
| Concurrent CSRNet-B + Flow/SSIM | **`39.76 ms`** | *(vs `49.61 ms` sequential)* |
| `StandardScaler` (`DataFrame` → NumPy) | `0.740 ms` → **`0.0016 ms`** | — |
| `RiskLSTM` (`MPS` → `CPU`) | `1.260 ms` → **`0.203 ms`** | `0.252 ms` (CPU) |
| OpenCV Annotate + JPEG encode | `1.123 ms` | `1.316 ms` |

### 6.2 End-to-End Throughput, Parity & Integration Checks
- **Production Engine (`Original UMN Mode`, `320px`):** `40.87 ms` median (`p95 = 42.72 ms`), **`24.47 FPS`**.
- **Production Engine (`Fast Demo Mode`):** `13.44 ms` median at `CSRNet every 2f`; `11.98 ms` median at `CSRNet every 3f`.
- **CSRNet-B Parity:** `0.0` max diff vs `outputs/umn_risk/csrnet/partB/umn_csrnet_features_partB.csv` on `datasets/UMN/frames/`; `0.3540` max count diff and `0.00280` `mean_magnitude` diff on AVI Seq 9 (`5597–5616`) vs saved JPEG CSVs.
- **Full-Stack Vite Proxy Test (`http://127.0.0.1:5173` → `8000`):**
  - Bundled UMN Seq 9 observed `INITIALIZING` → `NORMAL` → `RISK` (alert at frame `6107`, `61.4%`), `processing_fps = 23.97 FPS`, MJPEG `delivery_fps = 23.95 FPS` (client-measured `24.03 FPS`), WebSocket at `8.6 Hz`.
  - Uploaded 60-frame AVI clip streamed `58` MJPEG frames at `23.98 FPS` (`24.1 FPS` backend); invalid `.txt` upload rejected with `400`.
  - Unavailable webcam (`camera_index: 9`) handled cleanly (`ERROR` state → `/api/reset` → `IDLE`).
  - `frontend` production build (`npm run build`) succeeded in `1.48s`.

---

## 7. Known Limitations

1. **Browser-Rendered FPS & Live Physical Webcam:** Chrome DevTools MCP could not attach during automated testing (`DevToolsActivePort` missing) and macOS camera permissions were denied to the sandboxed agent, though the React UI has been launched in Chrome (`127.0.0.1:5173`). Live physical webcam throughput depends on your Mac's camera capture rate and macOS camera permissions.
2. **Historical Offline Evaluation vs. Live Accuracy:** Offline UMN evaluation (with Part A features at threshold `0.50`) produced `83.05%` accuracy, `100.0%` recall, `46.06%` precision, `0.9895` ROC-AUC, and `89` false positives on the test split. High false-positive rates on out-of-distribution scenes (such as single-person close-up webcam footage) are an expected limitation of the UMN-trained classifier.
3. **Not a Safety-Certified System:** The system is a research/academic prototype for crowd activity monitoring and is **not** a validated emergency or stampede prevention system.
