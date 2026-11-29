# CrowdRisk AI — Final Dashboard Research, Architecture, and System Implementation Audit

**Document Purpose:** Publication-grade technical, architectural, visual, and empirical audit of the completed **CrowdRisk AI** interactive crowd activity monitoring platform (**React JS + FastAPI + Apple Silicon MPS/CPU PyTorch Engine**), prepared for academic project documentation, IEEE/conference manuscript drafting, and system reproducibility.

**Primary Workspace:** `/Users/shreyaskadlimatti/Downloads/final-project`  
**Audit Assets Directory:** `paper-audit-assets/`  
**Active Default Runtime Variant:** `partA` (`best_csrnet_A_mae.pth` + `scaler_A.pkl` + `best_lstm_model.pth`, Epoch 10), overridable via `CROWDRISK_VARIANT=partB`  
**Verification Platform:** Apple Silicon Mac (M2, PyTorch MPS + CPU), FastAPI / Uvicorn backend, React 18 + Vite 6 frontend, Chromium Headless UI capture

---

## Table of Contents

1. [System Overview and Research Paper Abstract](#1-system-overview-and-research-paper-abstract)
2. [Complete End-to-End System Architecture](#2-complete-end-to-end-system-architecture)
   - [2.1 Fifteen-Stage Pipeline Specification](#21-fifteen-stage-pipeline-specification)
   - [2.2 Publication-Ready Architecture Diagrams (Mermaid)](#22-publication-ready-architecture-diagrams-mermaid)
3. [Integrated Machine Learning Inference](#3-integrated-machine-learning-inference)
   - [3.1 Active Model Bundle Configuration (`partA` vs. `partB`)](#31-active-model-bundle-configuration-parta-vs-partb)
   - [3.2 Spatial Density, Dense Motion, and Feature Fusion](#32-spatial-density-dense-motion-and-feature-fusion)
   - [3.3 Normalization, Rolling Windowing, and RiskLSTM Classification](#33-normalization-rolling-windowing-and-risklstm-classification)
   - [3.4 Initialization, Boundary Guards, and One-Time Model Reuse](#34-initialization-boundary-guards-and-one-time-model-reuse)
4. [Complete Dashboard Visual Element Audit](#4-complete-dashboard-visual-element-audit)
   - [4.1 Header and System Status](#41-header-and-system-status)
   - [4.2 Input Source Selection](#42-input-source-selection)
   - [4.3 Session Controls](#43-session-controls)
   - [4.4 Operating Modes (`Original UMN` vs. `Fast Demo`)](#44-operating-modes-original-umn-vs-fast-demo)
   - [4.5 Advanced Settings and Alert Policy Controls](#45-advanced-settings-and-alert-policy-controls)
   - [4.6 Central Video Monitoring Panel](#46-central-video-monitoring-panel)
   - [4.7 Video Annotations and Visual Indicators](#47-video-annotations-and-visual-indicators)
   - [4.8 Live Metric Cards and Spatial Diagnostics](#48-live-metric-cards-and-spatial-diagnostics)
   - [4.9 Temporal Analytics and Live Charts](#49-temporal-analytics-and-live-charts)
   - [4.10 Transition-Triggered Risk Alert History](#410-transition-triggered-risk-alert-history)
   - [4.11 Dashboard Footer and Offline Evaluation Provenance](#411-dashboard-footer-and-offline-evaluation-provenance)
5. [Frontend Implementation (`frontend/`)](#5-frontend-implementation-frontend)
6. [Backend Implementation (`backend/` & `crowdrisk/`)](#6-backend-implementation-backend--crowdrisk)
7. [Real-Time Video Streaming and Telemetry Architecture](#7-real-time-video-streaming-and-telemetry-architecture)
8. [Hardware Acceleration and Performance Optimizations](#8-hardware-acceleration-and-performance-optimizations)
9. [Empirical Performance Evaluation](#9-empirical-performance-evaluation)
10. [Functional Testing and System Verification](#10-functional-testing-and-system-verification)
11. [Consolidated Offline Machine Learning Evaluation Results](#11-consolidated-offline-machine-learning-evaluation-results)
12. [Dashboard Screenshots and Academic Figures](#12-dashboard-screenshots-and-academic-figures)
13. [Research and Engineering Contributions](#13-research-and-engineering-contributions)
14. [Potential Practical Applications](#14-potential-practical-applications)
15. [Limitations and Future Research Directions](#15-limitations-and-future-research-directions)
16. [Research Paper and Project Report Content Pack](#16-research-paper-and-project-report-content-pack)
    - [16.1 Ready-to-Adapt Section Paragraphs](#161-ready-to-adapt-section-paragraphs)
    - [16.2 Concise IEEE-Style System Implementation Subsection](#162-concise-ieee-style-system-implementation-subsection)
    - [16.3 Suggested Figure Captions and Table Titles](#163-suggested-figure-captions-and-table-titles)
17. [Final Conclusion and Supporting Source-File References](#17-final-conclusion-and-supporting-source-file-references)

---

## 1. System Overview and Research Paper Abstract

### 1.1 Transition from Offline Pipeline to Interactive Monitoring Platform

**CrowdRisk AI** integrates a trained hybrid spatial–temporal crowd anomaly detection pipeline into a full-stack, interactive monitoring system built on **FastAPI**, **PyTorch**, **OpenCV**, and **React JS (Vite)**. Offline crowd analysis models—specifically **CSRNet** for convolutional density estimation, **Farneback dense optical flow** plus **SSIM** for motion and structural kinematics, **StandardScaler** for feature standardization, and a stacked/regularized single-layer **LSTM** (`RiskLSTM`) for sequence classification—traditionally operate as batch scripts over pre-extracted frame folders.

The implemented system converts those exact offline preprocessing, feature ordering, normalization, and windowing invariants into a stateful, multi-threaded real-time inference engine (`crowdrisk/`). This engine processes three unified video acquisition pathways—pre-recorded file uploads (`.mp4`, `.avi`, `.mov`), the bundled **UMN Crowd Activity** benchmark video (`datasets/UMN/Crowd-Activity-All.avi` across Sequences 1–11), and live USB/integrated webcams (`cv2.VideoCapture` camera index selection)—through a single analytical pipeline. On consumer Apple Silicon hardware (Mac M2), CSRNet density estimation runs on **PyTorch Metal Performance Shaders (MPS)** concurrently with CPU-resident Farneback optical flow and SSIM computation via a two-worker `ThreadPoolExecutor`, while the compact `(1, 16, 8)` `RiskLSTM` runs on CPU to avoid GPU dispatch latency. An asynchronous FastAPI server delivers annotated frames via a multipart **MJPEG HTTP stream** and telemetry/history packets over an independent **WebSocket** to a dark-mode React operator dashboard featuring live controls, metric cards, interactive Recharts time-series curves, and transition-triggered alert logging.

### 1.2 Research Paper Abstract (Application Focus — 227 Words)

> **Abstract** — Real-time abnormal crowd behavior monitoring requires combining spatial crowd density awareness with short-term motion dynamics while maintaining responsive visualization latency on commodity hardware. This work presents **CrowdRisk AI**, an end-to-end interactive crowd activity monitoring platform that operationalizes a hybrid spatial–temporal deep learning pipeline within a decoupled **FastAPI** backend and **React JS** web interface. For each acquired video frame from uploaded recordings, benchmark datasets, or live camera feeds, the inference engine computes crowd counts via **CSRNet** density map integration alongside six dense optical-flow and structural-similarity kinematics derived from the **Farneback** algorithm and **SSIM**. These eight standardized features are buffered into overlapping 16-frame temporal windows (stride 4) and classified by a trained **RiskLSTM** network into *NORMAL* or *RISK* states with a continuous softmax probability score. To achieve interactive throughput on **Apple Silicon (M2)** hardware without altering trained model mathematics, CSRNet executes asynchronously on PyTorch **MPS** concurrently with CPU optical-flow extraction via a thread pool, while tiny temporal sequence inference executes directly on CPU and normalized arrays bypass redundant DataFrame serialization. Annotated frames are streamed continuously as latest-frame **MJPEG** over HTTP, decoupled from an **8 Hz WebSocket** telemetry and chart channel. Empirical evaluation demonstrates sustained live processing at **23.1–24.31 FPS** (median frame latency **39.91 ms**) in full-fidelity mode and **35.6 FPS** live in `Fast Demo` interval-2 mode, validating practical real-time monitoring feasibility.

---

## 2. Complete End-to-End System Architecture

### 2.1 Fifteen-Stage Pipeline Specification

Verification of `backend/main.py`, `backend/api.py`, `backend/streaming.py`, `crowdrisk/worker.py`, `crowdrisk/inference.py`, `crowdrisk/features.py`, `crowdrisk/annotator.py`, and `frontend/src/` confirms the following exact **15-stage runtime pipeline**:

| Stage | Subsystem / Module | Input | Output | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **1. Video Input** | `SidebarControls.jsx`, `backend/api.py` | User upload (`.mp4/.avi/.mov`), UMN seq (`1–11`), or webcam index (`0–10`) | Active capture specification (`StartRequest`) | Unified source selection across prerecorded files, benchmark replay, and live cameras |
| **2. Frame Acquisition** | `crowdrisk/worker.py` (`_run_loop`) | OpenCV `cv2.VideoCapture` stream (`cap.read()` / `cap.grab()`) | Raw OpenCV BGR `ndarray`, frame index, video timestamp (`s`) | Sequential decoding with optional `frame_stride` skipping and webcam `BUFFERSIZE=1` |
| **3. Frame Preprocessing** | `crowdrisk/inference.py` (`_prepare_inference_frame`) | Raw BGR frame, `max_inference_width` (`320`, `480`, or native) | Resized BGR frame (`cv2.INTER_AREA`), grayscale copy, normalized NCHW tensor | Enforces dataset-native `320px` scale (or user-selected resolution) and ImageNet normalization directly on `bundle.device` |
| **4. CSRNet Density Estimation** | `crowdrisk/models.py` (`CSRNetB`), `inference.py` | Preprocessed RGB tensor `(1, 3, H, W)` on MPS/CUDA/CPU | Predicted density map & scalar `crowd_count` (`density_out.sum().item()`) | Estimates spatial crowd count; skipped on intermediate frames when `csrnet_interval > 1` (`Fast Demo`) |
| **5. Farneback Optical Flow & SSIM** | `crowdrisk/features.py` (`compute_optical_flow_features`) | `previous_gray`, `current_gray`, `previous_flow` | 6 fused motion/structural features + 3 spatial diagnostics | Quantifies pixel velocity, active ratio, acceleration, divergence, entropy, and `1 - SSIM` scene change |
| **6. 8D Feature Fusion** | `crowdrisk/inference.py` | `count`, `delta_count`, and 6 optical-flow/SSIM scalars | Ordered `float32` vector `raw_vec` shape `(8,)` | Aligns live spatial-density and motion cues into the exact offline feature schema |
| **7. StandardScaler Normalization** | `crowdrisk/inference.py`, `models.py` | Raw `float32` vector `(8,)`, `scaler_mean`, `scaler_scale` | Zero-mean, unit-variance `norm_vec` shape `(8,)` | Standardizes heterogeneous feature magnitudes via direct NumPy vector arithmetic |
| **8. Rolling Temporal Window** | `crowdrisk/inference.py` (`_buffer`) | Incoming normalized vectors `norm_vec` | Rolling `deque(maxlen=16)` matrix `seq` shape `(1, 16, 8)` | Accumulates 16-frame short-term temporal context; reports `INITIALIZING` until buffer is full |
| **9. LSTM Classification** | `crowdrisk/models.py` (`RiskLSTM`), `inference.py` | CPU tensor `(1, 16, 8)` evaluated every `WINDOW_STRIDE = 4` frames | Raw 2-class logits `[logit_0, logit_1]` | Models temporal escalation/dissipation patterns over 16-frame sequences |
| **10. Risk Score & Alert Policy** | `crowdrisk/inference.py`, `crowdrisk/alert_policy.py` | Logits, user `threshold`, `alert_mode` (`raw` / `confirmed`) | Softmax `risk_score` `∈ [0, 1]`, `raw_status`, `confirmed_status`, `status` | Computes `P(RISK)` and optionally applies hysteresis (`exit ≤ 0.45`) and sustained duration check |
| **11. Frame Annotation** | `crowdrisk/annotator.py` (`annotate_frame_canvas`) | Raw BGR frame, count, status, risk score, FPS, buffer progress | Annotated BGR display canvas (`min_h=480`, `max_w=720`) | Draws semantic border (`Green`/`Red`/`Amber`), HUD card, and warning banner when `RISK` |
| **12. JPEG Encoding** | `crowdrisk/annotator.py` (`annotate_frame_with_jpeg`) | Annotated BGR display canvas | Compressed JPEG `bytes` (`IMWRITE_JPEG_QUALITY = 82`) | Compresses annotated output once per processed frame (`compute_rgb=False` eliminates unused RGB arrays) |
| **13. MJPEG Video Streaming** | `backend/streaming.py` (`mjpeg_async_generator`) | Latest-frame JPEG buffer protected by `threading.Condition` | `multipart/x-mixed-replace; boundary=frame` HTTP chunks | Pushes latest frame asynchronously to browser `<img>`, dropping stale unconsumed frames |
| **14. WebSocket Telemetry** | `backend/api.py` (`metrics_websocket`) | `session.snapshot(...)` + `DeliveryRateTracker` | JSON telemetry packets (`~8 Hz` scalar, `1 Hz` chart history) | Delivers numerical metrics, alert events, and rolling `maxlen=360` chart arrays independently of video bytes |
| **15. React Dashboard Visualization** | `frontend/src/` (`App.jsx` & child components) | MJPEG HTTP stream + WebSocket JSON state | Live DOM UI: stream, 6 metric cards, 3 Recharts plots, alerts table | Presents interactive monitoring controls, live annotations, time-series trends, and episode logs |

---

### 2.2 Publication-Ready Architecture Diagrams (Mermaid)

#### Diagram 1: Overall System Architecture

```mermaid
flowchart LR
    subgraph Sources["Video Input Sources"]
        U["Uploaded Video (.mp4 / .avi / .mov)"]
        B["Bundled UMN Dataset (Seq 1–11)"]
        W["Live Webcam (Camera Index 0–10)"]
    end

    subgraph Backend["FastAPI & Python Worker Runtime (Port 8000)"]
        API["FastAPI Router (/api/*, /ws/metrics)"]
        SESS["InferenceSession (Thread-Safe State + Frame Condition)"]
        ENG["CrowdRiskEngine (15-Stage Pipeline)"]
        MBUF["Latest-Frame JPEG Buffer"]
        MJPEG["Async MJPEG Streamer (/api/video-stream)"]
    end

    subgraph Compute["Hardware-Partitioned Compute"]
        MPS["Apple Silicon MPS: CSRNetB Density Map"]
        CPU["CPU: Farneback Optical Flow, SSIM, Scaler, RiskLSTM, JPEG"]
    end

    subgraph Frontend["React 18 + Vite Dashboard (Port 5173 Proxy)"]
        CTRL["SidebarControls & Header Status"]
        VID["VideoMonitor (Memoized MJPEG img)"]
        CARDS["MetricCards & Risk Alert History"]
        CHARTS["AnalyticsPanel (3 Recharts LineCharts)"]
    end

    U --> API
    B --> API
    W --> API
    API --> SESS --> ENG
    ENG --> MPS
    ENG --> CPU
    MPS --> ENG
    CPU --> ENG
    ENG --> MBUF --> MJPEG --> VID
    SESS -->|"~8 Hz Telemetry + 1 Hz History"| API
    API -->|"WebSocket JSON"| CTRL
    API -->|"WebSocket JSON"| CARDS
    API -->|"WebSocket JSON"| CHARTS
    CTRL -->|"REST /api/start, /stop, /reset, /settings, /upload"| API
```

#### Diagram 2: Machine Learning Inference Pipeline (Per Frame)

```mermaid
flowchart TD
    F["Input Frame (OpenCV BGR)"] --> BG{"Boundary Guard ON & New UMN Seq?"}
    BG -->|"Yes"| RST["Reset Buffer, Prev Gray/Flow, Prev Count, Policy"]
    BG -->|"No"| RSZ["Resize to Inference Width (Default 320px)"]
    RST --> RSZ

    RSZ --> SPLIT["Concurrent ThreadPool Execution"]
    SPLIT --> CCHECK{"Run CSRNet? (frame % csrnet_interval == 0)"}
    CCHECK -->|"Yes"| CSR["Normalize RGB Tensor -> CSRNetB (MPS) -> Crowd Count"]
    CCHECK -->|"No (Fast Demo)"| REUSE["Reuse Previous Crowd Count"]

    SPLIT --> FLW["Farneback Optical Flow + SSIM + 4x4 Grid Diagnostics (CPU)"]

    CSR --> FUSE["Fuse 8D Vector: count, delta_count, mean_mag, motion_ratio, accel, div, scene_change, entropy"]
    REUSE --> FUSE
    FLW --> FUSE

    FUSE --> NORM["NumPy StandardScaler: (x - mean) / scale"]
    NORM --> WIN["Append to 16-Frame Rolling Window Deque"]
    WIN --> RDY{"Buffer Length == 16?"}
    RDY -->|"No (Frames 1–15)"| INIT["Status = INITIALIZING (Score = None)"]
    RDY -->|"Yes"| STRD{"Frames Since Eval >= 4?"}
    STRD -->|"No"| HOLD["Reuse Latest LSTM Risk Score"]
    STRD -->|"Yes"| LSTM["RiskLSTM Forward on CPU (1, 16, 8) -> Softmax P(RISK)"]

    LSTM --> POL["Apply Threshold & Alert Policy (Raw vs Confirmed)"]
    HOLD --> POL
    INIT --> ANN["Annotate Canvas + Encode JPEG (Quality 82)"]
    POL --> ANN
```

#### Diagram 3: Frontend–Backend Communication Protocol

```mermaid
sequenceDiagram
    participant UI as React UI (Vite :5173)
    participant API as FastAPI Backend (:8000)
    participant WK as InferenceSession Worker Thread
    participant ST as MJPEG Async Generator

    UI->>API: GET /api/status (Initial metadata + UMN sequences)
    API-->>UI: 200 JSON (state=IDLE, csrnet_variant, sequences)
    UI->>API: WS /ws/metrics (Persistent telemetry channel)

    opt Upload Mode
        UI->>API: POST /api/upload (Multipart video file)
        API->>API: Validate extension + OpenCV cv2.VideoCapture probe
        API-->>UI: 200 JSON (filename, total_frames, source_fps, resolution)
    end

    UI->>API: POST /api/start (source_mode, threshold, alert_mode, speed settings)
    API->>WK: Spawn background daemon worker thread
    API-->>UI: 200 JSON (state=RUNNING, frame_seq)
    UI->>ST: GET /api/video-stream?run=streamKey (Memoized img src)

    loop Continuous Asynchronous Processing
        WK->>WK: Process frame -> Update latest_frame_jpeg & _history -> notify_all()
        ST-->>UI: multipart/x-mixed-replace JPEG frame (latest available)
        API-->>UI: WebSocket JSON every 0.125s (~8 Hz scalars; history/alerts at 1 Hz)
    end

    opt Live Parameter Tuning
        UI->>API: POST /api/settings (threshold, alert_mode, resolution, interval, fps)
        API->>WK: Update engine parameters thread-safely without restart
    end

    UI->>API: POST /api/stop or POST /api/reset
    API->>WK: Set stop_event, join worker, cleanup temp files
```

#### Diagram 4: Live Webcam Processing Workflow

```mermaid
flowchart TD
    WC["User Selects Webcam + Camera Index (Default 0)"] --> CLICK["Click Start Inference -> POST /api/start (source_mode=webcam)"]
    CLICK --> OPEN["OpenCV cv2.VideoCapture(camera_index) + CAP_PROP_BUFFERSIZE=1"]
    OPEN --> CHK{"cap.isOpened()?"}
    CHK -->|"No"| ERR1["State = ERROR: Cannot open webcam index N (permission/hardware hint)"]
    CHK -->|"Yes"| LOOP["Spawn CrowdRisk-WebcamWorker Thread"]
    LOOP --> READ{"cap.read() Success?"}
    READ -->|"Yes"| RESETF["failed_reads = 0 -> Timestamp = perf_counter - start_time -> Engine.process_frame()"]
    READ -->|"No"| CNT["failed_reads += 1; sleep(0.04s)"]
    CNT --> CHK25{"failed_reads >= 25?"}
    CHK25 -->|"No"| LOOP
    CHK25 -->|"Yes"| ERR2["State = ERROR: Webcam disconnected or permission revoked"]
    RESETF --> PUB["Publish JPEG + Metrics -> Optional target_fps pacing -> Check stop_event"]
    PUB --> LOOP
```

#### Diagram 5: Uploaded Video Processing Workflow

```mermaid
flowchart TD
    DROP["User Selects / Drops File (.mp4, .avi, .mov)"] --> UP["POST /api/upload"]
    UP --> EXT{"Allowed Extension?"}
    EXT -->|"No"| E400["HTTP 400: Unsupported format"]
    EXT -->|"Yes"| TMP["Stop Active Session -> Write Temp File (crowdrisk_api_*)"]
    TMP --> PROBE["Probe via cv2.VideoCapture: count, FPS, width, height, frame 1 decode"]
    PROBE --> PV{"Readable Frames?"}
    PV -->|"No"| DEL1["Delete Temp File -> HTTP 400 Error"]
    PV -->|"Yes"| STAGE["Stage Upload Path + Return Metadata to React UI"]
    STAGE --> START["User Clicks Start Inference -> POST /api/start (source_mode=upload)"]
    START --> WLOOP["Worker Reads Frame -> Engine.process_frame() -> Publish MJPEG & Telemetry"]
    WLOOP --> STR{"frame_stride > 1?"}
    STR -->|"Yes"| GRAB["Advance frame_stride - 1 frames via lightweight cap.grab()"]
    STR -->|"No"| NEXT{"EOF or stop_event?"}
    GRAB --> NEXT
    NEXT -->|"EOF"| DONE["State = COMPLETED + Cleanup Temp File"]
    NEXT -->|"Continue"| WLOOP
```

#### Diagram 6: Concurrent CPU and GPU (Apple Silicon MPS) Execution

```mermaid
flowchart LR
    IN["Resized Inference Frame (320x240 BGR)"] --> POOL["ThreadPoolExecutor(max_workers=2, prefix='CR-Infer')"]
    POOL --> W1["Worker Thread 1: PyTorch MPS Path"]
    POOL --> W2["Worker Thread 2: CPU OpenCV/SciKit Path"]

    subgraph GPUPath["Apple Silicon MPS Accelerator"]
        W1 --> T1["BGR->RGB + Zero-PIL NCHW Float32 Upload"]
        T1 --> T2["Mean/Std Normalize on MPS"]
        T2 --> T3["CSRNetB Forward Pass (torch.inference_mode)"]
        T3 --> T4["Sum Density Map -> Scalar Crowd Count"]
    end

    subgraph CPUPath["CPU Execution Path"]
        W2 --> C1["cv2.cvtColor BGR->GRAY"]
        C1 --> C2["Farneback Dense Optical Flow"]
        C2 --> C3["Magnitude, Accel, Divergence, Entropy, SSIM, 4x4 Diagnostics"]
    end

    T4 --> JOIN["Synchronize Futures in process_frame()"]
    C3 --> JOIN
    JOIN --> CPUPOST["CPU Fast Path: NumPy StandardScaler + RiskLSTM (1,16,8) + OpenCV Annotate + JPEG Encode"]
```

#### Diagram 7: Risk Alert Generation and Transition Logging

```mermaid
flowchart TD
    SC["LSTM Risk Probability p = softmax(logits)[1]"] --> MODE{"Alert Policy Mode?"}

    MODE -->|"Original Raw"| RAWCMP{"p >= threshold (Default 0.50)?"}
    RAWCMP -->|"Yes"| ST_RISK["Effective Status = RISK"]
    RAWCMP -->|"No"| ST_NORM["Effective Status = NORMAL"]

    MODE -->|"Confirmed Alert"| CONF{"State Machine: AlertConfirmationPolicy"}
    CONF -->|"p >= entry_threshold (0.67)"| MON["Enter/Stay MONITORING -> Accumulate sustained duration"]
    MON --> DUR{"Sustained >= confirm_duration_sec (Default 0.75s)?"}
    DUR -->|"Yes"| ST_RISK
    DUR -->|"No"| ST_MON["Effective Status = MONITORING (No Alert Triggered)"]
    CONF -->|"p <= exit_threshold (0.45) for >= recovery_duration_sec (1.00s)"| ST_NORM

    ST_RISK --> TRANS{"session._prev_status != 'RISK'?"}
    ST_NORM --> UPD["session._prev_status = Effective Status"]
    ST_MON --> UPD
    TRANS -->|"Yes (Rising Edge Transition)"| LOG["Prepend Event to _alerts (Max 100): time, frame, video_s, score%, count, motion"]
    TRANS -->|"No (Sustained RISK Frame)"| SUP["Suppress Duplicate Alert Row"]
    LOG --> UPD
    SUP --> UPD
```

---

## 3. Integrated Machine Learning Inference

### 3.1 Active Model Bundle Configuration (`partA` vs. `partB`)

Model loading is centralized in [`load_model_bundle()`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/models.py#L170-L271) and invoked once at FastAPI startup in [`backend/main.py`](file:///Users/shreyaskadlimatti/Downloads/final-project/backend/main.py#L24-L28). The active variant is governed by the environment variable `CROWDRISK_VARIANT`, which **defaults to `"partA"`**:

| Variant Selector | Status in Backend | CSRNet Checkpoint (`device`) | StandardScaler Artifact | RiskLSTM Checkpoint (`cpu`, `epoch`) | Historical Alignment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`"partA"` (Default)** | Active default (`os.environ.get("CROWDRISK_VARIANT", "partA")`) | `checkpoints/partA/best_csrnet_A_mae.pth` (MPS / CUDA / CPU) | `outputs/umn_risk/normalized/scaler_A.pkl` (`train_ratio` / UMN train fit) | `outputs/umn_risk/lstm/best_lstm_model.pth` (Epoch **10**, Validation F1 **0.9512**) | Directly matches the historical `partA` UMN & Mall offline evaluation suite |
| `"partB"` (Optional) | Runtime-selectable (`CROWDRISK_VARIANT=partB`) | `checkpoints/partB/best_csrnet_b_mae.pth` (MPS / CUDA / CPU) | `outputs/umn_risk/normalized/scaler_B.pkl` (Matched Part B train fit) | `outputs/umn_risk/lstm_partB/best_lstm_model_partB.pth` (Epoch **17**, Validation F1 **0.8876**) | Matched `partB` pipeline retrained specifically on CSRNet-B features; evaluates distinctly from Part A |

**Architecture Fidelity Verification:** Inspection of [`CSRNetB`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/models.py#L42-L71) confirms VGG-16-derived frontend layers (`[64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]`, `batch_norm=False`), dilated backend layers (`[512, 512, 512, 256, 128, 64]`, `dilation_rate=2`), and a `1x1` Conv2d density regressor (`64 -> 1`). Both `checkpoints/partA/best_csrnet_A_mae.pth` and `checkpoints/partB/best_csrnet_b_mae.pth` share this exact `CSRNetB` tensor topology. In early prototyping, evaluating Part B weights directly with a Part A scaler/LSTM caused domain mismatch; the finalized codebase eliminates that risk by coupling each variant in `load_model_bundle()` strictly to its own matched scaler (`scaler_A.pkl` or `scaler_B.pkl`) and LSTM checkpoint, and historical Part A metrics are never claimed to independently validate Part B.

### 3.2 Spatial Density, Dense Motion, and Feature Fusion

For each frame entering [`CrowdRiskEngine.process_frame()`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/inference.py#L192-L392):

1. **CSRNet Density Map & Crowd Count:** The resized RGB frame tensor is standardized using ImageNet constants (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`). `CSRNetB` outputs a single-channel density map whose global sum (`float(density_out.squeeze().detach().cpu().sum().item())`) yields the continuous scalar `count`. Differential count `delta_count` equals `count - previous_count` (`0.0` on frame 0 or post-boundary reset). When `csrnet_interval > 1` (`Fast Demo`), intermediate frames reuse `self._previous_count` with `delta_count = 0.0`.
2. **Farneback Dense Optical Flow & SSIM:** Computed via [`compute_optical_flow_features()`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/features.py#L121-L183) with exact parameters matching offline extraction:
   - `PYRAMID_SCALE = 0.5`, `LEVELS = 3`, `WINDOW_SIZE = 15`, `ITERATIONS = 3`, `POLY_N = 5`, `POLY_SIGMA = 1.2`, `FLAGS = 0`
   - `MOTION_THRESHOLD = 1.0` pixel/frame, `ENTROPY_BINS = 32`
   - `mean_magnitude`: spatial mean of polar flow magnitude $r = \sqrt{u^2 + v^2}$.
   - `motion_ratio`: fraction of pixels with $r > 1.0$.
   - `mean_acceleration`: mean magnitude of frame-to-frame flow vector difference `current_flow - previous_flow` (`0.0` on first frame).
   - `mean_divergence`: mean absolute Sobel approximation $|\partial u / \partial x + \partial v / \partial y|$ using `cv2.Sobel(..., ksize=3)`.
   - `scene_change`: structural dissimilarity $1.0 - \text{SSIM}(I_{t-1}^{\text{gray}}, I_t^{\text{gray}})$ via `skimage.metrics.structural_similarity(..., data_range=255)`.
   - `motion_entropy`: base-2 Shannon entropy over a 32-bin histogram of finite flow magnitudes over $(0, \max(r)]$.
3. **Read-Only Spatial Diagnostics (Not Fed to LSTM):** Computed alongside flow statistics cleanly for dashboard inspection without altering the trained 8-feature LSTM interface:
   - `spatial_coverage`: fraction of cells in a $4 \times 4$ frame grid whose cell mean flow magnitude exceeds `0.25`.
   - `active_region_fraction`: fraction of $4 \times 4$ grid cells with active pixel ratio (`> 1.0`) exceeding `0.02`.
   - `direction_consistency`: circular resultant length $\sqrt{\overline{\cos \theta}^2 + \overline{\sin \theta}^2}$ across pixels with magnitude `> 0.5`.
   - `relative_motion_spike`: ratio of current `mean_magnitude` to median magnitude over the preceding up-to-30 frames (`_mag_history`, `1.0` initially).

4. **Exact 8-Feature Ordering (`FEATURE_COLUMNS` in [`crowdrisk/features.py`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/features.py#L13-L22)):**
   1. `count`
   2. `delta_count`
   3. `mean_magnitude`
   4. `motion_ratio`
   5. `mean_acceleration`
   6. `mean_divergence`
   7. `scene_change`
   8. `motion_entropy`

### 3.3 Normalization, Rolling Windowing, and RiskLSTM Classification

- **Normalization:** Using `scaler_mean` and `scaler_scale` extracted once from the fitted scikit-learn `StandardScaler` at startup, each 8-element `float32` vector is standardized via `(raw_vec - scaler_mean) / scaler_scale`.
- **Temporal Windowing (`WINDOW_SIZE = 16`, `WINDOW_STRIDE = 4`):** Normalized vectors are pushed into a bounded `deque(maxlen=16)`. On frames `1–15` (or the first 15 frames following a UMN sequence boundary reset), `buffer_len < 16`, so status remains **`INITIALIZING`** and `risk_score` is `None`.
- **LSTM Architecture ([`RiskLSTM`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/models.py#L74-L93)):** `nn.LSTM(input_size=8, hidden_size=32, num_layers=1, batch_first=True)` followed by `Dropout(0.20)`, `Linear(32 -> 16)`, `ReLU`, `Dropout(0.10)`, and `Linear(16 -> 2)`.
- **Stride Evaluation & Softmax Thresholding:** Once the 16-frame buffer is full, `RiskLSTM` runs on CPU immediately on frame 16 and subsequently every `WINDOW_STRIDE = 4` frames (`is_new_lstm_eval=True`), computing `risk_score = softmax(logits, dim=1)[0, 1]`. Intermediate frames between stride ticks carry forward `_latest_risk_score` while `raw_status` and `confirmed_status` continuously respond to real-time threshold slider adjustments (`threshold`, default `0.50`, validation best-F1 preset `0.67`).

### 3.4 Initialization, Boundary Guards, and One-Time Model Reuse

Models, weights, UMN sequence tables (`outputs/umn_risk/labels/umn_sequence_info.csv`), and scaler parameters load **exactly once** during FastAPI `lifespan` startup and reside inside a singleton `ModelBundle` attached to `app.state`. Re-starting, stopping, or switching input videos creates or resets only the lightweight `CrowdRiskEngine` session state—never reloading weights from disk. When `use_umn_boundaries` is enabled (`ON` by default for Bundled UMN), crossing any frame boundary among UMN Sequences 1–11 triggers `_reset_segment_state()`, flushing the 16-frame buffer, `_previous_gray`, `_previous_flow`, `_previous_count`, `_mag_history`, and `AlertConfirmationPolicy` to prevent artificial `delta_count` or optical-flow spikes across hard video cuts.

---

## 4. Complete Dashboard Visual Element Audit

This audit documents every interactive and visual component observed in the running React dashboard (`http://127.0.0.1:5173`) and verified against `frontend/src/App.jsx`, `SidebarControls.jsx`, `VideoMonitor.jsx`, `MetricCards.jsx`, and `AnalyticsPanel.jsx`.

### 4.1 Header and System Status

Located across the top bar (`.app-header` in [`App.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/App.jsx#L196-L227)):

- **Application Title & Subtitle:** Displays `"CrowdRisk AI — Intelligent Crowd Monitoring System"` alongside subtitle `"CSRNet (partA) + Farneback Optical Flow + RiskLSTM"` dynamically reflecting `metrics.csrnet_variant`.
- **Hardware Device Pill:** Displays `Device: Apple Silicon MPS` (from `metrics.device`, fallback `Detecting...`), confirming whether PyTorch GPU acceleration is active.
- **Model Readiness Pill:** Displays `Models: partA + LSTM Ready` (when `health.models_loaded` is true) or `Models: Loading`, confirming both spatial and temporal checkpoints are memory-resident.
- **Connection Status Pill:** Shows live WebSocket connectivity (`LIVE` / `IDLE` during connected idle vs `OFFLINE` on disconnect) with a colored `Activity` icon dot (`status-dot ok` or `err`).
- **Global Worker / Classification Badge:** Right-most status pill showing effective classification (`STANDBY`, `INITIALIZING`, `NORMAL`, `MONITORING`, or `RISK`), dynamically color-coded in slate, amber, emerald green, or crimson red.

**Complete Implemented State Taxonomy:**

| State Layer | State Name | Trigger / Backend Source | Visual Presentation |
| :--- | :--- | :--- | :--- |
| **Worker Lifecycle (`metrics.state`)** | `IDLE` | Initial startup or after `POST /api/reset` | Standby video placeholder; Start enabled |
| | `RUNNING` | Active worker loop after `POST /api/start` | Live MJPEG stream; Stop enabled; Restart label |
| | `STOPPED` | User clicked Stop (`_stop_event` joined) | Freezes last state cleanly; Start resumes from selected source |
| | `COMPLETED` | Natural EOF of uploaded/UMN video | Blue/slate completion banner with source filename |
| | `ERROR` | Missing webcam, corrupt video, or runtime exception | Red error banner displaying exact `error_message` |
| **Inference Status (`metrics.status`)** | `STANDBY` | Before frame 1 arrives (`latest_result is None`) | Header badge & Classification card show `STANDBY` |
| | `INITIALIZING` | Buffer filling frames `1–15` (`buffer_len < 16`) | Amber HUD (`INITIALIZING (k/16)`); Risk Score shows `Init (k/16)` |
| | `NORMAL` | `risk_score < threshold` (or recovered in Confirmed mode) | Emerald green HUD, border, badge, and card text |
| | `MONITORING` | Confirmed Alert mode only: score `≥ entry` for `< confirm_duration_sec` | Amber card/border while awaiting temporal confirmation |
| | `RISK` | Raw score `≥ threshold`, or sustained `≥ confirm_duration_sec` | Crimson red HUD, border, bottom warning banner, badge |

### 4.2 Input Source Selection

Implemented in [`SidebarControls.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/SidebarControls.jsx#L59-L162) (`INPUT SOURCE` segmented control):

- **Upload (`upload`):** Opens a drag-and-drop / click zone accepting `.mp4`, `.avi`, and `.mov` files. Triggers `POST /api/upload`, probes total frames, resolution (`W×H`), and FPS via `cv2.VideoCapture`, and displays filename plus probed metadata beneath the dropzone. Includes checkbox `"Auto-detect UMN sequence boundaries"` (`useUmnBoundaries`) for concatenated UMN uploads.
- **UMN (`bundled_umn`):** Disabled cleanly if `datasets/UMN/Crowd-Activity-All.avi` is absent; when available, exposes a **UMN SEQUENCE** `<select>` menu listing Sequences `01–11` with scene (`Lawn`, `Indoor`, `Plaza`) and exact frame spans (`0–624` through `6932–7738`), defaulting to `Seq 09 — Plaza (frames 5597–6254)` so demonstrations quickly showcase both normal walking and evacuation dispersal. Clicking UMN auto-enables `useUmnBoundaries = true`.
- **Webcam (`webcam`):** Exposes numeric **Camera Index** input (`min=0`, `max=10`, `step=1`, default `0` with hint `"Default laptop webcam is index 0"`). Invalid or inaccessible indices return a graceful `ERROR` state rather than crashing the backend.
- **Input Switching:** Switching source tabs updates pending source configuration; active playback continues unaffected until `Start Inference` / `Restart` or `Reset Session` is pressed.

### 4.3 Session Controls

Three action buttons directly below source configuration ([`SidebarControls.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/SidebarControls.jsx#L164-L185)):

- **Start Inference / Restart (`btn-primary`):** Disabled while an upload is in progress or if `upload` mode has no staged file. Sends `POST /api/start` with active source parameters and all speed/threshold settings, increments `streamKey` to cleanly mount a fresh MJPEG connection, and begins background inference. Dynamically relabels to **Restart** while `isRunning` is true.
- **Stop (`btn-danger`):** Active only while `RUNNING`. Calls `POST /api/stop`, halting the OpenCV capture loop and setting worker state to `STOPPED` while retaining visible metrics, charts, and alert logs for inspection.
- **Reset Session (`btn-secondary`):** Calls `POST /api/reset`, stopping any worker, purging staged temp upload files on disk, clearing `history` (`360`) and `alerts` (`100`), resetting `streamKey` to `0`, and returning all cards and the video panel to `STANDBY` / `IDLE`.

### 4.4 Operating Modes (`Original UMN` vs. `Fast Demo`)

Implemented under **OPERATING MODE** ([`SidebarControls.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/SidebarControls.jsx#L230-L257); handlers in [`App.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/App.jsx#L114-L133)):

- **Original UMN (`original`, default):** Automatically enforces **exact feature parity** with the evaluated offline benchmark: `csrnet_interval = 1` (CSRNet runs on every single frame), `max_inference_width = 320px`, `frame_stride = 1`, `target_fps = null` (uncapped), `window = 16`, `stride = 4`. Displays helper caption: `"Original UMN Pipeline: CSRNet every frame, 320px width, step 1, window 16, stride 4."`
- **Fast Demo (`fast_demo`):** Performance-oriented interactive demonstration preset setting `csrnet_interval = 2` (reusing the most recent CSRNet count on alternate frames while continuing 100% continuous Farneback flow/SSIM computation) and `max_inference_width = 320px`. Displays a highlighted amber disclaimer box warning that count reuse alters feature sampling and is **not identical to evaluated UMN accuracy**. Selecting `CSRNet Interval > 1` manually also promotes `performanceMode` to `fast_demo`.

### 4.5 Advanced Settings and Alert Policy Controls

Every real-time tunable control pushes live updates via `POST /api/settings` without restarting video playback ([`SidebarControls.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/SidebarControls.jsx#L187-L361)):

| Control Label | UI Type & Presets | Default | Supported Range / Options | Technical Effect & Practical Benefit |
| :--- | :--- | :--- | :--- | :--- |
| **Alert Policy** | 2-button toggle (`Original Raw` / `Confirmed Alert`) | `Original Raw` (`raw`) | `raw` vs `confirmed` | `Raw` sets `RISK` immediately when $P(\text{RISK}) \ge \text{thr}$; `Confirmed Alert` activates hysteresis (`exit ≤ 0.45`, recovery `1.00s`) and auto-bumps threshold from `0.50` to `0.67` if still at default |
| **Confirmation Duration** *(Confirmed mode only)* | Range slider (`step 0.25s`) | `0.75 s` | `0.25 s – 2.00 s` (API `0.0 – 5.0 s`) | Sustained duration $P(\text{RISK}) \ge \text{thr}$ required to promote `MONITORING` to `RISK`, curbing transient single-spike false positives |
| **RISK Threshold** | Slider + `Default (0.50)` / `Val Best-F1 (0.67)` presets | `0.50` | `0.10 – 0.95` (step `0.01`; API `0.05 – 0.95`) | Softmax decision cutoff separating `NORMAL` from `RISK`; `0.67` reflects optimal validation F1 (`0.9686`) |
| **Inference Resolution** | Dropdown (`<select>`) | `320px` | `320px` (UMN Native/Fastest), `480px` (Balanced), `0` (Original Full) | Caps frame width before CSRNet & Farneback flow; smaller resolution yields super-linear MPS/CPU speedup |
| **CSRNet Interval** | Range slider (`step 1`) | `Every 1f` | `1 – 4` frames | Runs heavy CSRNet once every $k$ frames; $k=2$ roughly halves spatial CNN compute |
| **Target Processing FPS** | Range slider (`step 1`) | `Uncapped` (`0`) | `0` (Uncapped) or `1 – 30 FPS` (API `1 – 60`) | Inserts cooperative worker sleep to match desired playback pace (e.g., 24 or 30 FPS) or reduce CPU/GPU load |
| **Uploaded Video Frame Step** | Range slider (`step 1`) | `1x` | `1x – 10x` | Skips `frame_stride - 1` source frames using fast `cap.grab()` without decoding pixels (applies to video files only, not webcam) |

### 4.6 Central Video Monitoring Panel

Implemented in [`VideoMonitor.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/VideoMonitor.jsx#L15-L77):

- **Video Display Stage (`.video-stage`):** When `streamKey > 0` and `state !== 'IDLE'`, mounts `<MjpegStreamImage streamKey={streamKey} />` rendering `/api/video-stream?run=${streamKey}` (`width: 100%`, `object-fit: contain`). When idle, displays the **Monitoring Feed Ready** card with camera icon and usage instructions. *(Audit detail: placeholder copy in `VideoMonitor.jsx` line 45 textually mentions "CSRNet-B" whereas the live backend default loaded model badge accurately displays `partA`.)*
- **Metadata Bar (`.video-meta-bar`):** Two-column status footer below the canvas showing:
  - Left: `<source_label> • Frame #<frameIndex> • UMN Seq <sequenceId> • Boundary Guard ON` (when active).
  - Right: `Infer <W>×<H> • Backend <processingFps> FPS • Stream <deliveryFps> FPS`.
- **Progress Indicator (`.progress-track`):** Shown whenever `total_frames` is finite (uploaded videos and UMN replay), displaying a percentage bar (`((frameIndex + 1) / totalFrames) * 100`) and caption `Video progress: frame X / Y (P%)`. Automatically hidden in live webcam mode where stream length is unbounded.

### 4.7 Video Annotations and Visual Indicators

Rendered server-side onto a display canvas (`min_display_h = 480`, `max_display_w = 720`) by [`annotate_frame_canvas()`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/annotator.py#L36-L195) **strictly post-inference** (so HUD text never contaminates CSRNet or optical flow pixels):

- **Status-Colored Frame Border:** Thick proportional frame outline (`4+ px` scaling with canvas dimensions): **Amber** `(40, 185, 255 BGR)` for `INITIALIZING` or `MONITORING`, **Green** `(95, 215, 70 BGR)` for `NORMAL`, and **Red** `(55, 55, 245 BGR)` for `RISK`.
- **Translucent Top-Left HUD Card (alpha `0.78` on `#10141C`):**
  - Header: `CROWDRISK AI`
  - `Crowd Count: <int(round(crowd_count))>`
  - `Status: INITIALIZING (k/16)` during warmup, `Status: NORMAL` / `Status: RISK` in Raw mode, or `Alert: <effective> (Raw: <raw>)` in Confirmed Alert mode.
  - `Model Risk Score: <xx.x%>` (omitted cleanly during `INITIALIZING`).
  - `Processing FPS: <xx.x>`
- **Full-Width Bottom Warning Banner:** Rendered only when effective `status === "RISK"`, displaying centered white text `"WARNING: ABNORMAL CROWD MOVEMENT DETECTED"` over semi-opaque red (`alpha 0.85`).
- **Why Aggregate Density Estimation Rather Than Bounding Boxes:** Dense or low-resolution surveillance scenes (such as `320×240` UMN footage or packed plazas) exhibit heavy person-to-person occlusion where bounding-box object detectors suffer severe missed detections. Spatial density regression via `CSRNet` estimates aggregate pixel-level crowd mass (`crowd_count`), matching the exact scalar input required by `RiskLSTM`.

### 4.8 Live Metric Cards and Spatial Diagnostics

Six stacked cards in [`MetricCards.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/MetricCards.jsx#L1-L101), updated at `~8 Hz` via WebSocket:

1. **ESTIMATED CROWD COUNT:** Displays `crowd_count.toFixed(1)` and subtitle `CSRNet (<variant>) density sum`. Strictly represents an estimated spatial density integral ($\sum_{h,w} \hat{D}_{h,w}$), **not** an exact ground-truth headcount.
2. **CLASSIFICATION:** Shows `NORMAL`, `RISK`, `MONITORING`, `INITIALIZING`, or `STANDBY` (with `Confirmed (Raw: ...)` dual display in Confirmed Alert mode) and active mode/threshold subtitle (`Threshold ≥ X.XX`).
3. **MODEL RISK SCORE (RAW):** Displays `(risk_score * 100).toFixed(1)%`, or `Init (k/16)` during initialization, over `LSTM softmax score (16-frame window)`. Represents uncalibrated binary class probability $P(\text{class}=1 \mid X_{t-15:t})$ on the model's training distribution—**not** a calibrated probability of a real-world emergency.
4. **MEAN MOTION MAGNITUDE:** Displays `mean_magnitude.toFixed(3)` in pixels/frame, with dynamic subtitle showing diagnostic read-only indicators: `Grid cov XX% • Dir coh X.XX • Spike X.Xx`.
5. **PROCESSING / STREAM FPS:** Primary value shows backend inference throughput (`processing_fps.toFixed(1) fps`); subtitle shows HTTP stream push rate (`MJPEG delivery: X.X fps`).
6. **ELAPSED / FRAME / VIDEO TS:** Single compact line `<elapsed_sec>s | #<frame_index> | <video_timestamp_sec>s` tracking wall-clock session time, zero-based source frame number, and media timestamp.

### 4.9 Temporal Analytics and Live Charts

Implemented in [`AnalyticsPanel.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/AnalyticsPanel.jsx#L12-L73) using three side-by-side **Recharts** `<LineChart>` panels (`height: 185px`, `isAnimationActive={false}`, bounded rolling buffer `HISTORY_MAXLEN = 360` points pushed once per `1.0 s` or on worker state change):

- **Chart 1 — Estimated Crowd Count vs Frame:** X-axis `frame` index, Y-axis auto-scaled estimated count (cyan `#38bdf8`). Visualizes entry/exit crowd density fluctuations over recent frames.
- **Chart 2 — Model Risk Score (%) vs Frame:** X-axis `frame` index, Y-axis fixed `[0, 100]` `%` (coral `#f87171`). Shows flat baseline risk during normal motion and rapid step-like escalation to `>90–100%` during abnormal crowd scattering.
- **Chart 3 — Mean Motion Magnitude vs Frame:** X-axis `frame` index, Y-axis auto-scaled optical flow magnitude in pixels/frame (emerald `#34d399`). Highlights abrupt acceleration spikes (`0.18 -> 0.85+ px/frame` observed in UMN Seq 9 scatter).

### 4.10 Transition-Triggered Risk Alert History

Implemented in [`crowdrisk/worker.py`](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/worker.py#L501-L518) and rendered below the charts in [`AnalyticsPanel.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/AnalyticsPanel.jsx#L75-L114):

- **Transition-Triggered Edge Detection:** An alert record is prepended to `session._alerts` **only on a rising-edge status transition** (`result.status == "RISK" and self._prev_status != "RISK"`), preventing continuous `RISK` plateaus from flooding the log with duplicate frame rows.
- **Recorded Columns:** `Alert Time` (wall-clock `HH:MM:SS`), `Frame` (`#<frame_index>`), `Video Time` (`<video_time_s>`), `Risk Score` (`<risk_score_pct>%`), `Crowd Count`, and `Motion Mag`, capped at `ALERT_MAXLEN = 100` most recent episodes.
- **Distinction vs. Alert Confirmation:** Transition-triggered deduplication is distinct from temporal confirmation (`AlertConfirmationPolicy`). Deduplication simply logs one table entry per `-> RISK` episode; temporal confirmation delays *entering* `RISK` until `threshold` is held for `confirm_duration_sec`.
- **Observed WebSocket Telemetry Nuance:** Code verification of `worker.py` line 572 reveals `InferenceSession.snapshot(include_history=False)` passes `alerts=[]`, and `useCrowdRiskSocket.js` spreads `...rest` directly into `metrics` on every `0.125 s` tick. Consequently, while `_alerts` populates correctly on rising-edge `RISK` transitions (and appears in `1 Hz` `include_history=True` sync pushes and `POST /api/stop` / `GET /api/status`), intermediate `0.125 s` ticks overwrite `metrics.alerts` with `[]` between `1 Hz` refreshes (visible in capture `paper-audit-assets/ui_analytics_and_alerts_bottom.png`). Documented faithfully without modifying codebase state.

### 4.11 Dashboard Footer and Offline Evaluation Provenance

The bottom bar (`.app-footer` in [`App.jsx`](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/App.jsx#L327-L334)) renders two static research notices:

- **Left (Operational Disclaimer):** `"Research prototype for crowd activity monitoring. Model predictions are not verified emergency warnings."`
- **Right (Offline Provenance Banner):** `"UMN Offline Test (Part A, thr 0.50): Acc 83.05% | Recall 100% | Prec 46.06% | ROC-AUC 0.9895 (89 FP)"` — explicitly traceable to `outputs/umn_risk/lstm/test_metrics.json` (Epoch 10 Part A `RiskLSTM` evaluated on untouched UMN Test Sequences 9–11, 525 windows).

---

## 5. Frontend Implementation (`frontend/`)

Verified package versions from `frontend/package.json` and source tree `frontend/src/`:

- **Core Stack:** `react` `^18.3.1`, `react-dom` `^18.3.1`, `vite` `^6.2.0` (`@vitejs/plugin-react` `^4.3.4`), `recharts` `^2.15.1`, `lucide-react` `^0.475.0`.
- **Styling & Responsive Layout (`frontend/src/styles/dashboard.css`):** Custom dark-theme CSS grid (`#0b1120` canvas, `#111827` cards, `#1e293b` hairline borders) structuring a fixed-width control sidebar (`SidebarControls`) beside a fluid monitoring main area (`VideoMonitor` + `MetricCards` stack + 3-column `AnalyticsPanel`). Media queries collapse cleanly on narrower viewports without external CSS framework bloat.
- **Component Modularity & Render Isolation:**
  - `App.jsx`: Owns user control state, debounced/direct `POST /api/upload | /start | /stop | /reset | /settings` REST dispatch, initial `/api/status` bootstrap, and `streamKey` lifecycle.
  - `useCrowdRiskSocket.js`: Custom React hook managing auto-reconnecting `WebSocket` (`/ws/metrics`, `1000 ms` backoff), separating scalar `metrics` updates (`~8 Hz`) from `history` array updates (`1 Hz`).
  - `VideoMonitor.jsx`: Wraps `MjpegStreamImage` in `React.memo` keyed strictly by `streamKey`—guaranteeing **8 Hz telemetry updates never unmount, reload, or flicker the MJPEG `<img>` connection**.
  - `MetricCards.jsx` & `AnalyticsPanel.jsx`: Both wrapped in `React.memo`, with Recharts `isAnimationActive={false}` so SVG polylines update cleanly without CPU-expensive animation interpolation loops.

---

## 6. Backend Implementation (`backend/` & `crowdrisk/`)

- **Startup & Shutdown (`backend/main.py`):** Uses FastAPI `@asynccontextmanager` `lifespan` to load the singleton `ModelBundle` (`CROWDRISK_VARIANT` default `"partA"`), instantiate `InferenceSession(bundle, compute_rgb=False)`, and allocate `DeliveryRateTracker(maxlen=20)` before mounting `/api/*` and `/ws/metrics` plus optional static serving of `frontend/dist` when built. On shutdown, `session.stop()` cleanly terminates active threads, releases OpenCV captures, shuts down the thread pool, and removes temporary upload files.
- **Thread-Safe Shared State (`crowdrisk/worker.py`):** Background OpenCV capture threads (`CrowdRisk-VideoWorker` or `CrowdRisk-WebcamWorker`) run independently of asyncio request handlers, synchronized via a `threading.Lock` and `threading.Condition` (`_frame_cond`). When a new JPEG frame finishes encoding, `_frame_seq` increments and `_frame_cond.notify_all()` wakes any awaiting MJPEG coroutine immediately.
- **Upload Validation & Cleanup (`backend/api.py`):** Accepts `.mp4`, `.avi`, `.mov` extensions, writes streams to `tempfile.NamedTemporaryFile(prefix="crowdrisk_api_")`, validates decodability with a preliminary `cv2.VideoCapture` probe frame read, and atomically deletes stale staged files on replacement or `reset`.

### Complete Implemented Endpoint Specification

| Endpoint | Protocol / Method | Purpose | Input Parameters / Body | Response Payload | Associated UI Control |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `/api/health` | `GET` (HTTP) | Liveness, model readiness, and hardware check | None | `{status, models_loaded, device, lstm_device, csrnet_variant, csrnet_checkpoint, lstm_checkpoint, scaler, lstm_epoch, bundled_umn_available}` | Header device & model badges |
| `/api/status` | `GET` (HTTP) | Full initial/snapshot state plus UMN sequence index | None | Full telemetry state + `history`, `alerts`, `umn_sequences[]`, `bundled_umn_available` | Initial dashboard mount & UMN sequence dropdown |
| `/api/upload` | `POST` (Multipart HTTP) | Stage & validate `.mp4/.avi/.mov` file on disk | `file: UploadFile` | `{filename, size_bytes, total_frames, source_fps, resolution}` or HTTP `400` | Upload drag-and-drop box |
| `/api/start` | `POST` (JSON HTTP) | Start or restart video/UMN/webcam worker | `StartRequest`: `source_mode`, `camera_index` (`0–10`), `umn_sequence_id` (`1–11`), `use_umn_boundaries`, `performance_mode`, `threshold` (`0.05–0.95`), `target_fps`, `frame_stride` (`1–10`), `max_inference_width` (`160–1920`), `csrnet_interval` (`1–4`), `alert_mode`, `confirm_duration_sec` | Serialized status snapshot (`state="RUNNING"`) | `Start Inference` / `Restart` button |
| `/api/stop` | `POST` (HTTP) | Halt background worker keeping metrics/charts | None | Full snapshot (`state="STOPPED"`, `history`, `alerts`) | `Stop` button |
| `/api/reset` | `POST` (HTTP) | Stop worker, purge temp files, clear logs/charts | None | Clean snapshot (`state="IDLE"`, empty history/alerts) | `Reset Session` button |
| `/api/settings` | `POST` (JSON HTTP) | Hot-update threshold, policy, resolution, interval, FPS | Partial `SettingsRequest` (`threshold`, `alert_mode`, `confirm_duration_sec`, `target_fps`, `frame_stride`, `max_inference_width`, `csrnet_interval`, `performance_mode`) | Updated serialized status snapshot | All sidebar sliders, toggles & presets |
| `/api/video-stream` | `GET` (Streaming HTTP) | Continuous multipart JPEG video feed | Query `run` cache-buster (`streamKey`) | `multipart/x-mixed-replace; boundary=frame` JPEG stream (`Cache-Control: no-store`) | Central `VideoMonitor` `<img src=...>` |
| `/ws/metrics` | `WebSocket` (`WS`) | Asynchronous live metrics, alerts & chart arrays | Bidirectional socket connect (push loop `0.125 s`) | JSON payload (`~8 Hz` scalar updates; `history` attached every `1.0 s` or state transition) | Header badges, `MetricCards`, `AnalyticsPanel` |

---

## 7. Real-Time Video Streaming and Telemetry Architecture

### 7.1 Decoupled Dual-Channel Transport

1. **Multipart MJPEG Video Channel (`/api/video-stream`):** Driven by [`mjpeg_async_generator()`](file:///Users/shreyaskadlimatti/Downloads/final-project/backend/streaming.py#L29-L72), the generator waits on `session.wait_for_frame(last_seq, timeout=0.5)` via `asyncio.to_thread` (preventing blocking the Uvicorn event loop). Upon receiving a newer `frame_seq` JPEG buffer, it emits a MIME boundary frame (`--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ...\r\n\r\n`).
2. **Latest-Frame Buffering & Slow Client Backpressure:** The worker overwrites a single `latest_result` slot rather than queuing unbounded frames. If a display client or network link slows down below backend inference speed, `wait_for_frame(last_seq)` automatically jumps to the newest `frame_seq` on the next wakeup, bounding memory strictly to one frame and guaranteeing near-zero visual lag.
3. **Persistent Image Rendering + Independent WebSocket:** The browser renders MJPEG natively in a persistent `<img src="/api/video-stream?run=...">` element while `/ws/metrics` pushes JSON telemetry independently (`0.125 s` loop, with heavy `history` arrays throttled to `1.0 s`). Neither channel blocks the other.

### 7.2 Rigorous Frame-Rate Metric Distinctions

In academic and engineering reporting, five distinct temporal rates must never be conflated:

| Rate Metric | Definition in CrowdRisk AI | Typical Observed Range (UMN Seq 9, M2) |
| :--- | :--- | :--- |
| **Input Video FPS (`source_fps`)** | Encoded frame rate stored in container header (`CAP_PROP_FPS`) or webcam sensor rate | `30.0 FPS` (`Crowd-Activity-All.avi`) |
| **Processing FPS (`processing_fps`)** | Rolling 15-frame reciprocal mean duration of `engine.process_frame()` inside worker | `23.1 – 24.31 FPS` (`Original UMN`), `35.6 FPS` (`Fast Demo`) |
| **Stream Delivery FPS (`delivery_fps`)** | Rate at which `mjpeg_async_generator()` yields distinct JPEG frames into HTTP socket (`DeliveryRateTracker`) | `22.8 – 23.9 FPS` (`Original UMN`), `34.8 FPS` (`Fast Demo`) |
| **Browser-Rendered FPS** | Actual composite paint frequency inside the user's browser window | Governed by MJPEG client receipt (~`23.7 FPS` measured at client); browser GPU paint rate not separately instrumented |
| **Telemetry Update Frequency** | Rate at which `/ws/metrics` delivers JSON packets to React state | **`8.0 Hz`** scalar metrics (`0.125 s` sleep); **`1.0 Hz`** chart history snapshots |

---

## 8. Hardware Acceleration and Performance Optimizations

Every optimization implemented in the final codebase preserves identical mathematical feature definitions (`Part A` / `Part B` weights, Farneback parameters, `StandardScaler` constants, `WINDOW_SIZE=16`, `WINDOW_STRIDE=4`) while eliminating redundant CPU/GPU stalls:

| Optimization | Module / Line | Technical Principle & Methodology | Computational Benefit & Measured Gain |
| :--- | :--- | :--- | :--- |
| **PyTorch Apple Silicon MPS (`CSRNetB`)** | `crowdrisk/models.py` (`select_device`) | Offloads VGG-16 + dilated convolutions of `CSRNetB` onto Mac M2 Metal GPU (`mps`) under `torch.inference_mode()` | Achieves `37.08 ms` median per `320×240` frame vs ~`5.1×` slower CPU execution (e.g., `845.4 ms -> 165.4 ms` @ `480×270`) |
| **CPU-Pinned `RiskLSTM`** | `crowdrisk/models.py:213` | Runs tiny `(1, 16, 8)` single-layer LSTM + MLP directly on CPU rather than dispatching GPU Metal kernels | **`78.50%` latency reduction (`4.65×` faster):** **`0.1987 ms` CPU** vs **`0.9243 ms` MPS** (max output diff `< 3e-7`) |
| **Concurrent Spatial + Flow Pool** | `crowdrisk/inference.py` (`CR-Infer`) | Submits `CSRNetB` (`MPS`) and `compute_optical_flow_features` (`CPU`) simultaneously via `ThreadPoolExecutor(max_workers=2)` | Hides `10.43 ms` CPU optical-flow+SSIM inside `37.08 ms` MPS window: **`38.34 ms` vs `48.56 ms` sequential (`21.06%` reduction)** |
| **Zero-PIL Direct Tensor Prep** | `crowdrisk/inference.py:175` | Replaces PIL `Image.fromarray` + torchvision transform allocation with direct `torch.from_numpy(rgb).to(device).permute(2,0,1).div_(255).sub_(mean).div_(std)` | Keeps full preprocess + GPU upload under **`0.97 ms`** median at `320×240` |
| **Vectorized NumPy Scaling** | `crowdrisk/inference.py` | Pre-caches `scaler_mean` & `scaler_scale` at boot and computes `(x - mean) / scale` in pure NumPy instead of instantiating per-frame Pandas DataFrames | Sub-microsecond overhead: **`0.0035 ms` (`3.5 µs`)** median vs ~`0.74 ms` DataFrame path |
| **Zero-Copy Display / `compute_rgb=False`** | `backend/main.py:26`, `annotator.py` | Encodes annotated frame once to JPEG (`quality=82`) for MJPEG without generating unused RGB numpy buffers | Annotate + JPEG compress completes in **`1.55 ms`** median per frame |
| **Component Memoization & Chart Throttle** | `VideoMonitor.jsx`, `api.py:348` | Isolates MJPEG `<img>` via `React.memo(streamKey)` and limits heavy `360`-point chart array transmission to `1.0 Hz` | Prevents `8 Hz` telemetry from flickering video or overtaxing browser SVG layout |

---

## 9. Empirical Performance Evaluation

All **Part A** measurements below were freshly executed on this workstation (Apple Silicon Mac M2, PyTorch MPS + CPU, UMN `Crowd-Activity-All.avi` Sequence 9 frames `6100–6179`, `320×240`, Python 3.11) against the active application codebase. Where reference **Part B** isolated numbers from prior workspace benchmarking are shown for comparison, they are explicitly labeled.

### Table 9.1: Individual Processing Stage Latency (`320×240` UMN Seq 9, Apple Silicon M2)

| Pipeline Stage | Active Default `partA` Median (ms) | `partA` Mean (ms) | `partA` p95 (ms) | Reference `partB` Median (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Video frame decode (`cap.read()`) | `0.0918` | `0.0980` | `0.1423` | `0.075` |
| Tensor preprocessing (`320px` RGB + upload + norm) | `0.9685` | `0.9628` | `1.0805` | `0.726` |
| **CSRNet inference on MPS** | **`37.0825`** | `37.1811` | `37.6568` | `38.571` |
| Farneback optical flow + SSIM + 4×4 diagnostics (CPU) | `10.4304` | `10.5198` | `11.0790` | `10.317` *(6.323 flow + 3.994 SSIM)* |
| NumPy `StandardScaler` normalization | `0.0035` | `0.0039` | `0.0060` | `0.0016` |
| **RiskLSTM `(1, 16, 8)` inference (CPU, stride 4)** | **`0.1987`** | `0.2127` | `0.2626` | `0.203` |
| OpenCV annotation + JPEG encode (quality 82) | `1.5503` | `1.5435` | `1.6899` | `1.123` |

### Table 9.2: End-to-End Processing Performance (Isolated Engine vs. Sustained Live Backend)

| Configuration (`partA`, `320×240`) | Measurement Methodology | Latency Median (ms) | Latency p95 (ms) | Throughput / FPS | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Isolated Engine (`Original UMN`, Seq 9)** | Direct `engine.process_frame()` over 64 frames | `39.9066` | `40.3613` | **`25.06 FPS`** *(reciprocal $1000 / \text{med}$)* | Mean latency `39.9609 ms` (`25.02 FPS` mean) |
| **Sustained Live Worker (Python Probe via Vite Proxy)** | `GET /api/status` during 5 s active Seq 9 stream | — | — | **`24.31 FPS`** *(sustained worker)* | Concurrent FastAPI, Uvicorn, MJPEG & WS overhead |
| **Sustained Live Browser Session (Headless Chrome)** | Captured HUD on frame `#6119` (`RISK`) | — | — | **`23.90 FPS`** *(backend worker)* | With full React + Recharts DOM rendering on same host |
| **Reference `partB` Isolated Engine** | Reference benchmark (`FRONTEND_AUDIT_REPORT`) | `40.87` | `42.72` | `24.47 FPS` *(reciprocal)* / `23.97 FPS` *(live)* | Retrained matched Part B weights |

### Table 9.3: CPU vs. Apple Silicon MPS Execution Comparison

| Model / Resolution | CPU Median (ms) | MPS Median (ms) | Speedup Factor | Relative Latency Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **`RiskLSTM (1, 16, 8)`** *(current `partA` benchmark)* | **`0.1987 ms`** | `0.9243 ms` | **`4.65×` (CPU faster)** | **`78.50%` faster on CPU** (hence pinned to CPU) |
| **CSRNet (`480×270`, matched historical test)** | `845.4 ms` | **`165.4 ms`** | **`5.11×` (MPS faster)** | **`80.44%` faster on MPS** (hence pinned to MPS) |

### Table 9.4: Sequential vs. Concurrent Density & Optical-Flow Execution (`partA`, `320×240`)

| Execution Strategy (Prep + CSRNet-A MPS + Flow/SSIM CPU) | Median (ms) | Mean (ms) | p95 (ms) | Speedup / Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Sequential Execution** | `48.5632` | `48.6638` | `49.6456` | Baseline (`1.00×`) |
| **Concurrent `ThreadPoolExecutor(max_workers=2)`** | **`38.3358`** | `38.6568` | `39.1949` | **`1.267×` speedup (`21.06%` median latency reduction)** |

### Table 9.5: `Original UMN` vs. `Fast Demo` Operating Modes (`partA`, `320×240`)

| Operating Mode (`csrnet_interval`) | Isolated Median (ms) | Isolated Mean (ms) | Isolated p95 (ms) | Reciprocal Mean Throughput | Mean Latency Reduction | Live Chrome HUD FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Original UMN` (`interval = 1`)** | `39.9066` | `39.9609` | `40.3613` | `25.02 FPS` | Baseline | `23.9 FPS` (`#6119`) |
| **`Fast Demo` (`interval = 2`)** | `29.8033` | `27.3151` | `41.6436` | **`36.61 FPS`** | **`31.65%`** | **`35.6 FPS`** (`#6215`, `+48.95%` live gain) |
| **`Fast Demo` (`interval = 3`)** | `12.4144` | `21.2805` | `40.9591` | **`46.99 FPS`** | **`46.75%`** | — *(verified in engine benchmark)* |

*(Note: At `interval = 2`, 50% of frames execute full CSRNet `~40 ms` and 50% skip CSRNet `~12 ms`, yielding alternating bimodal frame times whose arithmetic mean dictates sustained throughput, `36.61 FPS` isolated / `35.6 FPS` live browser.)*

### Table 9.6: Video Delivery and WebSocket Telemetry Performance (`partA` via Vite `:5173` Proxy)

| Communication Channel | Measured Metric (`partA` Seq 9 Probe) | Chrome Live Observation (`1440×980`) | Transport Overhead / Notes |
| :--- | :---: | :---: | :--- |
| **MJPEG HTTP (`/api/video-stream`)** | **`23.71 FPS`** client receipt (`119` frames / `5.05 MB` in ~5 s) | `22.8 FPS` (`#5644`), `23.7 FPS` (`#6119`), `34.8 FPS` (`Fast Demo #6215`) | Zero-queue latest-frame JPEG (`quality=82`, avg `~43.5 KB/frame`) |
| **WebSocket (`/ws/metrics`)** | **`8.0 Hz`** (`40` JSON messages in `5.0 s`) | Real-time smooth cards + `1 Hz` chart redraw | Heavy `history` (`360` pts) throttled to `1.0 Hz` |

---

## 10. Functional Testing and System Verification

| Feature | Test Scenario | Expected Behavior | Observed Behavior | Verification Status |
| :--- | :--- | :--- | :--- | :--- |
| **Model Loading** | `GET /api/health` on FastAPI boot (`CROWDRISK_VARIANT` default) | Loads matched `partA` bundle (`CSRNetB` MPS + `scaler_A` + `RiskLSTM` CPU ep 10) | Verified `"models_loaded": true`, `"device": "Apple Silicon MPS"`, `"csrnet_variant": "partA"` | **Automated Check Passed** |
| **Feature Extraction** | `CrowdRiskEngine.process_frame()` on UMN Seq 9 | Extracts 8 ordered features + 4 spatial diagnostics matching offline params | `FEATURE_COLUMNS` & Farneback/SSIM outputs verified identical across engine runs | **Automated Check Passed** |
| **Scaler & LSTM Inference** | Rolling 16-frame normalization + stride-4 `RiskLSTM` | Warmup `INITIALIZING (k/16)` -> `NORMAL` -> `RISK` on plaza dispersal | Seq 9 emitted `INITIALIZING` (`#5602`), `NORMAL` (`#5677`, `4.07%`), `RISK` (`#6135`, `99.81%`) | **Automated Check Passed** |
| **UMN Video Replay & Boundaries** | `POST /api/start` (`bundled_umn`, Seq 9) | Starts at frame `5597`, resets cleanly across boundaries | Loaded `total_frames=7739`, `source_fps=30.0`, detected `UMN Seq 9 • Boundary Guard ON` | **Automated & UI Observed** |
| **Uploaded Video Processing** | `POST /api/upload` (valid `.mp4` clip) + stream start | Probes video metadata, runs inference, completes cleanly (`COMPLETED`) | Prior integration test verified upload, MJPEG stream, WS updates & completion *(not re-run in latest script)* | **Verified Earlier in Integration Suite** |
| **MJPEG Video Streaming** | Persistent `<img>` via Vite proxy `/api/video-stream` | Multipart JPEG frames delivered continuously without UI flicker | Client received `119` frames in ~5 s (`23.71 FPS`); live Chrome rendered `NORMAL` & `RISK` overlays | **Automated & UI Observed** |
| **WebSocket Communication** | Connect `/ws/metrics` via Vite proxy during stream | Emits `~8 Hz` scalar payloads + `1 Hz` history arrays | Received `40` messages / 5 s (`8.0 Hz`) with expected keys; React cards & charts updated live | **Automated & UI Observed** |
| **Dashboard Controls & Settings** | Toggle `Fast Demo` + `Confirmed Alert` live in Chrome | Hot-updates `csrnet_interval=2`, `threshold=0.67`, `alert_mode=confirmed` | Chrome screenshot `ui_fast_demo_confirmed_mode.png` verified `35.6 FPS`, `RISK (Raw: RISK)`, yellow warning | **Browser Automation Observed** |
| **Session Stop & Reset** | `POST /api/stop` followed by `POST /api/reset` | Halts worker (`STOPPED`), then clears metrics & temp state (`STANDBY`) | `/api/stop -> state: "STOPPED"`, `/api/reset -> status: "STANDBY"` confirmed | **Automated Check Passed** |
| **Camera Index Error Handling** | `POST /api/start` (`webcam`, `camera_index: 9`) | Fails gracefully with user-facing error message without crashing | Returned `ERROR` state with missing-camera guidance *(verified in prior integration suite)* | **Verified Earlier (Error Path Only)** |
| **Invalid Upload Rejection** | Upload non-video extension or empty/corrupt file | Rejects with HTTP `400` and cleans up temporary file | Logic verified in `backend/api.py`; explicit HTTP `400` codes confirmed cleanly | **Source Inspected + Prior Test** |
| **Resource Cleanup** | Worker termination on stop, reset, and server shutdown | Joins worker thread, closes ThreadPool & `VideoCapture`, deletes temp files | Verified clean process exits (`exit 0`) and cleanup blocks in `worker.py` | **Automated Check Passed** |
| **React Production Build** | `cd frontend && npm run build` | Bundles Vite production assets into `frontend/dist` with 0 errors | Built cleanly in `1.58 s` prior to final report generation (no frontend source changed since) | **Verified Prior to Docs Audit** |
| **Live Physical Webcam Stream** | End-to-end live capture from USB/Mac camera (`index 0`) | Continuous live webcam MJPEG + telemetry inference | **Untested:** Physical camera hardware access was not exercised in automated/headless runs | **Untested (Requires Manual Check)** |

---

## 11. Consolidated Offline Machine Learning Evaluation Results

The metrics below summarize **historical offline ML benchmark evaluations** on untouched datasets and **are strictly distinct** from live runtime FPS and system latency reported in Section 9.

### 11.1 Dataset & Split Structure (`outputs/umn_risk/labels/umn_sequence_info.csv`)

- **Total UMN Video:** `7,739` frames across **11 sequences** (3 scenes: `Lawn` Seq 1–2, `Indoor` Seq 3–8, `Plaza` Seq 9–11) at `320×240`, `30.0 FPS`.
- **Sequence-Level Partition (Zero Data Leakage Across Cuts):**
  - `TRAIN` (Seqs `1, 3, 4, 5, 6, 8`): `3,874` frames / `948` temporal windows (`16` frames, stride `4`).
  - `VAL` (Seqs `2, 7`): `1,723` frames / `424` temporal windows (`343 NORMAL`, `81 RISK`).
  - `TEST` (Seqs `9, 10, 11`): `2,142` frames / `525` temporal windows (`449 NORMAL`, `76 RISK`).

### 11.2 Offline Temporal Classification Metrics (`Part A` Active Default vs. `Part B` Matched)

| Configuration & Dataset Split | Thr | Acc (%) | Prec (%) | Rec (%) | F1 (%) | ROC-AUC | PR-AUC | Confusion (`TN / FP / FN / TP`) | False Alerts/min |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Part A` (Epoch 10) — UMN Validation** | `0.50` | `98.11%` | `93.98%` | `96.30%` | `95.12%` | — | — | `338 / 5 / 3 / 78` | `3.94` |
| **`Part A` (Epoch 10) — UMN Val (Best F1)** | `0.67` | **`98.82%`** | `98.72%` | `95.06%` | **`96.86%`** | — | — | `342 / 1 / 4 / 77` | `1.31` |
| **`Part A` (Epoch 10) — Confirmed Val** (`0.8 s`) | `0.67` | — | **`100.0%`** | `79.01%` | `88.28%` | — | — | `343 / 0 / 17 / 64` | **`0.00`** *(delay `1.133 s`)* |
| **`Part A` (Epoch 10) — Untouched UMN Test** | `0.50` | **`83.05%`** | `46.06%` | **`100.0%`** | `63.07%` | **`0.9895`** | **`0.9459`** | `360 / 89 / 0 / 76` | `9.02` *(delay `0.000 s`)* |
| **`Part A` (Epoch 10) — Untouched Test (`0.67`)** | `0.67` | — | `50.67%` | `100.0%` | `67.26%` | `0.9895` | `0.9459` | `375 / 74 / 0 / 76` | `8.02` *(delay `0.000 s`)* |
| **`Part A` (Epoch 10) — Confirmed Test (`0.8 s`)** | `0.67` | — | **`53.97%`** | `89.47%` | **`67.33%`** | — | — | `391 / 58 / 8 / 68` | **`2.00`** *(delay `0.356 s`)* |
| **`Part B` Matched (Epoch 17) — UMN Validation** | `0.50` | `95.28%` | `81.44%` | `97.53%` | `88.76%` | `0.9940` | `0.9856` | `325 / 18 / 2 / 79` | `10.50` |
| **`Part B` Matched (Epoch 17) — Untouched Test** | `0.50` | `47.05%` | `21.47%` | `100.0%` | `35.35%` | `0.9723` | `0.8844` | `171 / 278 / 0 / 76` | `25.06` *(FP drops to `3.01/min` confirmed)* |

### 11.3 Spatial Density Baseline (`Part A` on Mall Dataset — 2,000 Images)

From prior documented project evaluation (`PROJECT_AUDIT_REPORT.md`): CSRNet `partA` checkpoint evaluated zero-shot across 2,000 Mall surveillance images achieved **MAE = `6.5939`**, **MSE = `62.8409`**, and **RMSE = `7.9272`**—confirming meaningful scalar crowd estimation across unseen camera scenes.

---

## 12. Dashboard Screenshots and Academic Figures

All figures below were captured directly from the unedited running React + FastAPI (`partA`) application in headless Chrome (`1440×980 @ 2x`) and directly from `CrowdRiskEngine` OpenCV outputs into **`paper-audit-assets/`**:

| Fig # | Relative File Path | Suggested Academic Caption | Explanation & Content Verified | Recommended Paper Section |
| :---: | :--- | :--- | :--- | :--- |
| **Fig. 1** | `paper-audit-assets/ui_standby_top.png` | *CrowdRisk AI Dashboard in Initial Standby State.* | Displays complete 3-column dark layout, active `Apple Silicon MPS` and `partA + LSTM Ready` header badges, `Original UMN` & `Original Raw` defaults, standby feed card, and empty chart scaffolds. | System Architecture / UI Overview |
| **Fig. 2** | `paper-audit-assets/ui_running_normal.png` | *Real-Time NORMAL Classification on UMN Sequence 9 (Frame #5644).* | Shows green annotated stream HUD (`Crowd Count: 8`, `Status: NORMAL`, `Model Risk Score: 3.2%`, `23.2 FPS`), live progress bar (`72.9%`), diagnostic subtitle (`Grid cov 19% • Dir coh 0.76 • Spike 1.0x`), and baseline Recharts plots. | Dashboard Visualization / Results |
| **Fig. 3** | `paper-audit-assets/ui_running_risk_top.png` | *Real-Time Abnormal Movement Detection (`RISK`, Frame #6119).* | Captures authentic transition to `RISK` (`99.9%`) as crowd scatters across plaza: red border, bottom `"WARNING: ABNORMAL CROWD MOVEMENT DETECTED"` banner, rising Recharts risk curve, and `23.9 FPS` live throughput. | Experimental Evaluation / Anomaly Detection |
| **Fig. 4** | `paper-audit-assets/ui_analytics_and_alerts_bottom.png` | *Synchronized Multi-Metric Time-Series Charts and Alert Log Container (Frame #6143).* | Lower viewport showing synchronized `Crowd Count`, `Model Risk Score (%)`, and `Mean Motion Magnitude` trajectories up to `#6140`, plus the `Risk Alert History` table container and footer provenance disclaimer. | Analytics & Visualization |
| **Fig. 5** | `paper-audit-assets/ui_fast_demo_confirmed_mode.png` | *Interactive `Fast Demo` (Interval 2f) and `Confirmed Alert` Mode (Frame #6215).* | Demonstrates dynamic `35.6 FPS` backend / `34.8 FPS` MJPEG speed boost (`+48.95%` live FPS), amber Fast Demo scientific warning callout, and `RISK (Raw: RISK)` confirmed alert state at threshold `0.67`. | Hardware Optimization & Mode Trade-Offs |
| **Fig. 6** | `paper-audit-assets/umn_seq9_initializing_partA.jpg` | *Annotated Frame Output During 16-Frame Temporal Initialization (`#5602`).* | Genuine OpenCV canvas showing amber border and `"Status: INITIALIZING (6/16)"` prior to window readiness (with risk score suppressed). | Methodology (Temporal Windowing) |
| **Fig. 7** | `paper-audit-assets/umn_seq9_normal_partA.jpg` | *Annotated Frame Output During Baseline Pedestrian Flow (`#5677`).* | Genuine OpenCV canvas showing green overlay (`Crowd Count: 8`, `Status: NORMAL`, `Model Risk Score: 4.1%`). | Qualitative Frame Outputs |
| **Fig. 8** | `paper-audit-assets/umn_seq9_risk_partA.jpg` | *Annotated Frame Output During Dispersal Event (`#6135`).* | Genuine OpenCV canvas showing crimson risk border, `99.8%` risk score, and warning banner during rapid multi-directional scattering. | Qualitative Frame Outputs |

*(Note: **Uploaded Video Processing** flow mirrors Fig. 2–4 once staged via drag-and-drop; **Live Webcam Monitoring** screenshots were not captured because no active camera session was open in headless automation. **Manual Capture Instructions for Webcam & Upload Figures:** Start `./run_dashboard.sh`, open `http://127.0.0.1:5173`, select **Upload** to drop a test `.mp4` or select **Webcam** (`Index 0`), grant macOS browser/terminal camera permission if prompted, click **Start Inference**, and capture viewport screenshots in macOS `Cmd+Shift+4` into `paper-audit-assets/`.)*

---

## 13. Research and Engineering Contributions

The completed CrowdRisk AI platform delivers the following **system design and engineering integration contributions** (building strictly upon established CSRNet, Farneback optical flow, SSIM, and LSTM algorithms):

1. **Invariant-Preserving Hybrid Inference Engine (`crowdrisk/`):** Translates offline spatial-density and dense optical-flow feature pipelines into a real-time engine enforcing identical channel ordering, scaling constants, Farneback kernels, 16-frame rolling windows, stride-4 evaluation, and sequence boundary resets.
2. **Unified Multi-Source Acquisition Architecture:** Processes pre-recorded uploads, benchmark datasets, and live cameras through one `InferenceSession` worker abstraction.
3. **Hardware-Partitioned Heterogeneous Execution (Apple Silicon M2):** Combines concurrent `ThreadPoolExecutor` execution (MPS `CSRNetB` parallelized with CPU Farneback/SSIM) and deliberate CPU placement of tiny sequential `(1, 16, 8)` `RiskLSTM` tensors, removing Metal kernel launch overhead.
4. **Decoupled Asynchronous Streaming & Telemetry Transport:** Separates drop-tolerant latest-frame MJPEG delivery from `8 Hz` metric / `1 Hz` history WebSockets with `React.memo` DOM isolation.
5. **Interactive Operator & Experimental Policy Controls:** Provides real-time threshold tuning, `Original UMN` vs. `Fast Demo` trade-off selection, diagnostic grid indicators, and hysteresis-based `Confirmed Alert` filtering with rising-edge alert logging.

---

## 14. Potential Practical Applications

As a validated interactive research prototype, CrowdRisk AI illustrates **potential utility** in non-safety-critical analytical contexts (not verified operational emergency deployments):

- **Crowd Activity Monitoring & Public Gathering Observation:** Visualizing sudden crowd acceleration and dispersion shifts in plazas, campuses, and concourses.
- **Event & Venue Crowd Movement Visualization:** Providing operators and researchers with simultaneous aggregate density counts and optical-flow motion curves.
- **Surveillance Analytics & Retrospective Footage Review:** Accelerating post-event review of `.mp4/.avi/.mov` recordings via `Fast Demo`, frame striding, and transition-triggered alert timestamps.
- **Human-Assisted Situational Awareness Research:** Serving as an interactive testbed to study false-positive suppression policies (`Confirmed Alert` hysteresis) alongside human analysts.

---

## 15. Limitations and Future Research Directions

The current implementation demonstrates the feasibility of integrating crowd density estimation, motion analysis, and temporal classification within an interactive monitoring platform. Key material limitations requiring further research include:

- **Limited Training-Scene Diversity & Cross-Scene Generalization:** The temporal `RiskLSTM` classifier and `StandardScaler` were trained exclusively on six UMN sequences (7,739 frames total across three scenes); abrupt lighting, camera elevation, or background shifts on unseen cameras degrade classification calibration.
- **Classification Precision & Motion Sensitivity:** On untouched UMN test sequences (`9–11`), raw thresholding at `0.50` achieves `100%` recall alongside `89` false-positive windows (`46.06%` precision, `9.02` false alerts/min), reflecting sensitivity to brisk normal walking/plaza entry (partially mitigated offline to `2.00` false alerts/min via `Confirmed Alert` hysteresis).
- **Variant Compatibility Differences:** Although matched bundles (`partA` and `partB`) prevent cross-model feature mismatch, historical `partA` evaluation (`98.11%` val / `83.05%` test) substantially outperforms retrained matched `partB` (`47.05%` raw test accuracy at `0.50`), making `partA` the required default.
- **Hardware-Dependent Throughput & Untested Live Webcam Field Trials:** Achieving `~24–36 FPS` relies on Apple Silicon MPS acceleration and `320px` inference width (larger widths reduce throughput, and live physical USB/MacBook camera streams remain to be validated externally).
- **Minor UI Synchronization Detail:** Between `1 Hz` history sync packets, intermediate `0.125 s` WebSocket ticks carry empty `alerts` arrays due to `snapshot(include_history=False)`, causing transient alert-table flicker during live runs.

Future work will focus on training temporal models across multi-dataset crowd anomaly benchmarks (e.g., ShanghaiTech Campus, UCF-Crime, NWPU), improving cross-scene domain adaptation, fixing `alerts` persistence across `0.125 s` WebSocket frames, and conducting systematic multi-camera live field validation.

---

## 16. Research Paper and Project Report Content Pack

### 16.1 Ready-to-Adapt Section Paragraphs

- **System Overview:** *CrowdRisk AI is an interactive, real-time crowd activity monitoring platform combining spatial convolutional crowd counting, dense optical-flow kinematics, and recurrent sequence classification within a unified FastAPI and React JS architecture.*
- **Proposed System:** *Unlike batch-only crowd anomaly scripts, the proposed system wraps CSRNet, Farneback optical flow, StandardScaler standardization, and RiskLSTM inference inside a persistent multi-threaded Python engine capable of serving prerecorded uploads, benchmark replays, and live camera streams concurrently over HTTP and WebSockets.*
- **System Architecture:** *The architecture adopts a decoupled two-tier design: a Python FastAPI backend managing model initialization, worker threads, and dual-channel network streaming, paired with a modular React 18 frontend consuming annotated MJPEG video and JSON telemetry independently.*
- **Real-Time Inference Methodology:** *Each incoming frame is resized to 320px width and dispatched across two parallel paths: CSRNet density regression on PyTorch MPS and Farneback optical flow plus SSIM computation on CPU. The resulting eight standardized features enter a 16-frame sliding buffer evaluated every fourth frame by a CPU-resident RiskLSTM classifier.*
- **Frontend Implementation:** *Built with React 18.3, Vite 6.2, Recharts 2.15, and Lucide icons, the frontend enforces render isolation via `React.memo`, preventing 8 Hz WebSocket telemetry updates from interrupting the persistent MJPEG image stream while throttling heavy SVG time-series plots to 1 Hz.*
- **Backend Implementation:** *The FastAPI service loads model checkpoints once during application lifespan initialization, coordinates background OpenCV capture threads through lock- and condition-synchronized `InferenceSession` snapshots, validates video uploads via probe decoding, and manages temporary storage atomically.*
- **Dashboard Visualization:** *The operator interface combines server-rendered semantic frame annotations (status borders, HUD overlay, and risk warning banner) with six live numerical metric cards, spatial distribution diagnostics, three synchronized trend charts, and a transition-triggered risk episode log.*
- **Hardware Acceleration:** *To maximize Apple Silicon M2 efficiency, dense convolutional layers in CSRNet run on PyTorch Metal Performance Shaders (MPS), whereas tiny sequential `(1, 16, 8)` LSTM inference remains pinned to CPU to avoid GPU kernel launch latency (`0.1987 ms` vs. `0.9243 ms` MPS).*
- **Performance Optimization:** *Parallelizing MPS density inference with CPU optical flow (`ThreadPoolExecutor`), replacing PIL/DataFrame overhead with direct NumPy tensor operations, and disabling unused RGB copies yield a `21.06%` median latency reduction (`48.56 ms` to `38.34 ms`) per dense+motion pair.*
- **Experimental Performance:** *Empirical benchmarking on Apple Silicon M2 (`320×240`) establishes a median frame latency of `39.91 ms` (`25.06 FPS` reciprocal) and sustained live Vite-proxied throughput of `24.31 FPS` (`23.71 FPS` MJPEG client delivery, `8.0 Hz` WebSocket telemetry) in Original UMN mode, scaling to `35.6 FPS` live in Fast Demo (`interval=2`) mode.*
- **Functional Testing:** *Automated API/WebSocket suites and headless Chromium verification confirmed model readiness, Part A `INITIALIZING` -> `NORMAL` -> `RISK` transitions, live mode/threshold hot-swapping, invalid camera error handling, session reset cleanup, and error-free Vite production bundling; physical camera hardware capture remains pending manual field execution.*
- **Practical Applications:** *As a research prototype, CrowdRisk AI demonstrates utility for offline surveillance review, public gathering motion analysis, educational demonstrations, and evaluating temporal alert confirmation trade-offs alongside human operators.*
- **Research Contributions:** *Key engineering contributions encompass exact offline-to-online pipeline parity, hardware-aware CPU/MPS concurrent scheduling, decoupled latest-frame MJPEG and telemetry delivery, and interactive hysteresis confirmation controls.*
- **Limitations:** *Generalization remains constrained by small UMN training scene diversity, elevated raw test false-positive rates (`89 FP` / `46.06%` raw precision on Seq 9–11), hardware dependence on MPS for real-time speed, and untested live webcam capture.*
- **Future Scope:** *Future extensions will incorporate multi-scene anomaly datasets for improved zero-shot calibration, adaptive background motion normalization, audio/multi-camera tile scaling, and external real-world camera validation.*
- **Conclusion:** *CrowdRisk AI successfully bridges offline crowd density–motion research and real-time interactive monitoring on commodity Apple Silicon hardware, providing a clean, reproducible foundation for further abnormal crowd behavior research.*

### 16.2 Concise IEEE-Style System Implementation Subsection

> **System Implementation:** The real-time CrowdRisk AI monitoring prototype was implemented using a decoupled client–server architecture comprising a **Python 3.11 / FastAPI** inference backend and a **React 18 / Vite 6** visualization frontend. At service initialization, matched spatial (**CSRNetB**, VGG-16 backbone with dilated backend) and temporal (**RiskLSTM**, 32 hidden units, sequence length 16, stride 4) weights alongside a fitted **StandardScaler** (`scaler_A.pkl`) are loaded once into memory. During active sessions (`uploaded .mp4/.avi/.mov`, UMN benchmark sequence replay, or OpenCV camera capture), frames are downscaled to `320px` width and processed concurrently via a two-worker `ThreadPoolExecutor`: CSRNet density integration executes on **Apple Silicon MPS**, while Farneback dense optical flow (`pyramid=0.5`, `levels=3`, `winsize=15`), Sobel divergence, Shannon entropy, and `1 - SSIM` run concurrently on **CPU**. The resulting standardized 8-feature tensor `(1, 16, 8)` executes on CPU (`0.20 ms`) to emit `softmax` risk probabilities. Annotated frames (status border, HUD telemetry, and conditional warning banner) are JPEG-encoded (`quality=82`) and pushed via a zero-queue latest-frame `multipart/x-mixed-replace` **MJPEG** stream, decoupled from an **8 Hz WebSocket** channel delivering numerical telemetry and **1 Hz** bounded (`360`-point) time-series updates to memoized Recharts components. On an Apple M2 workstation, the integrated system achieves **23.9–24.3 FPS** sustained processing in full-fidelity mode and **35.6 FPS** in `Fast Demo` (interval-2) mode.

### 16.3 Suggested Figure Captions and Table Titles

- **Figure Captions:**
  - *Fig. 1: End-to-End Architecture of the Decoupled FastAPI and React JS CrowdRisk AI Monitoring System.*
  - *Fig. 2: Concurrent Apple Silicon MPS Spatial Density and CPU Optical-Flow Inference Pipeline.*
  - *Fig. 3: Live CrowdRisk AI Dashboard Transition from `NORMAL` (Frame #5644) to `RISK` Dispersal Detection (Frame #6119) on UMN Sequence 9.*
  - *Fig. 4: Real-Time Time-Series Analytics Showing Crowd Count, Risk Probability Spike, and Motion Magnitude.*
  - *Fig. 5: Throughput Comparison Between `Original UMN` (23.9 FPS) and `Fast Demo` + `Confirmed Alert` Modes (35.6 FPS).*
- **Table Titles:**
  - *Table I: Stage-Wise Computational Latency Breakdown on Apple Silicon M2 (`320×240`).*
  - *Table II: Comparison of CPU vs. MPS Execution and Sequential vs. Concurrent Processing Gains.*
  - *Table III: Live Streaming Delivery (`MJPEG`) and WebSocket Telemetry Performance.*
  - *Table IV: Consolidated Offline UMN Validation and Untouched Test Results (`Part A` Default vs. Temporal Confirmation).*

---

## 17. Final Conclusion and Supporting Source-File References

CrowdRisk AI demonstrates the complete transformation of a hybrid **CSRNet + Farneback Optical Flow + RiskLSTM** research pipeline into an integrated, hardware-aware monitoring application. By preserving exact offline feature, scaler, and windowing invariants while carefully partitioning compute across Apple Silicon **MPS** (for convolutional density estimation) and **CPU** (for dense flow, tiny LSTM inference, and JPEG encoding), the system sustains near-native **23.9–24.3 FPS** full-fidelity monitoring and **35.6 FPS** fast demonstration throughput over decoupled **MJPEG** and **WebSocket** channels. Together with interactive controls for risk thresholding, temporal alert confirmation, resolution scaling, and transition-triggered episode logging, the codebase provides a clean, well-documented foundation for academic reporting, live demonstration, and broader multi-scene anomaly validation—while strictly avoiding unsupported claims of real-world emergency prevention.

### Supporting Source-File References

- **Backend & Server:** [backend/main.py](file:///Users/shreyaskadlimatti/Downloads/final-project/backend/main.py), [backend/api.py](file:///Users/shreyaskadlimatti/Downloads/final-project/backend/api.py), [backend/streaming.py](file:///Users/shreyaskadlimatti/Downloads/final-project/backend/streaming.py)
- **Inference Engine & Policies:** [crowdrisk/models.py](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/models.py), [crowdrisk/features.py](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/features.py), [crowdrisk/inference.py](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/inference.py), [crowdrisk/alert_policy.py](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/alert_policy.py), [crowdrisk/annotator.py](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/annotator.py), [crowdrisk/worker.py](file:///Users/shreyaskadlimatti/Downloads/final-project/crowdrisk/worker.py)
- **Frontend Application:** [frontend/package.json](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/package.json), [frontend/src/App.jsx](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/App.jsx), [frontend/src/hooks/useCrowdRiskSocket.js](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/hooks/useCrowdRiskSocket.js), [frontend/src/components/SidebarControls.jsx](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/SidebarControls.jsx), [frontend/src/components/VideoMonitor.jsx](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/VideoMonitor.jsx), [frontend/src/components/MetricCards.jsx](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/MetricCards.jsx), [frontend/src/components/AnalyticsPanel.jsx](file:///Users/shreyaskadlimatti/Downloads/final-project/frontend/src/components/AnalyticsPanel.jsx)
- **Model Evaluation & Verification Artifacts:** [outputs/umn_risk/lstm/validation_metrics.json](file:///Users/shreyaskadlimatti/Downloads/final-project/outputs/umn_risk/lstm/validation_metrics.json), [outputs/umn_risk/lstm/test_metrics.json](file:///Users/shreyaskadlimatti/Downloads/final-project/outputs/umn_risk/lstm/test_metrics.json), [outputs/umn_risk/lstm/threshold_analysis_summary.json](file:///Users/shreyaskadlimatti/Downloads/final-project/outputs/umn_risk/lstm/threshold_analysis_summary.json), [outputs/umn_risk/lstm_partB/validation_metrics.json](file:///Users/shreyaskadlimatti/Downloads/final-project/outputs/umn_risk/lstm_partB/validation_metrics.json), [outputs/umn_risk/lstm_partB/test_metrics.json](file:///Users/shreyaskadlimatti/Downloads/final-project/outputs/umn_risk/lstm_partB/test_metrics.json), [outputs/umn_risk/labels/umn_sequence_info.csv](file:///Users/shreyaskadlimatti/Downloads/final-project/outputs/umn_risk/labels/umn_sequence_info.csv), [scripts/validate_confirmation_and_spatial.py](file:///Users/shreyaskadlimatti/Downloads/final-project/scripts/validate_confirmation_and_spatial.py), [PROJECT_AUDIT_REPORT.md](file:///Users/shreyaskadlimatti/Downloads/final-project/PROJECT_AUDIT_REPORT.md), [project_info.md](file:///Users/shreyaskadlimatti/Downloads/final-project/project_info.md)
