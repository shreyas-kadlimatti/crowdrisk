# CrowdRisk AI — Final Project Cleanup Report

**Date:** 2026-11-29  
**Final Application Stack:** React 18 + Vite 6 + FastAPI + Uvicorn + PyTorch (MPS/CPU) + OpenCV  
**Backup Archive (Outside Workspace):** `/Users/shreyaskadlimatti/Downloads/crowdrisk_cleanup_backup_20261129_1803.tar.gz`

---

## 1. Files and Directories Deleted

| Path | Reason for Deletion |
|---|---|
| `app.py` | Obsolete Streamlit frontend entrypoint (`28 KB`). Zero functions or classes were imported by `backend/`, `crowdrisk/`, `frontend/`, `scripts/`, or `Finaltraining/`. |
| `.streamlit/` (`.streamlit/config.toml`) | Streamlit-only dark theme and server upload limit configuration (`4 KB`), unused by React + FastAPI. |
| `.DS_Store` (root, `Finaltraining/`, `Finaltraining/CSRNet/`, `datasets/`, `datasets/mall/`, `outputs/`, `outputs/umn_risk/`, `outputs/umn_risk/inspection/`, `outputs/umn_risk/inspection/timelines/`, `outputs/umn_risk/validation/`) | macOS Finder metadata caches unnecessary for codebase or research reproducibility. |
| `datasets/mall/frames/Thumbs.db` | Legacy Windows thumbnail cache inside Mall image folder. |
| Stale `__pycache__/` directories (`Finaltraining/*/__pycache__`, `configs/__pycache__`, pre-cleanup `backend/__pycache__`, `crowdrisk/__pycache__`) | Regenerable Python bytecode caches (note: `backend/__pycache__` and `crowdrisk/__pycache__` regenerated during post-cleanup verification runs). |

---

## 2. Files Modified

| File | Summary of Changes |
|---|---|
| `requirements.txt` | Removed `streamlit` dependency; preserved all ML/training/evaluation packages (`torch`, `torchvision`, `numpy`, `pillow`, `scipy`, `opencv-python`, `matplotlib`, `pandas`, `scikit-learn`, `scikit-image`). |
| `README.md` | Replaced legacy overview with complete documentation for the final **React + FastAPI** architecture, Python & Node.js installation, model artifact requirements, `./run_dashboard.sh` and manual launch commands, Apple Silicon MPS details, usage instructions, and known limitations. |
| `README_REACT_DASHBOARD.md` | Removed the obsolete `Streamlit Fallback` section so only the React + FastAPI launch workflow is documented. |
| `FRONTEND_AUDIT_REPORT.md` | Removed obsolete Streamlit fallback references from header, summary, inventory, and test notes so the document strictly reflects the final React + FastAPI system. |

---

## 3. Dependencies Removed

- **`streamlit`** removed from `requirements.txt`.
- Confirmed zero references to `streamlit` remain in active application code, launch scripts, or active documentation (`grep` check returned `NO_STREAMLIT_REFS_FOUND`).
- Existing `.venv` packages were not globally uninstalled from macOS; instead, `backend/` and `crowdrisk/` were explicitly tested with `sys.modules["streamlit"] = None` to prove Streamlit is not required at runtime.

---

## 4. Shared Components Preserved

All active application and shared inference modules remain intact and unmodified in behavior:
- **React Frontend (`frontend/`):** `index.html`, `package.json`, `package-lock.json`, `vite.config.js`, `src/App.jsx`, `src/main.jsx`, `src/hooks/useCrowdRiskSocket.js`, `src/components/{VideoMonitor,SidebarControls,MetricCards,AnalyticsPanel}.jsx`, `src/styles/dashboard.css`, and production `dist/`.
- **FastAPI Backend (`backend/`):** `__init__.py`, `main.py`, `api.py`, `streaming.py`.
- **Shared ML & Inference Core (`crowdrisk/`):** `__init__.py`, `models.py`, `features.py`, `inference.py`, `annotator.py`, `worker.py`, `alert_policy.py`.
- **Configs & Launchers:** `configs/paths.py`, `requirements_web.txt`, `run_dashboard.sh`.

---

## 5. Research & Experimental Artifacts Preserved

All datasets, checkpoints, training/evaluation scripts, and experimental outputs were preserved completely unchanged:
- **Training & Evaluation Scripts:** All files under `Finaltraining/` (`CSRNet/PartA/`, `CSRNet/PartB/`, `CSRNetFeatures/`, `Fusion/`, `OpticalFlow/`, `RiskModel/`) and `scripts/` (`train_matched_partb.py`, `validate_confirmation_and_spatial.py`, `record_custom_clips.py`, `retrain_custom_lstm.py`).
- **Model Checkpoints:** `checkpoints/partA/{best_csrnet_A_mae.pth, latest_csrnet_A_checkpoint.pth}` and `checkpoints/partB/{best_csrnet_b_mae.pth, latest_csrnet_b_checkpoint.pth}`.
- **Datasets:** `datasets/UMN/Crowd-Activity-All.avi`, `datasets/UMN/frames/` (`7,739` frames), and `datasets/mall/` (`2,000` frames + `.mat` files).
- **Outputs & Results:** All `outputs/` artifacts (`umn_risk/labels/`, `splits/`, `csrnet/` Part A & Part B, `optical_flow/`, `feature_fusion/` A & B, `normalized/` `scaler_A.pkl` & `scaler_B.pkl`, `temporal/`, `temporal_partB/`, `lstm/`, `lstm_partB/`, `validation/`, `inspection/`, `mall_eval_partA/`, `counts/`, `csrnet_features/`, `density_maps/`, `fused_features/`, `visualizations/`).
- **Research Documentation:** `PROJECT_AUDIT_REPORT.md` and `project_info.md`.

---

## 6. Recovery Backup

- **Archive Path:** `/Users/shreyaskadlimatti/Downloads/crowdrisk_cleanup_backup_20261129_1803.tar.gz` (`20 KB`)
- **Archive Contents Verified (`tar -tzf` & test extraction):** `app.py`, `.streamlit/config.toml`, `requirements.txt`, `README.md`, `README_REACT_DASHBOARD.md`, `FRONTEND_AUDIT_REPORT.md`.
- **Git History:** Preserved intact (`.git/` untouched).

---

## 7. Final Project Directory Structure

```text
final-project/
├── backend/                   # FastAPI server, REST/WS API, MJPEG streamer
├── checkpoints/               # CSRNet Part A & Part B checkpoints
├── configs/                   # Legacy/project path configuration
├── crowdrisk/                 # Shared inference engine, MPS/CPU models, optical flow, worker, alert policy
├── datasets/                  # UMN video & frames; Mall frames & .mat metadata
├── Finaltraining/             # Original CSRNet, optical flow, fusion, and LSTM training/eval scripts
├── frontend/                  # React + Vite + Recharts UI (+ node_modules and dist/)
├── outputs/                   # Extracted features, scalers, temporal arrays, LSTM checkpoints, plots, JSONs
├── scripts/                   # Matched Part B training, alert validation, custom clip recording/retraining
├── FRONTEND_AUDIT_REPORT.md   # Detailed UI, backend, and streaming audit
├── PROJECT_AUDIT_REPORT.md    # Historical dataset and training audit
├── FINAL_PROJECT_CLEANUP_REPORT.md
├── README.md                  # Active React + FastAPI project guide
├── README_REACT_DASHBOARD.md  # Quick-start architecture notes
├── project_info.md            # Historical ML prototype overview
├── requirements.txt           # Core Python ML & training dependencies (no Streamlit)
├── requirements_web.txt       # FastAPI / Uvicorn / WebSockets dependencies
└── run_dashboard.sh           # Combined FastAPI + React launcher
```

---

## 8. Before-and-After Project Size

- **Before cleanup:** `3,228,252 KB` (~`3.08 GiB` / `3.1G` reported by `du -sh`)
- **After cleanup:** `3,222,908 KB` (~`3.07 GiB`)
- **Net reduction:** `5,344 KB` (~`5.2 MB`) from deleting `app.py`, `.streamlit/`, OS metadata files, and stale `__pycache__` directories, while retaining 100% of datasets, checkpoints, outputs, `.venv`, and `frontend/node_modules`.

---

## 9. Post-Cleanup Testing Results

All checks ran **after** all deletions and documentation edits, with `sys.modules["streamlit"] = None`:

1. **Zero Streamlit Dependency Check:** `grep` across code/docs found zero remaining Streamlit references (`NO_STREAMLIT_REFS_FOUND`), and `crowdrisk` / `backend` ran with `sys.modules["streamlit"] = None`.
2. **React Production Build:** `cd frontend && npm run build` succeeded in **`1.58s`**.
3. **Before vs. After Inference Parity (UMN Sequence 9 frames `6110–6169`, `partA` default, `320px`, `Apple Silicon MPS`):**
   - **Pre-cleanup:** median `40.95 ms` (`24.42 FPS`) | samples `[(6110, 7.8515, 'INITIALIZING', None), (6125, 5.9726, 'RISK', 0.99811), (6145, 6.68, 'RISK', 0.999173), (6169, 11.1152, 'RISK', 0.999056)]`
   - **Post-cleanup:** median `41.05 ms` (`24.36 FPS`) | samples `[(6110, 7.8515, 'INITIALIZING', None), (6125, 5.9726, 'RISK', 0.99811), (6145, 6.68, 'RISK', 0.999173), (6169, 11.1152, 'RISK', 0.999056)]` (bit-for-bit identical predictions).
4. **Live Full-Stack Verification (`uvicorn backend.main:app` + `vite` via `http://127.0.0.1:5173`):**
   - `/api/health`: `200 OK`, `models_loaded: true`, `device: "Apple Silicon MPS"`, `csrnet_variant: "partA"`, `csrnet_checkpoint: "best_csrnet_A_mae.pth"`, `lstm_checkpoint: "best_lstm_model.pth"`, `scaler: "scaler_A.pkl"`.
   - Uploaded 45-frame AVI clip (`POST /api/upload` → `POST /api/start`): streamed `12` MJPEG frames over `GET /api/video-stream` and `7` JSON updates over `WS /ws/metrics` (`crowd_count: 4.71`, `fps: 19.21` including startup warmup).
   - `POST /api/stop`, unavailable webcam (`camera_index: 9` → `ERROR` state), and `POST /api/reset` (`IDLE` state) all passed.
5. **Physical Webcam Caveat:** Live physical camera capture was not exercised in this automated environment because macOS camera permissions are unavailable to the agent; unavailable-index error handling and resource cleanup were verified.

---

## 10. Current Application Launch Commands

- **Combined launcher (recommended):**
  ```bash
  cd /Users/shreyaskadlimatti/Downloads/final-project
  ./run_dashboard.sh
  ```
  Open `http://localhost:5173` (or run `CROWDRISK_VARIANT=partB ./run_dashboard.sh` for the matched Part B pipeline).
- **Manual two-terminal launch:**
  - Backend: `.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000`
  - Frontend: `cd frontend && npm run dev -- --host 127.0.0.1 --port 5173`

---

## 11. Remaining Uncertain or Unused Files (Preserved Intentionally)

- `Finaltraining/RiskModel/process_umn.py`: Empty `0`-byte file present in the original repository; preserved because its original intent is unverified.
- `prompt.txt` and `new-prompt.txt`: Development prompt files in project root; preserved rather than deleted without explicit confirmation.
- `configs/paths.py`: Legacy path configuration referencing `mall_dataset copy/frames`; unused by the active React + FastAPI app, preserved for `Finaltraining/` script compatibility.
- `frontend/dist/`: Production Vite build output generated during verification (`npm run build`).

---

## 12. Known Unresolved ML Issues

- **Close-Range Webcam Motion Sensitivity:** UMN training data consists of distant `320×240` overhead surveillance scenes (`motion_ratio` normal mean `0.0032`). Close-range hand gestures or ordinary movement in front of a webcam exceed `+1–2 std` in `motion_ratio` and `mean_acceleration`, causing elevated raw `RISK` predictions unless custom domain clips are recorded and retrained (`scripts/record_custom_clips.py` / `scripts/retrain_custom_lstm.py`).
- **Part A vs. Part B Generalization:** Matched Part B (`scaler_B.pkl` + `best_lstm_model_partB.pth`) eliminates the earlier Part B/`scaler_A` distribution mismatch (`31.78%` → `5.25%` VAL FPR @ `0.50`), but Matched Part A retains stronger generalization on unseen Plaza test sequences (`19.82%` vs `61.92%` TEST FPR), so `partA` remains the active backend default.
- **Test False Positives & Prototype Scope:** Even Matched Part A yields `89` false positives on untouched UMN test at `0.50` (`46.06%` precision, `100.0%` recall, `83.05%` accuracy); optional `Confirmed Alert` mode reduces false alerts/min (`9.02` → `2.00`) at the cost of `0.18–0.80s` confirmation latency.

---

## 13. Final Confirmations

- **Streamlit no longer required:** Confirmed (`app.py` and `.streamlit/` removed, `streamlit` removed from `requirements.txt`, runtime verified with `sys.modules["streamlit"] = None`).
- **Final application uses React + FastAPI:** Confirmed (`frontend/` + `backend/` + `crowdrisk/` verified end-to-end).
- **Model weights & experimental results unchanged:** Confirmed (all files in `checkpoints/`, `datasets/`, `outputs/`, and `Finaltraining/` preserved untouched).
