# Crowdrisk — Project Information

## Overview

Crowdrisk is an experimental computer-vision pipeline for estimating crowd density and motion from video and classifying short temporal windows as **NORMAL** or **RISK**. It combines CSRNet crowd-count features, dense optical flow, feature fusion, and an LSTM sequence classifier.

The project is a research prototype, not a deployed or validated emergency-warning system. UMN risk labels are assigned from known abnormal-activity transition points; they are not independent human assessments of danger.

## What has been implemented

1. Extract frames from the UMN crowd-activity video and assign frame labels using sequence transition points.
2. Produce crowd-count features with CSRNet and motion features with Farneback dense optical flow.
3. Join count, count-change, motion, and label features for each frame.
4. Split whole UMN sequences into train, validation, and test sets; fit feature scaling on training data only.
5. Form sequence-local windows of 16 frames with stride 4, using the final frame's label.
6. Train a one-layer LSTM and select its checkpoint using validation RISK F1.
7. Evaluate validation and the untouched test split, and analyze thresholds and false positives.
8. Evaluate CSRNet Part A predictions on the Mall crowd-count dataset.

### Main components

| Component | Purpose |
|---|---|
| CSRNet (Part A / Part B) | Estimate crowd density and counts |
| Farneback optical flow | Measure crowd motion and related temporal features |
| Feature fusion | Combine count and motion signals |
| StandardScaler | Normalize features using training frames only |
| LSTM | Classify 16-frame feature windows |

The eight temporal-model features are `count`, `delta_count`, `mean_magnitude`, `motion_ratio`, `mean_acceleration`, `mean_divergence`, `scene_change`, and `motion_entropy`.

## Recorded results

Reported figures below come from the available project audit and result files; they have not been independently re-run as part of this repository setup.

| Evaluation | Accuracy | RISK precision | RISK recall | RISK F1 | Other |
|---|---:|---:|---:|---:|---|
| UMN validation, selected epoch 10, threshold 0.5 | 0.9811 | 0.9398 | 0.9630 | 0.9512 | 5 FP, 3 FN |
| UMN untouched test, threshold 0.5 | 0.8305 | 0.4606 | 1.0000 | 0.6307 | ROC-AUC 0.9895; PR-AUC 0.9459; 89 FP, 0 FN |
| Mall CSRNet Part A, 2,000 images | — | — | — | — | MAE 6.5939; RMSE 7.9272 |

Validation threshold analysis found a best-F1 threshold near 0.67, but the official test result above is reported at 0.5. The threshold was not selected using the test set. The test's high false-positive count is a material limitation, not a minor detail.

## Repository contents

- `Finaltraining/` — CSRNet, feature extraction, optical-flow, fusion, and risk-model scripts.
- `configs/` — project path configuration.
- `outputs/` — available CSV/JSON feature tables and result summaries.
- `PROJECT_AUDIT_REPORT.md` — detailed file, dataset, and result audit.
- `requirements.txt` — Python package requirements.

## Running the UMN pipeline

Use Python in a virtual environment and install dependencies from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The scripts use project-relative paths or paths relative to the repository root. Run them from that root, in pipeline order:

```bash
python Finaltraining/RiskModel/extract_umn_frames.py
python Finaltraining/RiskModel/create_umn_labels.py
python Finaltraining/RiskModel/create_umn_split.py
python Finaltraining/CSRNetFeatures/extract_umn_csrnet_features.py
python Finaltraining/OpticalFlow/optical_flow_umn.py
python Finaltraining/Fusion/build_umn_feature_fusion.py
python Finaltraining/RiskModel/normalize_umn_features.py
python Finaltraining/RiskModel/create_umn_temporal_windows.py
python Finaltraining/RiskModel/train_risk_lstm.py
python Finaltraining/RiskModel/evaluate_lstm_validation.py
python Finaltraining/RiskModel/evaluate_lstm_test.py
```

This is a collection of stage-specific scripts rather than a single configured command-line application. Some scripts rely on fixed paths and pre-existing artifacts. In particular, CSRNet feature extraction requires compatible trained weights, and the frame-extraction step requires the UMN video at `datasets/UMN/Crowd-Activity-All.avi`. Those files are intentionally not included in this repository; obtain them from their authorized sources and check their terms before use. The Mall paths in `configs/paths.py` may need adjustment to match a local Mall dataset layout.

The source tree also includes ShanghaiTech CSRNet training/evaluation scripts, but the ShanghaiTech source data and some legacy dependencies referenced by those scripts are not included. The full Part A/B training workflow has therefore not been verified from a clean clone.

## Data and artifact sharing

This repository intentionally excludes:

- `.venv/`, Python caches, and macOS `.DS_Store` files.
- The UMN video and Mall images/annotations under `datasets/`.
- The four CSRNet checkpoints under `checkpoints/` (approximately 248 MB each).
- Generated images, NumPy arrays, pickle files, and PyTorch checkpoint files under `outputs/`.
- `prompt.txt`, which is a development prompt rather than project source or documentation.

Compact CSV and JSON result/feature files are retained where present. Teammates will need authorized dataset copies and compatible model weights to reproduce the complete processing and training run. No dataset redistribution rights are implied by this code repository.

## Limitations

- UMN has 11 sequences; risk labels are derived from transition boundaries and may not represent independently annotated crowd danger.
- The sequence-level split is not a fully independent real-world or cross-dataset validation.
- The untouched test set contains 89 false positives at threshold 0.5.
- ShanghaiTech source data and authoritative Part A/B benchmark results are absent.
- Some CSRNet scripts use legacy directory/import assumptions; the entire project is not yet a one-command, clean-clone reproduction.
- No real-time service, alerting system, or operational safety validation is implemented.

## Future work

1. Document authorized dataset sources, versions, checksums, and exact preprocessing steps.
2. Resolve legacy paths and missing dependencies; add a single configurable pipeline entry point and setup checks.
3. Add small automated tests for feature alignment, sequence splitting, normalization leakage, and window generation.
4. Re-run CSRNet and risk-model experiments from clean environments and preserve reproducible configurations and logs.
5. Validate with independently annotated events and external datasets; use splits that test generalization across scenes and time.
6. Calibrate risk scores and define an explicit false-positive/false-negative policy before considering any operational use.
7. Only after independent validation, investigate a monitored inference/demo application.

## Suggested next steps for contributors

- Confirm dataset and pretrained-weight access before running data-dependent stages.
- Review `PROJECT_AUDIT_REPORT.md` for detailed findings, caveats, and the recorded evaluation breakdown.
- Keep newly generated large data and model artifacts out of ordinary Git commits; use an approved artifact store if sharing them is necessary.
