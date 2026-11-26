# Crowdrisk / AI-Based Crowd Risk Prediction: Project Audit Report

## Scope and evidence

This report uses the direct project directory and `prompt.txt`. It does not assume details not supported by files or the prompt. It distinguishes:

- **Verified**: present in the directory or directly stated by a script/output.
- **Inferred**: reasonable from code and filenames, but not fully documented.
- **Unknown**: absent or unverifiable.

The current directory is **not a clean reproducible archive**: it contains UMN/Mall artifacts and executable UMN scripts, but the referenced ShanghaiTech source dataset and some legacy `models/` and `scripts/` directories are absent.

## 1. Project overview

### 1.1 Objective

The implemented objective is to estimate crowd density and motion from video, fuse density and optical-flow features, and classify each 16-frame temporal window as normal or risk. Risk labels in UMN are derived from the known abnormal-start point of each annotated sequence, not from an independent human risk label.

### 1.2 Implemented pipeline

1. Extract UMN frames from `Crowd-Activity-All.avi`.
2. Assign frame-level NORMAL/RISK labels from eleven sequence transition points.
3. Estimate density/count using a CSRNet model.
4. Compute dense optical-flow and derived motion features with Farneback optical flow.
5. Fuse CSRNet count features with motion features.
6. Split UMN at sequence level into TRAIN, VAL, and untouched TEST.
7. Fit `StandardScaler` on training frames only, then transform train/validation/test.
8. Generate 16-frame windows with stride 4; use the final frame's label as the window label.
9. Train a one-layer LSTM, select the checkpoint by validation RISK F1, evaluate validation separately, then evaluate the untouched test.
10. Analyze thresholds and test false positives/errors.

### 1.3 Technologies

- Python, PyTorch, TorchVision, OpenCV, NumPy, Pandas, SciPy, scikit-learn, Matplotlib
- CSRNet with VGG16 pretrained frontend
- Farneback dense optical flow
- LSTM sequence classifier
- Adam, MSE/SmoothL1 CSRNet losses, weighted CrossEntropy for LSTM
- macOS MPS device is supported by the LSTM training/evaluation scripts

### 1.4 Incomplete or unverified areas

- ShanghaiTech Part A/B source datasets are not present.
- CSRNet training scripts reference dataset/directory layouts that are absent or may be legacy (`models/`, `scripts/`, `mall_dataset copy/`).
- A complete Part A/B benchmark result set is not present; only the Mall cross-dataset result and UMN validation data are available.
- No deployed real-time inference service or stampede-prevention alert system is implemented.
- The system is a sequence/window classifier, not a proven real-world emergency warning system.

## 2. Dataset audit

### UMN Crowd Activity

- **Source file:** `datasets/UMN/Crowd-Activity-All.avi`
- **Purpose:** frame extraction, CSRNet and optical-flow feature validation, and final RISK/LSTM dataset.
- **Frames:** 7,739 usable frames across 11 sequences.
- **Label distribution:** 5,983 NORMAL (77.31%) and 1,756 RISK (22.69%) frames.
- **Scenes:** Lawn sequences 1-2, Indoor sequences 3-8, Plaza sequences 9-11.
- **Exclusions:** No sequence was excluded from the official frame-level dataset or from the official test split. A later separate diagnostic evaluation excluded sequence 11.
- **Split:** sequence 1, 3-6, and 8 TRAIN; sequence 2 and 7 VAL; sequence 9-11 TEST.

| Split | Sequences | Frames | NORMAL | RISK |
|---|---|---:|---:|---:|
| TRAIN | 1, 3, 4, 5, 6, 8 | 3,874 | 2,746 | 1,128 |
| VAL | 2, 7 | 1,723 | 1,399 | 324 |
| TEST | 9, 10, 11 | 2,142 | 1,838 | 304 |

**Important:** this is sequence-wise splitting, not complete scene-wise splitting. The split is scene-separated in practice (Plaza is all test), but it is implemented and verified by sequence membership. The split does not group every scene identically: Lawn, Indoor, and Plaza have nonidentical train/validation/test allocations.

### UMN sequence boundaries

| Seq | Scene | Frames | Abnormal start | Local NORMAL/RISK |
|---:|---|---:|---:|---|
| 1 | Lawn | 625 | 484 | 484 / 141 |
| 2 | Lawn | 828 | 665 | 665 / 163 |
| 3 | Indoor | 549 | 303 | 303 / 246 |
| 4 | Indoor | 685 | 563 | 563 / 122 |
| 5 | Indoor | 769 | 492 | 492 / 277 |
| 6 | Indoor | 579 | 450 | 450 / 129 |
| 7 | Indoor | 895 | 734 | 734 / 161 |
| 8 | Indoor | 667 | 454 | 454 / 213 |
| 9 | Plaza | 658 | 551 | 551 / 107 |
| 10 | Plaza | 677 | 570 | 570 / 107 |
| 11 | Plaza | 807 | 717 | 717 / 90 |

### Mall dataset

- **Verified local contents:** `datasets/mall/frames/` contains 2,000 sequential `seq_*` JPG images plus `demo.m` and legacy metadata/cache files.
- **Purpose:** cross-dataset CSRNet count evaluation.
- **Preprocessing/evaluation:** 2,000 images evaluated against available Mall ground-truth counts, with part-A predictions exported.
- **Exclusions:** Unknown exact annotation availability and whether any source annotations were omitted. The 2,000 evaluated images are confirmed.

### ShanghaiTech

- **Purpose:** train/evaluate CSRNet Part A and Part B variants.
- **Verified:** CSRNet scripts and four CSRNet checkpoints refer to ShanghaiTech Part A/B.
- **Not present locally:** source images, density maps, split manifests, or complete training artifacts. Exact official split/metrics cannot be reconstructed from the checked-out project.

## 3. Temporal data

- Feature dimensions: 8.
- Features: `count`, `delta_count`, `mean_magnitude`, `motion_ratio`, `mean_acceleration`, `mean_divergence`, `scene_change`, `motion_entropy`.
- Window size: 16 frames.
- Stride: 4 frames.
- Window label: label of the window's final frame.
- StandardScaler: fitted only from TRAIN frame rows, then applied to train, validation, and test.
- Windows:

| Split | X shape | Normal | Risk | Total |
|---|---|---:|---:|---:|
| TRAIN | (948, 16, 8) | 666 | 282 | 948 |
| VAL | (424, 16, 8) | 343 | 81 | 424 |
| TEST | (525, 16, 8) | 449 | 76 | 525 |

## 4. Model implementations

### CSRNet

Both project variants use a CSRNetB architecture:

- VGG16 ImageNet pretrained frontend loaded through the first 23 VGG feature modules.
- Backend: 512 -> 512 -> 512 -> 256 -> 128 -> 64 convolution channels, dilated rate 2.
- Output: 1x1 convolution producing one density channel.

Part A and Part B scripts use MSE density loss and an additional count-loss term. Confirmed Part A/Part B configuration fields include Adam, gradient clipping, EMA, AMP on CUDA, count-loss weight 0.1, batch size 1, 300 maximum epochs, 30-epoch early stopping, pretrained VGG16, and validation-MAE checkpointing. Part-A and Part-B scripts contain potentially legacy imports for absent `models/` and `scripts/` packages.

No CSRNet ShanghaiTech Part A/B training log or official test metrics are present outside the scripts/checkpoints. Mall evaluation is available.

### Optical flow

The UMN script uses OpenCV Farneback parameters:

- Pyramid scale: 0.5
- Levels: 3
- Window size: 15
- Iterations: 3
- Poly-N: 5
- Poly sigma: 1.2
- Motion threshold: magnitude > 1.0
- Entropy histogram bins: 32

UMN optical flow extracts mean/std/max magnitude, mean angle, mean dx/dy, motion ratio, mean acceleration, mean absolute divergence, SSIM-derived scene change, and motion entropy. The fusion uses the eight feature columns listed above.

### LSTM

- Input: `(16, 8)`
- LSTM: 1 layer, hidden size 32
- LSTM dropout: 0.20
- Dense: 32 -> 16 -> 2
- Dense dropout: 0.10
- Final time-step output
- CrossEntropy/weighted class loss
- Adam, learning rate 0.001, weight decay 0.0001
- Batch size 16
- Maximum 50 epochs
- Seed 42
- Gradient clipping max norm 1.0
- Early stopping patience 8
- ReduceLROnPlateau patience 3, factor 0.5, minimum learning rate 1e-5
- Checkpoint metric: validation RISK F1
- Device: MPS was used in the recorded run

## 5. Training history and results

### LSTM training

The training history covers 18 recorded epochs. Best validation RISK F1 occurred at **epoch 10**:

- Validation accuracy: 0.9811320754716981
- RISK precision: 0.9397590361445783
- RISK recall: 0.9629629629629629
- RISK F1: 0.9512195121951219
- Confusion matrix: TN 338, FP 5, FN 3, TP 78

The final independent validation metrics reproduce the epoch-10 result.

### Official untouched UMN test

At default threshold 0.5:

- 525 windows
- Accuracy: 0.8304761904761905
- RISK precision: 0.46060606060606063
- RISK recall: 1.0
- RISK F1: 0.6307053941908713
- ROC-AUC: 0.989538154964248
- PR-AUC: 0.9459075885022656
- TN 360, FP 89, FN 0, TP 76

This test does not mean the model has uniformly strong discrimination: it is highly sensitive but produces many false positives.

### Validation threshold analysis

The 0.5 validation baseline is TN 338, FP 5, FN 3, TP 78. The best-F1 validation threshold is approximately **0.67**:

- Accuracy: 0.9882075471698113
- Precision: 0.9871794871794872
- Recall: 0.9506172839506173
- F1: 0.9685534591194969
- TN 342, FP 1, FN 4, TP 77

The threshold CSV and summary are validation-only. The official test result above remains at threshold 0.5 and should not be replaced by a threshold chosen from validation.

### Restricted diagnostic test excluding sequence 11

This is **not** the official test:

- Sequence 11 excluded
- Test sequences 9-10
- 327 windows
- Accuracy: 0.908256880733945
- Precision: 0.6428571428571429
- Recall: 1.0
- F1: 0.782608695652174
- ROC-AUC: 0.9974901641568308
- PR-AUC: 0.9860832091135336
- TN 243, FP 30, FN 0, TP 54

### False-positive analysis

The official test has 89 false positives and no false negatives. All listed false positives occur before a detected transition in the error-analysis summary:

- Sequence 9: 11 false positives
- Sequence 10: 19 false positives
- Sequence 11: 59 false positives
- Mean false-positive risk probability: 0.8960035443305969
- Median: 0.9940190315246498
- Mean and median distance to transition: 374.775 and 474 frames

Thus, the model frequently predicts risk well before the UMN abnormal transition. The 89 false positives may include windows whose features resemble later-risk windows before the official boundary, making transition labels noisy for early-warning interpretation.

### CSRNet/Mall

Mall cross-dataset evaluation for 2,000 images:

- Mean ground-truth count: 31.1575
- Mean predicted count: 24.791139444351195
- MAE: 6.593906852722168
- MSE: 62.840859530965695
- RMSE: 7.92722268710585

No official ShanghaiTech Part A/B metric is available in the directory.

## 6. Chronological implementation walkthrough

### Video preprocessing

`extract_umn_frames.py` reads the UMN AVI and writes UMN frames. `inspect_umn.py` creates metadata/timelines for boundary inspection.

### Labels and split

`create_umn_labels.py` creates one row per frame and assigns NORMAL/RISK from known abnormal-start points. `create_umn_split.py` assigns sequences 1/3-6/8 to train, 2/7 to validation, and 9-11 to test.

### CSRNet feature extraction

Part-A and Part-B scripts load models and produce count/density features. UMN extraction scripts create CSRNet-A and CSRNet-B frame feature CSVs.

### Optical flow

`optical_flow_umn.py` reads consecutive frames by sequence, runs Farneback, and exports 11 motion features plus label. The script produces mean/std/max magnitude, direction components, motion ratio, acceleration, divergence, scene change, and entropy.

### Feature fusion

`build_umn_feature_fusion.py` merges CSRNet-A count and frame-level optical-flow features, producing `count`, `delta_count`, seven motion-derived/fused fields, and label.

### Normalization

`normalize_umn_features.py` validates split coverage and frame alignment, fits `StandardScaler` on train frames only, and writes normalized features.

### Windows

`create_umn_temporal_windows.py` creates 16-frame windows with stride 4 and final-frame labels. It validates sequence lengths and prevents sequence overlap in the split.

### LSTM

`train_risk_lstm.py` performs weighted/early-stopped training and saves the best validation-Risk-F1 checkpoint. `evaluate_lstm_validation.py` evaluates the checkpoint independently on validation. `evaluate_lstm_test.py` evaluates the untouched test. Threshold and error scripts evaluate validation/test behavior.

## 7. Verified file inventory

### Essential scripts

| File | Purpose |
|---|---|
| `Finaltraining/RiskModel/extract_umn_frames.py` | Extract UMN frames |
| `Finaltraining/RiskModel/create_umn_labels.py` | Create frame labels |
| `Finaltraining/RiskModel/create_umn_split.py` | Sequence-wise split |
| `Finaltraining/OpticalFlow/optical_flow_umn.py` | UMN motion features |
| `Finaltraining/CSRNetFeatures/extract_umn_csrnet_features.py` | UMN CSRNet-A features |
| `Finaltraining/Fusion/build_umn_feature_fusion.py` | Fuse CSRNet-A and motion |
| `Finaltraining/RiskModel/normalize_umn_features.py` | Train-fitted scaling |
| `Finaltraining/RiskModel/create_umn_temporal_windows.py` | 16x8 window tensors |
| `Finaltraining/RiskModel/train_risk_lstm.py` | Train LSTM |
| `Finaltraining/RiskModel/evaluate_lstm_validation.py` | Independent validation |
| `Finaltraining/RiskModel/evaluate_lstm_test.py` | Official untouched test |

### Important supporting scripts

- UMN CSRNet-B extraction and Part-B train/test/evaluation scripts
- Mall CSRNet Part-A/B evaluation scripts
- Optical-flow general analysis script
- Fusion script for Mall/generic data
- `process_umn.py`, `validate_optical_flow.py`, `inspect_umn.py`
- Threshold and error-analysis scripts
- `create_umn_labels.py`, split and windows scripts

### Essential artifacts

- `datasets/UMN/Crowd-Activity-All.avi`
- `datasets/UMN/frames/`
- `outputs/umn_risk/labels/umn_frame_labels.csv`
- `outputs/umn_risk/labels/umn_sequence_info.csv`
- `outputs/umn_risk/splits/umn_scene_split.csv`
- `outputs/umn_risk/csrnet/umn_csrnet_features.csv`
- `outputs/umn_risk/optical_flow/umn_optical_flow_features.csv`
- `outputs/umn_risk/feature_fusion/umn_cmn_fused_features_A.csv`
- `outputs/umn_risk/normalized/umn_normalized_features_A.csv`
- `outputs/umn_risk/normalized/scaler_A.pkl`
- `outputs/umn_risk/temporal/*.npy`
- `outputs/umn_risk/temporal/window_metadata.csv`
- `outputs/umn_risk/lstm/best_lstm_model.pth`
- `outputs/umn_risk/lstm/training_config.json`
- `outputs/umn_risk/lstm/training_history.csv`
- Official test/validation/threshold JSON and CSV artifacts

### Optional/reproducibility artifacts

- Training curves, confusion matrices, ROC/PR curves
- Transition plots and validation diagnostics
- Optical-flow graph outputs
- Mall annotated images
- CSRNet checkpoints and latest checkpoints
- Intermediate density maps and counts
- Inspection timelines and metadata

### Redundant or uncertain

- `outputs/umn_risk/csrnet/partB/umn_csrnet_features_partB.csv` is an alternative CSRNet variant, not the primary CSRNet-A fusion unless explicitly tested.
- `test_no_seq11` files are diagnostic subset outputs and must not be confused with official test.
- Old latest CSRNet checkpoints may coexist with best checkpoints.
- Duplicate/general optical-flow and Mall scripts may be superseded by UMN-specific versions.
- Files in `__pycache__`, `.DS_Store`, and `Thumbs.db` are caches/OS artifacts.
- The `.venv/` directory is environment-specific and should not be committed or sent for code audit.

## 8. Final folder structure recommendation

```text
final-project/
  datasets/
    UMN/
      Crowd-Activity-All.avi
      frames/
    mall/
      frames/
      demo.m
  src/
    csrnet/
    optical_flow/
    fusion/
    risk_lstm/
  checkpoints/
  outputs/
    umn_risk/
      labels/
      splits/
      csrnet/
      optical_flow/
      feature_fusion/
      normalized/
      temporal/
      lstm/
    mall/
  requirements.txt
  PROJECT_AUDIT_REPORT.md
```

Because exact folders and scripts may be reorganized later, this is a proposed clean structure rather than a verified current structure.

## 9. Resume-ready summary

### 2-3 line description

Built an AI-based crowd-risk experiment combining CSRNet density estimation and Farneback optical-flow motion features, fused across 16-frame temporal windows and classified with an LSTM on UMN sequences. Implemented sequence-wise train/validation/test splitting, train-only feature scaling, checkpoint selection by validation RISK F1, and independent test/threshold/error analysis.

### Bullet points

- Developed a sequence-aware crowd-risk pipeline using CSRNet, dense optical flow, and an 8-feature LSTM over UMN's 11 sequences.
- Prevented split leakage by assigning complete sequences to train/validation/test and fitting `StandardScaler` only on training frames.
- Trained a 32-unit LSTM with 16-frame windows and stride 4; achieved 98.11% validation accuracy and 0.9512 RISK F1 at epoch 10.
- Evaluated the untouched test set at 0.8305 accuracy, 1.0000 RISK recall, 0.6307 RISK F1, 0.9895 ROC-AUC, and 0.9459 PR-AUC.
- Cross-evaluated CSRNet on 2,000 Mall images and measured MAE 6.5939 and RMSE 7.9272.

### Claims to avoid

- Real-time, deployed, or production crowd stampede prevention
- Official strong performance on ShanghaiTech unless source split/metrics are added
- Zero false positives or a fully solved early-warning model
- Scene-wise splitting; the verified split is sequence-wise
- Test threshold tuning; thresholds were analyzed on validation
- UMN RISK as confirmed ground-truth crowd danger; it is transition-derived labeling

## 10. Interview answers

- **Why CSRNet?** It is a density-estimation architecture suited to weak count supervision and was already trained for ShanghaiTech/Mall-style crowd counting.
- **Why ShanghaiTech and UMN?** ShanghaiTech trains the CSRNet density regressor; UMN supplies known abnormal transitions and short sequences for risk-feature experiments.
- **Why optical flow?** Density may remain low or stable while crowd behavior changes, so motion is a complementary signal.
- **Why these eight features?** Count and count change quantify density change; four/derived motion fields quantify magnitude, spread, acceleration, divergence, scene change, and entropy. All are present in the UMN fusion CSV.
- **Why LSTM?** Windows encode chronological motion and density; an LSTM can learn temporal dependencies that independent frame classifiers cannot represent.
- **How were windows generated?** 16 normalized frames, stride 4, sequence-local; label is the final frame.
- **How was leakage prevented?** Complete sequences are assigned once, and the scaler is fit only on train frames. No overlapping train/validation/test sequences are confirmed.
- **Why did validation differ from test?** Test sequences are more difficult; test has 89 normal-window false positives and much lower precision while recall remains perfect.
- **Why false positives?** Sequence 11 alone has 59; error analysis suggests the model predicts risk before the formal transition boundary and can treat pre-transition motion as abnormal.
- **Limitations?** Small UMN dataset, arbitrary transition boundaries, no external real-world validation, potentially weak CSRNet supervision, false-positive-heavy test behavior, and no deployment.
- **Next steps?** Add external datasets, true event annotations, stronger scene-aware splits, uncertainty calibration, threshold policy for operational recall/precision, and independent time-based replay testing.

## 11. Upload and exclusion lists

### Upload for a full code audit

- `Finaltraining/` all Python scripts
- `configs/paths.py`
- `requirements.txt`
- `outputs/umn_risk/labels/umn_frame_labels.csv`
- `outputs/umn_risk/labels/umn_sequence_info.csv`
- `outputs/umn_risk/splits/umn_scene_split.csv`
- `outputs/umn_risk/feature_fusion/umn_cmn_fused_features_A.csv`
- `outputs/umn_risk/normalized/scaler_A.pkl`
- `outputs/umn_risk/normalized/umn_normalized_features_A.csv`
- `outputs/umn_risk/temporal/window_metadata.csv`
- all train/val/test temporal `.npy`
- LSTM config/history/test/validation/threshold/error JSON/CSV
- CSRNet/Mall metrics and checkpoints
- `prompt.txt`

### Safe to exclude initially

- `.venv/`
- `__pycache__/`
- `.DS_Store`, `Thumbs.db`
- Most per-frame transition plot PNGs
- redundant `test_no_seq11` outputs if official test is the focus
- duplicate intermediate optical-flow visualizations
- old/latest checkpoints after best/checkpoint provenance is verified

Do not exclude binary checkpoints or normalized temporal arrays until their reproducibility and dependencies are verified.

## 12. Information still requiring verification

1. Exact original ShanghaiTech Part A/B source paths and train/validation/test splits.
2. Complete CSRNet training logs and official Part A/B test metrics.
3. The origin and exact schema of Mall ground-truth counts.
4. Whether the UMN sequence boundary labels match the official UMN convention.
5. Whether any UMN frames or original sequences are intentionally omitted.
6. Whether the four CSRNet scripts in the directory are latest or legacy.
7. Whether missing `models/`, `scripts/`, and density directories were outside this checked-out folder or deleted.
8. Exact number of training epochs and all CSRNet Part A/B hyperparameters actually used.
