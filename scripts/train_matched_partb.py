"""Train and evaluate a matched CSRNet Part B RiskLSTM pipeline on UMN.

Preserves all original Part A artifacts untouched and writes Part B artifacts to
separate paths:
  - outputs/umn_risk/feature_fusion/umn_cmn_fused_features_B.csv
  - outputs/umn_risk/normalized/scaler_B.pkl
  - outputs/umn_risk/normalized/umn_normalized_features_B.csv
  - outputs/umn_risk/temporal_partB/
  - outputs/umn_risk/lstm_partB/best_lstm_model_partB.pth
"""

from __future__ import annotations

import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdrisk.features import FEATURE_COLUMNS
from crowdrisk.models import RiskLSTM

SEED = 42
WINDOW_SIZE = 16
STRIDE = 4
EXPECTED_SPLITS = {
    "TRAIN": {1, 3, 4, 5, 6, 8},
    "VAL": {2, 7},
    "TEST": {9, 10, 11},
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_matched_partb_data() -> tuple[pd.DataFrame, StandardScaler, dict]:
    csr_b_path = ROOT / "outputs/umn_risk/csrnet/partB/umn_csrnet_features_partB.csv"
    flow_path = ROOT / "outputs/umn_risk/optical_flow/umn_optical_flow_features.csv"
    split_path = ROOT / "outputs/umn_risk/splits/umn_scene_split.csv"

    csr_b = pd.read_csv(csr_b_path)
    flow = pd.read_csv(flow_path)
    split = pd.read_csv(split_path)

    fused = (
        csr_b[["sequence_id", "scene", "frame_id", "frame", "label", "count", "delta_count"]]
        .merge(
            flow[
                [
                    "sequence_id",
                    "frame_id",
                    "mean_magnitude",
                    "motion_ratio",
                    "mean_acceleration",
                    "mean_divergence",
                    "scene_change",
                    "motion_entropy",
                ]
            ],
            on=["sequence_id", "frame_id"],
            how="inner",
            validate="one_to_one",
        )
        .merge(
            split[["sequence_id", "frame_id", "split"]],
            on=["sequence_id", "frame_id"],
            how="inner",
            validate="one_to_one",
        )
        .sort_values(["sequence_id", "frame_id"])
        .reset_index(drop=True)
    )

    assert len(fused) == 7739, f"Expected 7739 fused rows, got {len(fused)}"
    for sp, exp_seqs in EXPECTED_SPLITS.items():
        actual = set(fused.loc[fused["split"] == sp, "sequence_id"])
        assert actual == exp_seqs, f"{sp} mismatch: {actual} != {exp_seqs}"

    fusion_dir = ROOT / "outputs/umn_risk/feature_fusion"
    fusion_dir.mkdir(parents=True, exist_ok=True)
    fused.to_csv(fusion_dir / "umn_cmn_fused_features_B.csv", index=False)

    # Fit StandardScaler ONLY on TRAIN frames
    scaler_B = StandardScaler()
    train_feats = fused.loc[fused["split"] == "TRAIN", FEATURE_COLUMNS]
    scaler_B.fit(train_feats)

    norm_df = fused.copy()
    norm_df[FEATURE_COLUMNS] = scaler_B.transform(fused[FEATURE_COLUMNS])

    norm_dir = ROOT / "outputs/umn_risk/normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)
    norm_df.to_csv(norm_dir / "umn_normalized_features_B.csv", index=False)
    with open(norm_dir / "scaler_B.pkl", "wb") as f:
        pickle.dump(scaler_B, f)

    # Create sequence-local 16-frame windows with stride 4
    splits_data = {"TRAIN": ([], []), "VAL": ([], []), "TEST": ([], [])}
    meta_rows = []
    for seq_id in sorted(fused["sequence_id"].unique()):
        sdf = norm_df[norm_df["sequence_id"] == seq_id].sort_values("frame_id").reset_index(drop=True)
        sp = str(sdf["split"].iloc[0])
        scene = str(sdf["scene"].iloc[0])
        feats = sdf[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        labels = (sdf["label"] == "RISK").to_numpy(dtype=np.int64)
        fids = sdf["frame_id"].to_numpy()
        for start in range(0, len(sdf) - WINDOW_SIZE + 1, STRIDE):
            end = start + WINDOW_SIZE
            splits_data[sp][0].append(feats[start:end])
            splits_data[sp][1].append(labels[end - 1])
            meta_rows.append(
                {
                    "sequence_id": int(seq_id),
                    "scene": scene,
                    "split": sp,
                    "start_frame": int(fids[start]),
                    "end_frame": int(fids[end - 1]),
                    "label": "RISK" if labels[end - 1] == 1 else "NORMAL",
                }
            )

    temp_dir = ROOT / "outputs/umn_risk/temporal_partB"
    temp_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for sp in ("TRAIN", "VAL", "TEST"):
        X = np.asarray(splits_data[sp][0], dtype=np.float32)
        y = np.asarray(splits_data[sp][1], dtype=np.int64)
        np.save(temp_dir / f"{sp.lower()}_X.npy", X)
        np.save(temp_dir / f"{sp.lower()}_y.npy", y)
        arrays[sp] = (X, y)
    pd.DataFrame(meta_rows).to_csv(temp_dir / "window_metadata.csv", index=False)
    return norm_df, scaler_B, arrays


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "threshold": float(threshold),
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "fpr": float(fpr),
        "precision_risk": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "recall_risk": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "f1_risk": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_and_evaluate() -> None:
    set_seed(SEED)
    _, scaler_B, arrays = build_matched_partb_data()
    train_X, train_y = arrays["TRAIN"]
    val_X, val_y = arrays["VAL"]
    test_X, test_y = arrays["TEST"]

    print(
        f"Part B windows -> TRAIN: {train_X.shape}, VAL: {val_X.shape}, TEST: {test_X.shape}"
    )

    device = torch.device("cpu")
    normal_cnt = int((train_y == 0).sum())
    risk_cnt = int((train_y == 1).sum())
    total_cnt = len(train_y)
    weights = torch.tensor(
        [total_cnt / (2.0 * normal_cnt), total_cnt / (2.0 * risk_cnt)],
        dtype=torch.float32,
        device=device,
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y)),
        batch_size=16,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_X), torch.from_numpy(val_y)),
        batch_size=16,
        shuffle=False,
    )

    model = RiskLSTM(
        input_size=8,
        hidden_size=32,
        dropout=0.20,
        dense_units=16,
        dense_dropout=0.10,
        num_classes=2,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
    )

    out_dir = ROOT / "outputs/umn_risk/lstm_partB"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_lstm_model_partB.pth"

    best_val_f1 = -1.0
    best_epoch = 0
    patience = 0
    history = []

    for epoch in range(1, 51):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        val_probs, val_targets = [], []
        val_loss = 0.0
        with torch.inference_mode():
            for xb, yb in val_loader:
                logits = model(xb)
                val_loss += criterion(logits, yb).item() * xb.size(0)
                val_probs.extend(torch.softmax(logits, dim=1)[:, 1].numpy())
                val_targets.extend(yb.numpy())

        m_val = compute_metrics(np.array(val_targets), np.array(val_probs), 0.50)
        history.append({"epoch": epoch, "val_loss": val_loss / len(val_y), **m_val})
        scheduler.step(m_val["f1_risk"])

        if m_val["f1_risk"] > best_val_f1:
            best_val_f1 = m_val["f1_risk"]
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_f1": best_val_f1,
                    "csrnet_variant": "partB",
                    "config": {
                        "window_size": WINDOW_SIZE,
                        "num_features": len(FEATURE_COLUMNS),
                        "lstm_units": 32,
                        "dropout": 0.20,
                        "dense_units": 16,
                        "dense_dropout": 0.10,
                    },
                },
                best_path,
            )
        else:
            patience += 1
            if patience >= 15:
                break

    # Load best Part B checkpoint for independent validation & test evaluation
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    with torch.inference_mode():
        val_probs = torch.softmax(model(torch.from_numpy(val_X)), dim=1)[:, 1].numpy()
        test_probs = torch.softmax(model(torch.from_numpy(test_X)), dim=1)[:, 1].numpy()

    val_050 = compute_metrics(val_y, val_probs, 0.50)
    # Threshold selection strictly on VAL (0.30..0.90 step 0.01)
    best_thr_row = max(
        (compute_metrics(val_y, val_probs, round(t, 2)) for t in np.arange(0.30, 0.901, 0.01)),
        key=lambda r: (r["f1_risk"], -r["fpr"]),
    )
    val_thr = best_thr_row["threshold"]

    test_050 = compute_metrics(test_y, test_probs, 0.50)
    test_val_thr = compute_metrics(test_y, test_probs, val_thr)

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    with open(out_dir / "validation_metrics.json", "w") as f:
        json.dump(
            {"best_epoch": best_epoch, "val_at_0_50": val_050, "val_best_f1": best_thr_row},
            f,
            indent=2,
        )
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(
            {"test_at_0_50": test_050, "test_at_val_best_f1_threshold": test_val_thr},
            f,
            indent=2,
        )

    print(f"\nBest Part B RiskLSTM checkpoint: epoch {best_epoch} (VAL F1={best_val_f1:.4f})")
    print("VAL  @ 0.50:", val_050)
    print(f"VAL  @ {val_thr:.2f} (best-F1):", best_thr_row)
    print("TEST @ 0.50:", test_050)
    print(f"TEST @ {val_thr:.2f} (val-selected):", test_val_thr)


if __name__ == "__main__":
    train_and_evaluate()
