"""Reusable session-split retraining pipeline for custom CrowdRisk recordings.

Reads datasets/custom/manifest.csv, extracts 8-feature sequences using the
chosen CSRNet variant (matching deployment inference_width), optionally blends
with original UMN training/validation sequences, splits strictly by session_id
(preventing overlapping-window leakage), fits a new StandardScaler on TRAIN
frames only, and trains a separate custom RiskLSTM under outputs/custom_risk/.

Original Part A and Part B checkpoints/outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdrisk.features import FEATURE_COLUMNS, compute_optical_flow_features
from crowdrisk.models import RiskLSTM, load_model_bundle

WINDOW_SIZE = 16
STRIDE = 4


def extract_clip_features(
    clip_path: Path,
    session_id: str,
    label: str,
    bundle,
    max_inference_width: int = 320,
) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open clip: {clip_path}")

    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=bundle.device, dtype=torch.float32).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=bundle.device, dtype=torch.float32).view(1, 3, 1, 1)

    prev_c = prev_g = prev_f = None
    rows = []
    fid = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            h, w = frame.shape[:2]
            if max_inference_width > 0 and w > max_inference_width:
                infer = cv2.resize(
                    frame,
                    (max_inference_width, max(16, int(round(h * max_inference_width / float(w))))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                infer = frame

            rgb = cv2.cvtColor(infer, cv2.COLOR_BGR2RGB)
            xt = (
                torch.from_numpy(rgb)
                .to(bundle.device, dtype=torch.float32)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .div_(255.0)
                .sub_(norm_mean)
                .div_(norm_std)
            )
            with torch.inference_mode():
                cnt = float(bundle.csrnet(xt).squeeze().detach().cpu().sum().item())
            dcnt = 0.0 if prev_c is None else cnt - prev_c
            prev_c = cnt

            gray = cv2.cvtColor(infer, cv2.COLOR_BGR2GRAY)
            fl, mf = compute_optical_flow_features(prev_g, gray, prev_f)
            prev_g = gray
            if fl is not None:
                prev_f = fl

            rows.append(
                {
                    "sequence_id": session_id,
                    "frame_id": fid,
                    "count": cnt,
                    "delta_count": dcnt,
                    "mean_magnitude": mf["mean_magnitude"],
                    "motion_ratio": mf["motion_ratio"],
                    "mean_acceleration": mf["mean_acceleration"],
                    "mean_divergence": mf["mean_divergence"],
                    "scene_change": mf["scene_change"],
                    "motion_entropy": mf["motion_entropy"],
                    "label": label,
                }
            )
            fid += 1
    finally:
        cap.release()

    return pd.DataFrame(rows)


def build_windows(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X_list, y_list = [], []
    for _, sdf in df.groupby("sequence_id"):
        sdf = sdf.sort_values("frame_id").reset_index(drop=True)
        feats = sdf[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        labels = (sdf["label"] == "RISK").to_numpy(dtype=np.int64)
        for s in range(0, len(sdf) - WINDOW_SIZE + 1, STRIDE):
            X_list.append(feats[s : s + WINDOW_SIZE])
            y_list.append(labels[s + WINDOW_SIZE - 1])
    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain RiskLSTM on custom labeled recordings.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "datasets/custom/manifest.csv")
    parser.add_argument("--csrnet-variant", choices=["partA", "partB"], default="partB")
    parser.add_argument("--max-inference-width", type=int, default=320)
    parser.add_argument("--include-umn", action="store_true", help="Include original UMN TRAIN/VAL sequences")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/custom_risk")
    args = parser.parse_args()

    if not args.manifest.is_file():
        raise FileNotFoundError(
            f"Custom manifest not found at {args.manifest}. Record or register clips with scripts/record_custom_clips.py first."
        )

    manifest = pd.read_csv(args.manifest)
    if manifest["session_id"].nunique() < 2:
        raise ValueError("Need at least 2 distinct session_ids to create leakage-free train/val splits.")

    bundle = load_model_bundle(ROOT, csrnet_variant=args.csrnet_variant)
    clip_dfs = []
    for _, row in manifest.iterrows():
        cp = Path(row["clip_path"])
        if not cp.is_absolute():
            cp = ROOT / cp
        clip_dfs.append(
            extract_clip_features(
                cp, str(row["session_id"]), str(row["label"]), bundle, args.max_inference_width
            )
        )
    custom_df = pd.concat(clip_dfs, ignore_index=True)

    # Session-level split (zero overlapping windows across splits)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, val_idx = next(gss.split(custom_df, groups=custom_df["sequence_id"]))
    custom_df.loc[train_idx, "split"] = "TRAIN"
    custom_df.loc[val_idx, "split"] = "VAL"

    if args.include_umn:
        fused_file = (
            ROOT / "outputs/umn_risk/feature_fusion/umn_cmn_fused_features_B.csv"
            if args.csrnet_variant == "partB"
            else ROOT / "outputs/umn_risk/feature_fusion/umn_cmn_fused_features_A.csv"
        )
        split_df = pd.read_csv(ROOT / "outputs/umn_risk/splits/umn_scene_split.csv")
        umn = pd.read_csv(fused_file).merge(
            split_df[["sequence_id", "frame_id", "split"]], on=["sequence_id", "frame_id"]
        )
        umn = umn[umn["split"].isin(["TRAIN", "VAL"])].copy()
        umn["sequence_id"] = "umn_" + umn["sequence_id"].astype(str)
        all_df = pd.concat([umn[custom_df.columns], custom_df], ignore_index=True)
    else:
        all_df = custom_df

    scaler = StandardScaler()
    scaler.fit(all_df.loc[all_df["split"] == "TRAIN", FEATURE_COLUMNS])
    all_df[FEATURE_COLUMNS] = scaler.transform(all_df[FEATURE_COLUMNS])

    tr_X, tr_y = build_windows(all_df[all_df["split"] == "TRAIN"])
    va_X, va_y = build_windows(all_df[all_df["split"] == "VAL"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / f"scaler_custom_{args.csrnet_variant}.pkl", "wb") as f:
        pickle.dump(scaler, f)

    pos = max(1, int((tr_y == 1).sum()))
    neg = max(1, int((tr_y == 0).sum()))
    weights = torch.tensor([(len(tr_y) / (2.0 * neg)), (len(tr_y) / (2.0 * pos))], dtype=torch.float32)

    model = RiskLSTM()
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(tr_X), torch.from_numpy(tr_y)), batch_size=16, shuffle=True)

    best_f1 = -1.0
    best_path = args.out_dir / f"best_lstm_custom_{args.csrnet_variant}.pth"
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.inference_mode():
            vp = torch.softmax(model(torch.from_numpy(va_X)), dim=1)[:, 1].numpy()
        preds = (vp >= 0.50).astype(int)
        f1 = f1_score(va_y, preds, zero_division=0)
        if f1 >= best_f1:
            best_f1 = f1
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "best_val_f1": best_f1, "csrnet_variant": args.csrnet_variant}, best_path)

    with open(args.out_dir / "custom_training_summary.json", "w") as f:
        json.dump(
            {
                "csrnet_variant": args.csrnet_variant,
                "train_windows": int(len(tr_y)),
                "val_windows": int(len(va_y)),
                "best_val_f1": float(best_f1),
                "checkpoint": str(best_path),
            },
            f,
            indent=2,
        )
    print(f"Custom training complete -> {best_path} (VAL F1={best_f1:.4f})")


if __name__ == "__main__":
    main()
