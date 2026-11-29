"""Validate raw vs temporal alert confirmation across Part A and Part B on UMN."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crowdrisk.alert_policy import AlertConfirmationPolicy
from crowdrisk.models import RiskLSTM, _extract_state_dict

FPS = 30.0
STRIDE = 4


def load_model(path: Path) -> RiskLSTM:
    m = RiskLSTM()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m.load_state_dict(_extract_state_dict(ckpt))
    m.eval()
    return m


def evaluate_policy(
    X: np.ndarray,
    y: np.ndarray,
    meta_df: pd.DataFrame,
    probs: np.ndarray,
    entry_thr: float,
    exit_thr: float,
    confirm_sec: float,
    recovery_sec: float,
) -> dict:
    """Evaluate window-level metrics, false alerts/min, and abnormal detection delay."""
    preds = []
    false_alert_episodes = 0
    delays_frames = []

    for seq_id, idxs in meta_df.groupby("sequence_id").groups.items():
        idxs = sorted(idxs)
        policy = AlertConfirmationPolicy(
            entry_threshold=entry_thr,
            exit_threshold=exit_thr,
            confirm_duration_sec=confirm_sec,
            recovery_duration_sec=recovery_sec,
        )
        prev_confirmed = "NORMAL"
        seq_first_true_risk_end = None
        seq_first_pred_risk_end = None

        for i in idxs:
            end_frame = int(meta_df.loc[i, "end_frame"])
            t_sec = end_frame / FPS
            snap = policy.update(float(probs[i]), t_sec, is_new_eval=True)
            is_risk = 1 if snap.status == "RISK" else 0
            preds.append((i, is_risk))

            if y[i] == 1 and seq_first_true_risk_end is None:
                seq_first_true_risk_end = end_frame
            if is_risk == 1 and y[i] == 0 and prev_confirmed != "RISK":
                false_alert_episodes += 1
            if y[i] == 1 and is_risk == 1 and seq_first_pred_risk_end is None:
                seq_first_pred_risk_end = end_frame
            prev_confirmed = snap.status

        if seq_first_true_risk_end is not None and seq_first_pred_risk_end is not None:
            delays_frames.append(max(0, seq_first_pred_risk_end - seq_first_true_risk_end))

    preds.sort(key=lambda t: t[0])
    y_pred = np.array([p[1] for p in preds], dtype=np.int64)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    normal_minutes = (len(y[y == 0]) * STRIDE / FPS) / 60.0
    false_alerts_per_min = false_alert_episodes / normal_minutes if normal_minutes > 0 else 0.0
    mean_delay_s = float(np.mean(delays_frames) / FPS) if delays_frames else float("nan")

    return {
        "fpr": round(fpr, 4),
        "prec": round(precision_score(y, y_pred, zero_division=0), 4),
        "rec": round(recall_score(y, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y, y_pred, zero_division=0), 4),
        "fp": int(fp),
        "fn": int(fn),
        "false_alerts_per_min": round(false_alerts_per_min, 2),
        "mean_delay_s": round(mean_delay_s, 3),
    }


def main() -> None:
    meta_a = pd.read_csv(ROOT / "outputs/umn_risk/temporal/window_metadata.csv")
    meta_b = pd.read_csv(ROOT / "outputs/umn_risk/temporal_partB/window_metadata.csv")
    lstm_a = load_model(ROOT / "outputs/umn_risk/lstm/best_lstm_model.pth")
    lstm_b = load_model(ROOT / "outputs/umn_risk/lstm_partB/best_lstm_model_partB.pth")

    for sp in ("VAL", "TEST"):
        Xa = np.load(ROOT / f"outputs/umn_risk/temporal/{sp.lower()}_X.npy")
        ya = np.load(ROOT / f"outputs/umn_risk/temporal/{sp.lower()}_y.npy")
        ma = meta_a[meta_a["split"] == sp].reset_index(drop=True)
        with torch.inference_mode():
            pa = torch.softmax(lstm_a(torch.from_numpy(Xa)), dim=1)[:, 1].numpy()

        Xb = np.load(ROOT / f"outputs/umn_risk/temporal_partB/{sp.lower()}_X.npy")
        yb = np.load(ROOT / f"outputs/umn_risk/temporal_partB/{sp.lower()}_y.npy")
        mb = meta_b[meta_b["split"] == sp].reset_index(drop=True)
        with torch.inference_mode():
            pb = torch.softmax(lstm_b(torch.from_numpy(Xb)), dim=1)[:, 1].numpy()

        print(f"\n=== {sp} Comparison: Raw vs Temporal Confirmation ===")
        configs = [
            ("Part A Raw @ 0.50", ma, ya, pa, 0.50, 0.50, 0.0, 0.0),
            ("Part A Raw @ 0.67", ma, ya, pa, 0.67, 0.67, 0.0, 0.0),
            ("Part A Confirm (0.67->0.45, 0.5s)", ma, ya, pa, 0.67, 0.45, 0.50, 1.0),
            ("Part A Confirm (0.67->0.45, 0.8s)", ma, ya, pa, 0.67, 0.45, 0.80, 1.0),
            ("Part B Matched Raw @ 0.50", mb, yb, pb, 0.50, 0.50, 0.0, 0.0),
            ("Part B Matched Confirm (0.67->0.45, 0.8s)", mb, yb, pb, 0.67, 0.45, 0.80, 1.0),
        ]
        for label, mdf, yy, pp, e_t, x_t, c_s, r_s in configs:
            res = evaluate_policy(mdf, yy, mdf, pp, e_t, x_t, c_s, r_s)
            print(f"  {label:40s} -> {res}")


if __name__ == "__main__":
    main()
