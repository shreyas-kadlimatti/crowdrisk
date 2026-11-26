import os
import json

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

TEMPORAL_DIR = "outputs/umn_risk/temporal"
LSTM_DIR = "outputs/umn_risk/lstm"

VAL_X_PATH = os.path.join(
    TEMPORAL_DIR,
    "val_X.npy"
)

VAL_Y_PATH = os.path.join(
    TEMPORAL_DIR,
    "val_y.npy"
)

BEST_MODEL_PATH = os.path.join(
    LSTM_DIR,
    "best_lstm_model.pth"
)

CSV_OUTPUT_PATH = os.path.join(
    LSTM_DIR,
    "threshold_analysis.csv"
)

PLOT_OUTPUT_PATH = os.path.join(
    LSTM_DIR,
    "threshold_analysis.png"
)

SUMMARY_OUTPUT_PATH = os.path.join(
    LSTM_DIR,
    "threshold_analysis_summary.json"
)


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():

    DEVICE = torch.device("mps")

elif torch.cuda.is_available():

    DEVICE = torch.device("cuda")

else:

    DEVICE = torch.device("cpu")


# ============================================================
# MODEL
# EXACT SAME ARCHITECTURE USED DURING TRAINING
# ============================================================

class RiskLSTM(nn.Module):

    def __init__(
        self,
        input_size=8,
        hidden_size=32,
        num_layers=1,
        num_classes=2,
        dropout=0.20
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.fc1 = nn.Linear(
            hidden_size,
            16
        )

        self.relu = nn.ReLU()

        self.fc_dropout = nn.Dropout(
            0.10
        )

        self.fc2 = nn.Linear(
            16,
            num_classes
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        # Final timestep
        x = output[:, -1, :]

        x = self.dropout(x)

        x = self.fc1(x)

        x = self.relu(x)

        x = self.fc_dropout(x)

        x = self.fc2(x)

        return x


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    risk_probability,
    threshold
):

    y_pred = (
        risk_probability >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 10C - VALIDATION THRESHOLD ANALYSIS")
    print("=" * 70)

    print(f"\nDevice: {DEVICE}")

    print(
        "\nIMPORTANT:"
        "\nOnly VALIDATION data is used."
        "\nTEST data is completely untouched."
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    required_files = [
        VAL_X_PATH,
        VAL_Y_PATH,
        BEST_MODEL_PATH
    ]

    for path in required_files:

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"\nRequired file not found:\n{path}"
            )

    # --------------------------------------------------------
    # Load validation data
    # --------------------------------------------------------

    X_val = np.load(
        VAL_X_PATH
    )

    y_val = np.load(
        VAL_Y_PATH
    )

    print("\nValidation data:")

    print(
        f"X shape: {X_val.shape}"
    )

    print(
        f"y shape: {y_val.shape}"
    )

    # --------------------------------------------------------
    # Basic checks
    # --------------------------------------------------------

    assert X_val.ndim == 3

    assert X_val.shape[1] == 16

    assert X_val.shape[2] == 8

    assert len(X_val) == len(y_val)

    assert not np.isnan(X_val).any()

    assert not np.isinf(X_val).any()

    print(
        "Data shape check: PASS"
    )

    print(
        "NaN/Inf check: PASS"
    )

    normal_count = int(
        np.sum(y_val == 0)
    )

    risk_count = int(
        np.sum(y_val == 1)
    )

    print(
        f"Normal windows: {normal_count}"
    )

    print(
        f"Risk windows:   {risk_count}"
    )

    print(
        f"Total windows:  {len(y_val)}"
    )

    # --------------------------------------------------------
    # Convert to tensor
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_val,
        dtype=torch.float32
    ).to(DEVICE)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = RiskLSTM(
        input_size=8,
        hidden_size=32,
        num_layers=1,
        num_classes=2,
        dropout=0.20
    ).to(DEVICE)

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        checkpoint_epoch = checkpoint.get(
            "epoch",
            None
        )

    else:

        model.load_state_dict(
            checkpoint
        )

        checkpoint_epoch = None

    model.eval()

    print(
        "\nCheckpoint loading: PASS"
    )

    if checkpoint_epoch is not None:

        print(
            f"Checkpoint epoch: "
            f"{checkpoint_epoch}"
        )

    # --------------------------------------------------------
    # Get RISK probabilities
    # --------------------------------------------------------

    with torch.no_grad():

        logits = model(
            X_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    risk_probability = (
        probabilities[:, 1]
        .cpu()
        .numpy()
    )

    print(
        "\nRisk probability extraction: PASS"
    )

    print(
        f"Minimum RISK probability: "
        f"{risk_probability.min():.4f}"
    )

    print(
        f"Maximum RISK probability: "
        f"{risk_probability.max():.4f}"
    )

    print(
        f"Mean RISK probability: "
        f"{risk_probability.mean():.4f}"
    )

    # ========================================================
    # BASELINE AT 0.50
    # ========================================================

    baseline = calculate_metrics(
        y_val,
        risk_probability,
        0.50
    )

    print("\n" + "=" * 70)
    print("CURRENT BASELINE - THRESHOLD 0.50")
    print("=" * 70)

    print(
        f"Accuracy : {baseline['accuracy']:.4f}"
    )

    print(
        f"Precision: {baseline['precision']:.4f}"
    )

    print(
        f"Recall   : {baseline['recall']:.4f}"
    )

    print(
        f"F1       : {baseline['f1']:.4f}"
    )

    print(
        f"TN={baseline['tn']} "
        f"FP={baseline['fp']} "
        f"FN={baseline['fn']} "
        f"TP={baseline['tp']}"
    )

    # ========================================================
    # TEST MANY THRESHOLDS
    # ========================================================

    thresholds = np.arange(
        0.05,
        0.951,
        0.01
    )

    results = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            y_val,
            risk_probability,
            float(threshold)
        )

        results.append(
            metrics
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    import csv

    fieldnames = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "tn",
        "fp",
        "fn",
        "tp"
    ]

    with open(
        CSV_OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    # ========================================================
    # BEST F1 THRESHOLD
    # ========================================================

    best_f1_result = max(
        results,
        key=lambda x: (
            x["f1"],
            x["recall"],
            x["precision"]
        )
    )

    # ========================================================
    # BEST PRECISION WHILE PRESERVING
    # CURRENT VALIDATION RECALL
    # ========================================================

    baseline_recall = baseline[
        "recall"
    ]

    recall_preserving = [
        r
        for r in results
        if r["recall"] >= baseline_recall
    ]

    if len(recall_preserving) > 0:

        best_precision_preserving = max(
            recall_preserving,
            key=lambda x: (
                x["precision"],
                x["f1"],
                x["recall"]
            )
        )

    else:

        best_precision_preserving = None

    # ========================================================
    # PRINT BEST RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("BEST F1 THRESHOLD")
    print("=" * 70)

    print(
        f"Threshold: "
        f"{best_f1_result['threshold']:.2f}"
    )

    print(
        f"Accuracy : "
        f"{best_f1_result['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{best_f1_result['precision']:.4f}"
    )

    print(
        f"Recall   : "
        f"{best_f1_result['recall']:.4f}"
    )

    print(
        f"F1       : "
        f"{best_f1_result['f1']:.4f}"
    )

    print(
        f"TN={best_f1_result['tn']} "
        f"FP={best_f1_result['fp']} "
        f"FN={best_f1_result['fn']} "
        f"TP={best_f1_result['tp']}"
    )

    # ========================================================
    # RECALL-PRESERVING RESULT
    # ========================================================

    print("\n" + "=" * 70)
    print(
        "BEST PRECISION WHILE "
        "PRESERVING BASELINE RECALL"
    )
    print("=" * 70)

    print(
        f"Required recall: "
        f"{baseline_recall:.4f}"
    )

    if best_precision_preserving is not None:

        print(
            f"Threshold: "
            f"{best_precision_preserving['threshold']:.2f}"
        )

        print(
            f"Accuracy : "
            f"{best_precision_preserving['accuracy']:.4f}"
        )

        print(
            f"Precision: "
            f"{best_precision_preserving['precision']:.4f}"
        )

        print(
            f"Recall   : "
            f"{best_precision_preserving['recall']:.4f}"
        )

        print(
            f"F1       : "
            f"{best_precision_preserving['f1']:.4f}"
        )

        print(
            f"TN={best_precision_preserving['tn']} "
            f"FP={best_precision_preserving['fp']} "
            f"FN={best_precision_preserving['fn']} "
            f"TP={best_precision_preserving['tp']}"
        )

    else:

        print(
            "No threshold preserved "
            "the baseline recall."
        )

    # ========================================================
    # PLOT
    # ========================================================

    threshold_values = [
        r["threshold"]
        for r in results
    ]

    precision_values = [
        r["precision"]
        for r in results
    ]

    recall_values = [
        r["recall"]
        for r in results
    ]

    f1_values = [
        r["f1"]
        for r in results
    ]

    plt.figure(
        figsize=(9, 6)
    )

    plt.plot(
        threshold_values,
        precision_values,
        label="Precision"
    )

    plt.plot(
        threshold_values,
        recall_values,
        label="Recall"
    )

    plt.plot(
        threshold_values,
        f1_values,
        label="F1-score"
    )

    plt.axvline(
        0.50,
        linestyle="--",
        label="Current threshold = 0.50"
    )

    plt.axvline(
        best_f1_result["threshold"],
        linestyle=":",
        label=(
            f"Best F1 = "
            f"{best_f1_result['threshold']:.2f}"
        )
    )

    if best_precision_preserving is not None:

        plt.axvline(
            best_precision_preserving["threshold"],
            linestyle="-.",
            label=(
                "Recall-preserving "
                f"= "
                f"{best_precision_preserving['threshold']:.2f}"
            )
        )

    plt.xlabel(
        "RISK Probability Threshold"
    )

    plt.ylabel(
        "Metric Value"
    )

    plt.title(
        "LSTM Validation Threshold Analysis"
    )

    plt.ylim(
        0.0,
        1.05
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        PLOT_OUTPUT_PATH,
        dpi=200
    )

    plt.close()

    # ========================================================
    # SUMMARY JSON
    # ========================================================

    summary = {

        "validation_samples": int(
            len(y_val)
        ),

        "normal_windows": normal_count,

        "risk_windows": risk_count,

        "checkpoint_epoch": (
            int(checkpoint_epoch)
            if checkpoint_epoch is not None
            else None
        ),

        "baseline_threshold": 0.50,

        "baseline": baseline,

        "best_f1_threshold": (
            best_f1_result
        ),

        "baseline_recall": float(
            baseline_recall
        ),

        "best_precision_while_preserving_baseline_recall": (
            best_precision_preserving
        )
    }

    with open(
        SUMMARY_OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 70)
    print("PHASE 10C COMPLETE")
    print("=" * 70)

    print("\nFiles created:")

    print(
        f"CSV: {CSV_OUTPUT_PATH}"
    )

    print(
        f"Plot: {PLOT_OUTPUT_PATH}"
    )

    print(
        f"Summary: {SUMMARY_OUTPUT_PATH}"
    )

    print(
        "\nTEST DATA WAS NOT USED."
    )


if __name__ == "__main__":
    main()