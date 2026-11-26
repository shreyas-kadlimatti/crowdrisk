import os
import json
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

VAL_X_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs/umn_risk/temporal/val_X.npy"
)

VAL_Y_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs/umn_risk/temporal/val_y.npy"
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs/umn_risk/lstm/best_lstm_model.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs/umn_risk/lstm"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLD = 0.50


# ============================================================
# DEVICE
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# ============================================================
# SAME MODEL ARCHITECTURE AS TRAINING
# ============================================================

class RiskLSTM(nn.Module):

    def __init__(
        self,
        input_size=8,
        hidden_size=32,
        dense_size=16,
        num_classes=2,
        dropout=0.2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(
            hidden_size,
            dense_size
        )

        self.relu = nn.ReLU()

        self.fc_dropout = nn.Dropout(0.1)

        self.fc2 = nn.Linear(
            dense_size,
            num_classes
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        last_hidden = hidden[-1]

        x = self.dropout(last_hidden)

        x = self.fc1(x)

        x = self.relu(x)

        x = self.fc_dropout(x)

        x = self.fc2(x)

        return x


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 10A - INDEPENDENT LSTM VALIDATION")
    print("=" * 70)

    print()
    print(f"Device: {device}")

    # --------------------------------------------------------
    # LOAD VALIDATION DATA
    # --------------------------------------------------------

    X_val = np.load(VAL_X_PATH)
    y_val = np.load(VAL_Y_PATH)

    print()
    print("Validation data:")
    print(f"X shape: {X_val.shape}")
    print(f"y shape: {y_val.shape}")

    # --------------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------------

    if X_val.ndim != 3:
        raise ValueError(
            f"Expected X to have 3 dimensions, got {X_val.ndim}"
        )

    if X_val.shape[1] != 16:
        raise ValueError(
            f"Expected sequence length 16, got {X_val.shape[1]}"
        )

    if X_val.shape[2] != 8:
        raise ValueError(
            f"Expected 8 features, got {X_val.shape[2]}"
        )

    if len(X_val) != len(y_val):
        raise ValueError(
            "X/y length mismatch"
        )

    if np.isnan(X_val).any() or np.isinf(X_val).any():
        raise ValueError(
            "Validation X contains NaN or Inf"
        )

    if np.isnan(y_val).any() or np.isinf(y_val).any():
        raise ValueError(
            "Validation y contains NaN or Inf"
        )

    print("Data shape check: PASS")
    print("NaN/Inf check: PASS")

    normal_count = int((y_val == 0).sum())
    risk_count = int((y_val == 1).sum())

    print(f"Normal windows: {normal_count}")
    print(f"Risk windows:   {risk_count}")
    print(f"Total windows:  {len(y_val)}")

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = RiskLSTM(
        input_size=8,
        hidden_size=32,
        dense_size=16,
        num_classes=2,
        dropout=0.2,
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    epoch = None

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

        elif "state_dict" in checkpoint:
            model.load_state_dict(
                checkpoint["state_dict"]
            )

        else:
            # In case checkpoint itself is a state dict
            model.load_state_dict(checkpoint)

        epoch = checkpoint.get("epoch")

    else:
        model.load_state_dict(checkpoint)

    model.eval()

    print()
    print("Checkpoint:")
    print(f"Path: {CHECKPOINT_PATH}")

    if epoch is not None:
        print(f"Best checkpoint epoch: {int(epoch)}")

    print("Checkpoint loading: PASS")

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_val,
        dtype=torch.float32
    ).to(device)

    y_true = y_val.astype(int)

    with torch.no_grad():

        logits = model(X_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        risk_probabilities = (
            probabilities[:, 1]
            .detach()
            .cpu()
            .numpy()
        )

    # --------------------------------------------------------
    # THRESHOLD = 0.50
    # --------------------------------------------------------

    y_pred = (
        risk_probabilities >= THRESHOLD
    ).astype(int)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        target_names=["NORMAL", "RISK"],
        output_dict=True,
        zero_division=0
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("VALIDATION RESULTS")
    print("=" * 70)

    print()
    print("Performance Metrics")
    print("-" * 70)

    print(f"{'Metric':<25} {'Value':>15}")
    print("-" * 70)

    print(f"{'Accuracy':<25} {accuracy * 100:>14.2f}%")
    print(f"{'Precision':<25} {precision * 100:>14.2f}%")
    print(f"{'Recall':<25} {recall * 100:>14.2f}%")
    print(f"{'F1 Score':<25} {f1 * 100:>14.2f}%")

    print("-" * 70)

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    print()
    print("Confusion Matrix")
    print("-" * 70)

    print(
        f"{'Actual / Predicted':<22}"
        f"{'NORMAL':>12}"
        f"{'RISK':>12}"
    )

    print("-" * 70)

    print(
        f"{'NORMAL':<22}"
        f"{tn:>12}"
        f"{fp:>12}"
    )

    print(
        f"{'RISK':<22}"
        f"{fn:>12}"
        f"{tp:>12}"
    )

    print("-" * 70)

    # --------------------------------------------------------
    # ERROR SUMMARY
    # --------------------------------------------------------

    print()
    print("Error Summary")
    print("-" * 70)

    print(f"{'True Negatives':<25}: {tn}")
    print(f"{'False Positives':<25}: {fp}")
    print(f"{'False Negatives':<25}: {fn}")
    print(f"{'True Positives':<25}: {tp}")

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print()
    print("Classification Report")
    print("-" * 70)

    print(
        f"{'Class':<15}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-Score':>12}"
        f"{'Support':>12}"
    )

    print("-" * 70)

    for class_name in ["NORMAL", "RISK"]:

        values = report[class_name]

        print(
            f"{class_name:<15}"
            f"{values['precision']:>12.2f}"
            f"{values['recall']:>12.2f}"
            f"{values['f1-score']:>12.2f}"
            f"{int(values['support']):>12}"
        )

    print("-" * 70)

    print(
        f"{'Accuracy':<15}"
        f"{'':>12}"
        f"{'':>12}"
        f"{report['accuracy']:>12.2f}"
        f"{len(y_true):>12}"
    )

    print(
        f"{'Macro Avg':<15}"
        f"{report['macro avg']['precision']:>12.2f}"
        f"{report['macro avg']['recall']:>12.2f}"
        f"{report['macro avg']['f1-score']:>12.2f}"
        f"{int(report['macro avg']['support']):>12}"
    )

    print(
        f"{'Weighted Avg':<15}"
        f"{report['weighted avg']['precision']:>12.2f}"
        f"{report['weighted avg']['recall']:>12.2f}"
        f"{report['weighted avg']['f1-score']:>12.2f}"
        f"{int(report['weighted avg']['support']):>12}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    metrics = {
        "phase": "10A",
        "evaluation": "independent_validation",
        "checkpoint": CHECKPOINT_PATH,
        "checkpoint_epoch": (
            int(epoch)
            if epoch is not None
            else None
        ),
        "threshold": THRESHOLD,
        "total_windows": int(len(y_true)),
        "normal_windows": normal_count,
        "risk_windows": risk_count,

        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),

        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },

        "classification_report": report,
    }

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "validation_metrics.json"
    )

    with open(metrics_path, "w") as f:
        json.dump(
            metrics,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # CONFUSION MATRIX IMAGE
    # --------------------------------------------------------

    try:

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(
            figsize=(8, 7)
        )

        image = ax.imshow(cm)

        ax.set_title(
            "LSTM Validation Confusion Matrix",
            fontsize=18
        )

        ax.set_xlabel(
            "Predicted Label",
            fontsize=14
        )

        ax.set_ylabel(
            "True Label",
            fontsize=14
        )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(
            ["NORMAL", "RISK"]
        )

        ax.set_yticklabels(
            ["NORMAL", "RISK"]
        )

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    fontsize=22
                )

        fig.colorbar(
            image,
            ax=ax
        )

        plt.tight_layout()

        cm_path = os.path.join(
            OUTPUT_DIR,
            "validation_confusion_matrix.png"
        )

        plt.savefig(
            cm_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

    except Exception as e:

        print()
        print(
            f"[WARNING] Could not create confusion matrix: {e}"
        )

        cm_path = None

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("PHASE 10A COMPLETE")
    print("=" * 70)

    print()
    print("Files created:")

    print(
        f"Metrics: "
        f"{os.path.relpath(metrics_path, PROJECT_ROOT)}"
    )

    if cm_path:

        print(
            f"Confusion matrix: "
            f"{os.path.relpath(cm_path, PROJECT_ROOT)}"
        )

    print()
    print("IMPORTANT:")
    print("Validation data only.")
    print("No training performed.")
    print("No test data used.")
    print("No threshold tuning performed.")
    print("=" * 70)


if __name__ == "__main__":
    main()