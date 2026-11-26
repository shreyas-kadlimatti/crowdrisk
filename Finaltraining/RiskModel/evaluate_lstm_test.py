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
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


# ============================================================
# PATHS
# ============================================================

TEMPORAL_DIR = "outputs/umn_risk/temporal"
LSTM_DIR = "outputs/umn_risk/lstm"

TEST_X_PATH = os.path.join(
    TEMPORAL_DIR,
    "test_X.npy"
)

TEST_Y_PATH = os.path.join(
    TEMPORAL_DIR,
    "test_y.npy"
)

BEST_MODEL_PATH = os.path.join(
    LSTM_DIR,
    "best_lstm_model.pth"
)

TEST_METRICS_PATH = os.path.join(
    LSTM_DIR,
    "test_metrics.json"
)

TEST_CM_PATH = os.path.join(
    LSTM_DIR,
    "test_confusion_matrix.png"
)

TEST_ROC_PATH = os.path.join(
    LSTM_DIR,
    "test_roc_curve.png"
)

TEST_PR_PATH = os.path.join(
    LSTM_DIR,
    "test_pr_curve.png"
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

        self.dropout = nn.Dropout(dropout)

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

        # Use final timestep
        x = output[:, -1, :]

        x = self.dropout(x)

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
    print("PHASE 10B - FINAL LSTM TEST EVALUATION")
    print("=" * 70)

    print(f"\nDevice: {DEVICE}")

    print(
        "\nIMPORTANT:"
        "\nThis evaluation uses the untouched TEST set."
        "\nNo training or model selection is performed here."
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    required_files = [
        TEST_X_PATH,
        TEST_Y_PATH,
        BEST_MODEL_PATH
    ]

    for path in required_files:

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"\nRequired file not found:\n{path}"
            )

    # --------------------------------------------------------
    # Load TEST data
    # --------------------------------------------------------

    X_test = np.load(
        TEST_X_PATH
    )

    y_test = np.load(
        TEST_Y_PATH
    )

    print("\nTest data:")
    print(f"X shape: {X_test.shape}")
    print(f"y shape: {y_test.shape}")

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    assert X_test.ndim == 3

    assert X_test.shape[1] == 16

    assert X_test.shape[2] == 8

    assert len(X_test) == len(y_test)

    assert not np.isnan(X_test).any()

    assert not np.isinf(X_test).any()

    print("Data shape check: PASS")
    print("NaN/Inf check: PASS")

    normal_count = int(
        np.sum(y_test == 0)
    )

    risk_count = int(
        np.sum(y_test == 1)
    )

    print(
        f"Normal windows: {normal_count}"
    )

    print(
        f"Risk windows:   {risk_count}"
    )

    print(
        f"Total windows:  {len(y_test)}"
    )

    # --------------------------------------------------------
    # Convert to tensor
    # --------------------------------------------------------

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32
    ).to(DEVICE)

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = RiskLSTM(
        input_size=8,
        hidden_size=32,
        num_layers=1,
        num_classes=2,
        dropout=0.20
    ).to(DEVICE)

    # --------------------------------------------------------
    # Load BEST checkpoint
    # --------------------------------------------------------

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

        saved_best_f1 = checkpoint.get(
            "best_val_f1",
            None
        )

    else:

        model.load_state_dict(
            checkpoint
        )

        checkpoint_epoch = None

        saved_best_f1 = None

    model.eval()

    print("\nModel checkpoint:")
    print(BEST_MODEL_PATH)

    if checkpoint_epoch is not None:

        print(
            f"Checkpoint epoch: "
            f"{checkpoint_epoch}"
        )

    if saved_best_f1 is not None:

        print(
            f"Validation RISK-F1 used "
            f"for selection: "
            f"{saved_best_f1:.4f}"
        )

    print("Checkpoint loading: PASS")

    # --------------------------------------------------------
    # TEST inference
    # --------------------------------------------------------

    with torch.no_grad():

        logits = model(
            X_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

    y_pred = (
        predictions
        .cpu()
        .numpy()
    )

    # Probability of RISK
    y_risk_probability = (
        probabilities[:, 1]
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # Basic classification metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    roc_auc = roc_auc_score(
        y_test,
        y_risk_probability
    )

    fpr, tpr, roc_thresholds = roc_curve(
        y_test,
        y_risk_probability
    )

    # --------------------------------------------------------
    # PR-AUC
    # --------------------------------------------------------

    precision_curve, recall_curve, pr_thresholds = (
        precision_recall_curve(
            y_test,
            y_risk_probability
        )
    )

    pr_auc = average_precision_score(
        y_test,
        y_risk_probability
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    print(
        f"\nAccuracy :  {accuracy:.4f}"
    )

    print(
        f"Precision:  {precision:.4f}"
    )

    print(
        f"Recall   :  {recall:.4f}"
    )

    print(
        f"F1-score :  {f1:.4f}"
    )

    print(
        f"ROC-AUC  :  {roc_auc:.4f}"
    )

    print(
        f"PR-AUC   :  {pr_auc:.4f}"
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print("\nConfusion Matrix:")

    print(
        "                 Predicted"
    )

    print(
        "                 NORMAL   RISK"
    )

    print(
        f"Actual NORMAL   "
        f"{tn:6d}   {fp:4d}"
    )

    print(
        f"Actual RISK     "
        f"{fn:6d}   {tp:4d}"
    )

    print("\nDetailed counts:")

    print(f"TN = {tn}")
    print(f"FP = {fp}")
    print(f"FN = {fn}")
    print(f"TP = {tp}")

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[
                "NORMAL",
                "RISK"
            ],
            digits=4,
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics = {

        "checkpoint": BEST_MODEL_PATH,

        "checkpoint_epoch": (
            int(checkpoint_epoch)
            if checkpoint_epoch is not None
            else None
        ),

        "validation_risk_f1_used_for_selection": (
            float(saved_best_f1)
            if saved_best_f1 is not None
            else None
        ),

        "test_samples": int(
            len(y_test)
        ),

        "normal_windows": normal_count,

        "risk_windows": risk_count,

        "accuracy": float(
            accuracy
        ),

        "precision_risk": float(
            precision
        ),

        "recall_risk": float(
            recall
        ),

        "f1_risk": float(
            f1
        ),

        "roc_auc": float(
            roc_auc
        ),

        "pr_auc": float(
            pr_auc
        ),

        "true_negative": int(
            tn
        ),

        "false_positive": int(
            fp
        ),

        "false_negative": int(
            fn
        ),

        "true_positive": int(
            tp
        )
    }

    with open(
        TEST_METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    # ========================================================
    # CONFUSION MATRIX GRAPH
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    image = ax.imshow(
        cm,
        interpolation="nearest"
    )

    ax.set_title(
        "LSTM Test Confusion Matrix"
    )

    ax.set_xlabel(
        "Predicted Label"
    )

    ax.set_ylabel(
        "True Label"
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
                fontsize=14
            )

    fig.colorbar(
        image,
        ax=ax
    )

    plt.tight_layout()

    plt.savefig(
        TEST_CM_PATH,
        dpi=200
    )

    plt.close()

    # ========================================================
    # ROC CURVE
    # ========================================================

    plt.figure(
        figsize=(7, 6)
    )

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {roc_auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "LSTM Test ROC Curve"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        TEST_ROC_PATH,
        dpi=200
    )

    plt.close()

    # ========================================================
    # PRECISION-RECALL CURVE
    # ========================================================

    plt.figure(
        figsize=(7, 6)
    )

    plt.plot(
        recall_curve,
        precision_curve,
        label=f"PR-AUC = {pr_auc:.4f}"
    )

    plt.xlabel(
        "Recall"
    )

    plt.ylabel(
        "Precision"
    )

    plt.title(
        "LSTM Test Precision-Recall Curve"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        TEST_PR_PATH,
        dpi=200
    )

    plt.close()

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\nFiles created:")

    print(
        f"Metrics: {TEST_METRICS_PATH}"
    )

    print(
        f"Confusion matrix: "
        f"{TEST_CM_PATH}"
    )

    print(
        f"ROC curve: "
        f"{TEST_ROC_PATH}"
    )

    print(
        f"PR curve: "
        f"{TEST_PR_PATH}"
    )

    print("\n" + "=" * 70)
    print("PHASE 10B TEST EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()