import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TEMPORAL_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs/umn_risk/temporal"
)

LSTM_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs/umn_risk/lstm"
)

OUTPUT_DIR = os.path.join(
    LSTM_DIR,
    "test_no_seq11"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_X_PATH = os.path.join(
    TEMPORAL_DIR,
    "test_X.npy"
)

TEST_Y_PATH = os.path.join(
    TEMPORAL_DIR,
    "test_y.npy"
)

METADATA_PATH = os.path.join(
    TEMPORAL_DIR,
    "window_metadata.csv"
)

CHECKPOINT_PATH = os.path.join(
    LSTM_DIR,
    "best_lstm_model.pth"
)

THRESHOLD = 0.50

TEST_SEQUENCE_IDS = [9, 10, 11]

EXCLUDED_SEQUENCE = 11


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
# ============================================================

class RiskLSTM(nn.Module):

    def __init__(
        self,
        input_size=8,
        hidden_size=32,
        num_layers=1,
        dropout=0.20,
        num_classes=2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout1 = nn.Dropout(dropout)

        self.fc1 = nn.Linear(
            hidden_size,
            16
        )

        self.dropout2 = nn.Dropout(0.10)

        self.fc2 = nn.Linear(
            16,
            num_classes
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.dropout1(out)

        out = torch.relu(
            self.fc1(out)
        )

        out = self.dropout2(out)

        out = self.fc2(out)

        return out


# ============================================================
# TABLE PRINTING HELPERS
# ============================================================

def print_separator(width=70, char="="):
    print(char * width)


def print_table(headers, rows, widths=None):
    """
    Print a clean ASCII table.
    """

    if widths is None:
        widths = []

        for i, header in enumerate(headers):

            max_width = len(str(header))

            for row in rows:
                max_width = max(
                    max_width,
                    len(str(row[i]))
                )

            widths.append(max_width + 2)

    def make_line():
        return "+" + "+".join(
            "-" * width
            for width in widths
        ) + "+"

    def make_row(values):

        cells = []

        for value, width in zip(values, widths):

            text = str(value)

            cells.append(
                " "
                + text.ljust(width - 2)
                + " "
            )

        return "|" + "|".join(cells) + "|"

    print(make_line())
    print(make_row(headers))
    print(make_line())

    for row in rows:
        print(make_row(row))

    print(make_line())


# ============================================================
# START
# ============================================================

print_separator()

print(
    "LSTM TEST EVALUATION — SEQ 11 EXCLUDED"
)

print_separator()

print(f"Project root : {PROJECT_ROOT}")
print(f"Device       : {DEVICE}")
print(f"Checkpoint   : {CHECKPOINT_PATH}")
print(f"Threshold    : {THRESHOLD}")
print(f"Excluded seq : {EXCLUDED_SEQUENCE}")


# ============================================================
# LOAD DATA
# ============================================================

print()
print_separator()
print("ORIGINAL TEST DATA")
print_separator()

X = np.load(TEST_X_PATH)

y = np.load(TEST_Y_PATH)

metadata = pd.read_csv(
    METADATA_PATH
)

print(
    f"X shape       : {X.shape}"
)

print(
    f"y shape       : {y.shape}"
)

print(
    f"Metadata rows : {len(metadata)}"
)

print(
    f"Original normal windows : "
    f"{np.sum(y == 0)}"
)

print(
    f"Original risk windows   : "
    f"{np.sum(y == 1)}"
)


# ============================================================
# FILTER TO OFFICIAL TEST SEQUENCES
# ============================================================

print()
print_separator()
print(
    "FILTERING METADATA TO OFFICIAL TEST SEQUENCES"
)
print_separator()

metadata = metadata[
    metadata["sequence_id"].isin(
        TEST_SEQUENCE_IDS
    )
].reset_index(drop=True)

print(
    f"Test metadata rows after sequence filtering : "
    f"{len(metadata)}"
)

sequence_counts = (
    metadata["sequence_id"]
    .value_counts()
    .sort_index()
)

sequence_rows = []

for sequence_id, count in sequence_counts.items():

    sequence_rows.append(
        [
            sequence_id,
            int(count)
        ]
    )

print()

print_table(
    ["Sequence ID", "Windows"],
    sequence_rows
)


# ============================================================
# VALIDATE METADATA
# ============================================================

if len(metadata) != len(X):

    raise ValueError(
        f"Metadata/X mismatch after test filtering: "
        f"{len(metadata)} metadata rows vs "
        f"{len(X)} test windows"
    )


# ============================================================
# EXCLUDE SEQUENCE 11
# ============================================================

print()
print_separator()
print("EXCLUDING SEQUENCE 11")
print_separator()

keep_mask = (
    metadata["sequence_id"].to_numpy()
    != EXCLUDED_SEQUENCE
)

metadata_filtered = metadata.loc[
    keep_mask
].reset_index(drop=True)

X_filtered = X[
    keep_mask
]

y_filtered = y[
    keep_mask
]

excluded_windows = np.sum(
    ~keep_mask
)

print()

summary_rows = [
    [
        "Original test windows",
        len(X)
    ],
    [
        "Excluded Seq 11 windows",
        int(excluded_windows)
    ],
    [
        "Remaining test windows",
        len(X_filtered)
    ],
    [
        "Remaining normal windows",
        int(np.sum(y_filtered == 0))
    ],
    [
        "Remaining risk windows",
        int(np.sum(y_filtered == 1))
    ]
]

print_table(
    ["Dataset Item", "Value"],
    summary_rows
)


# ============================================================
# ALIGNMENT CHECK
# ============================================================

if len(metadata_filtered) != len(X_filtered):

    raise ValueError(
        "Filtered metadata/X mismatch"
    )

if len(y_filtered) != len(X_filtered):

    raise ValueError(
        "Filtered X/y mismatch"
    )

print()
print("Final alignment check : PASSED")


# ============================================================
# LOAD MODEL
# ============================================================

print()
print_separator()
print("LOADING BEST LSTM CHECKPOINT")
print_separator()

model = RiskLSTM(
    input_size=8,
    hidden_size=32,
    num_layers=1,
    dropout=0.20,
    num_classes=2
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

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

        model.load_state_dict(
            checkpoint
        )

else:

    model.load_state_dict(
        checkpoint
    )

model.to(DEVICE)

model.eval()

print(
    "Checkpoint loaded successfully."
)


# ============================================================
# INFERENCE
# ============================================================

print()
print_separator()
print("RUNNING INFERENCE")
print_separator()

X_tensor = torch.tensor(
    X_filtered,
    dtype=torch.float32
).to(DEVICE)

with torch.no_grad():

    logits = model(
        X_tensor
    )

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


# ============================================================
# PREDICTIONS
# ============================================================

predictions = (
    risk_probabilities >= THRESHOLD
).astype(int)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_filtered,
    predictions
)

precision = precision_score(
    y_filtered,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_filtered,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_filtered,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_filtered,
    risk_probabilities
)

pr_auc = average_precision_score(
    y_filtered,
    risk_probabilities
)

cm = confusion_matrix(
    y_filtered,
    predictions
)

tn, fp, fn, tp = cm.ravel()


# ============================================================
# FINAL RESULTS
# ============================================================

print()
print_separator()
print("SEQ 11 EXCLUDED — FINAL RESULTS")
print_separator()


# ============================================================
# DATASET SUMMARY TABLE
# ============================================================

print()
print("DATASET SUMMARY")

dataset_rows = [
    [
        "Test Sequences Used",
        "[9, 10]"
    ],
    [
        "Excluded Sequence",
        "11"
    ],
    [
        "Threshold",
        f"{THRESHOLD:.2f}"
    ],
    [
        "Total Windows",
        len(X_filtered)
    ],
    [
        "Normal Windows",
        int(np.sum(y_filtered == 0))
    ],
    [
        "Risk Windows",
        int(np.sum(y_filtered == 1))
    ]
]

print_table(
    ["Dataset Parameter", "Value"],
    dataset_rows
)


# ============================================================
# PERFORMANCE METRICS TABLE
# ============================================================

print()
print("PERFORMANCE METRICS")

metric_rows = [
    [
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    ],
    [
        "Precision",
        f"{precision * 100:.2f}%"
    ],
    [
        "Recall",
        f"{recall * 100:.2f}%"
    ],
    [
        "F1 Score",
        f"{f1 * 100:.2f}%"
    ],
    [
        "ROC-AUC",
        f"{roc_auc * 100:.2f}%"
    ],
    [
        "PR-AUC",
        f"{pr_auc * 100:.2f}%"
    ]
]

print_table(
    ["Metric", "Value"],
    metric_rows
)


# ============================================================
# CONFUSION MATRIX TABLE
# ============================================================

print()
print("CONFUSION MATRIX")

confusion_rows = [
    [
        "NORMAL",
        tn,
        fp
    ],
    [
        "RISK",
        fn,
        tp
    ]
]

print_table(
    [
        "Actual / Predicted",
        "NORMAL",
        "RISK"
    ],
    confusion_rows
)


# ============================================================
# ERROR SUMMARY TABLE
# ============================================================

print()
print("ERROR SUMMARY")

error_rows = [
    [
        "True Negatives (TN)",
        tn
    ],
    [
        "False Positives (FP)",
        fp
    ],
    [
        "False Negatives (FN)",
        fn
    ],
    [
        "True Positives (TP)",
        tp
    ]
]

print_table(
    ["Prediction Type", "Count"],
    error_rows
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_filtered,
    predictions,
    target_names=[
        "NORMAL",
        "RISK"
    ],
    output_dict=True,
    zero_division=0
)


print()
print("CLASSIFICATION REPORT")

classification_rows = [
    [
        "NORMAL",
        f"{report['NORMAL']['precision']:.2f}",
        f"{report['NORMAL']['recall']:.2f}",
        f"{report['NORMAL']['f1-score']:.2f}",
        int(report['NORMAL']['support'])
    ],
    [
        "RISK",
        f"{report['RISK']['precision']:.2f}",
        f"{report['RISK']['recall']:.2f}",
        f"{report['RISK']['f1-score']:.2f}",
        int(report['RISK']['support'])
    ],
    [
        "ACCURACY",
        "",
        "",
        f"{report['accuracy']:.2f}",
        len(y_filtered)
    ],
    [
        "MACRO AVG",
        f"{report['macro avg']['precision']:.2f}",
        f"{report['macro avg']['recall']:.2f}",
        f"{report['macro avg']['f1-score']:.2f}",
        int(report['macro avg']['support'])
    ],
    [
        "WEIGHTED AVG",
        f"{report['weighted avg']['precision']:.2f}",
        f"{report['weighted avg']['recall']:.2f}",
        f"{report['weighted avg']['f1-score']:.2f}",
        int(report['weighted avg']['support'])
    ]
]

print_table(
    [
        "Class",
        "Precision",
        "Recall",
        "F1-Score",
        "Support"
    ],
    classification_rows
)


# ============================================================
# SAVE METRICS JSON
# ============================================================

metrics = {

    "evaluation_type":
        "diagnostic_test_excluding_sequence_11",

    "excluded_sequence":
        EXCLUDED_SEQUENCE,

    "test_sequences_used":
        [9, 10],

    "threshold":
        THRESHOLD,

    "num_windows":
        int(len(X_filtered)),

    "normal_windows":
        int(np.sum(y_filtered == 0)),

    "risk_windows":
        int(np.sum(y_filtered == 1)),

    "accuracy":
        float(accuracy),

    "precision":
        float(precision),

    "recall":
        float(recall),

    "f1":
        float(f1),

    "roc_auc":
        float(roc_auc),

    "pr_auc":
        float(pr_auc),

    "true_negative":
        int(tn),

    "false_positive":
        int(fp),

    "false_negative":
        int(fn),

    "true_positive":
        int(tp)
}

metrics_path = os.path.join(
    OUTPUT_DIR,
    "test_metrics_no_seq11.json"
)

with open(
    metrics_path,
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_df = metadata_filtered.copy()

prediction_df["true_label"] = y_filtered

prediction_df["risk_probability"] = (
    risk_probabilities
)

prediction_df["prediction"] = predictions

prediction_df["correct"] = (
    prediction_df["true_label"]
    == prediction_df["prediction"]
)

prediction_df["error_type"] = "correct"

prediction_df.loc[
    (prediction_df["true_label"] == 0)
    &
    (prediction_df["prediction"] == 1),
    "error_type"
] = "false_positive"

prediction_df.loc[
    (prediction_df["true_label"] == 1)
    &
    (prediction_df["prediction"] == 0),
    "error_type"
] = "false_negative"

prediction_path = os.path.join(
    OUTPUT_DIR,
    "test_predictions_no_seq11.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# CONFUSION MATRIX PLOT
# ============================================================

plt.figure(
    figsize=(6, 5)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "Confusion Matrix — Seq 11 Excluded"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.xticks(
    [0, 1],
    ["NORMAL", "RISK"]
)

plt.yticks(
    [0, 1],
    ["NORMAL", "RISK"]
)

for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

cm_path = os.path.join(
    OUTPUT_DIR,
    "test_confusion_matrix_no_seq11.png"
)

plt.savefig(
    cm_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(
    y_filtered,
    risk_probabilities
)

plt.figure(
    figsize=(6, 5)
)

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve — Seq 11 Excluded"
)

plt.legend()

plt.tight_layout()

roc_path = os.path.join(
    OUTPUT_DIR,
    "test_roc_curve_no_seq11.png"
)

plt.savefig(
    roc_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

precision_curve, recall_curve, _ = (
    precision_recall_curve(
        y_filtered,
        risk_probabilities
    )
)

plt.figure(
    figsize=(6, 5)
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
    "Precision-Recall Curve — Seq 11 Excluded"
)

plt.legend()

plt.tight_layout()

pr_path = os.path.join(
    OUTPUT_DIR,
    "test_pr_curve_no_seq11.png"
)

plt.savefig(
    pr_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# TEXT SUMMARY
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "test_summary_no_seq11.txt"
)

with open(
    summary_path,
    "w"
) as f:

    f.write(
        "LSTM TEST EVALUATION — SEQUENCE 11 EXCLUDED\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        "IMPORTANT: This is a diagnostic/filtered "
        "evaluation.\n"
    )

    f.write(
        "It is NOT the official overall test result.\n\n"
    )

    f.write(
        f"Test sequences used: [9, 10]\n"
    )

    f.write(
        f"Excluded sequence: {EXCLUDED_SEQUENCE}\n"
    )

    f.write(
        f"Threshold: {THRESHOLD}\n"
    )

    f.write(
        f"Windows: {len(X_filtered)}\n"
    )

    f.write(
        f"Normal windows: {np.sum(y_filtered == 0)}\n"
    )

    f.write(
        f"Risk windows: {np.sum(y_filtered == 1)}\n\n"
    )

    f.write(
        f"Accuracy: {accuracy:.4f}\n"
    )

    f.write(
        f"Precision: {precision:.4f}\n"
    )

    f.write(
        f"Recall: {recall:.4f}\n"
    )

    f.write(
        f"F1: {f1:.4f}\n"
    )

    f.write(
        f"ROC-AUC: {roc_auc:.4f}\n"
    )

    f.write(
        f"PR-AUC: {pr_auc:.4f}\n\n"
    )

    f.write(
        "Confusion Matrix:\n"
    )

    f.write(
        str(cm)
    )

    f.write("\n\n")

    f.write(
        f"TN: {tn}\n"
    )

    f.write(
        f"FP: {fp}\n"
    )

    f.write(
        f"FN: {fn}\n"
    )

    f.write(
        f"TP: {tp}\n"
    )


# ============================================================
# DONE
# ============================================================

print()
print_separator()
print("FILES SAVED")
print_separator()

print(metrics_path)
print(summary_path)
print(prediction_path)
print(cm_path)
print(roc_path)
print(pr_path)

print()
print_separator()
print("EVALUATION COMPLETE")
print_separator()