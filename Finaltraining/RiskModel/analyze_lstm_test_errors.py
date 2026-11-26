# Finaltraining/RiskModel/analyze_lstm_test_errors.py

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================

WINDOW_SIZE = 16
STRIDE = 4
THRESHOLD = 0.50

TEST_X_PATH = "outputs/umn_risk/temporal/test_X.npy"
TEST_Y_PATH = "outputs/umn_risk/temporal/test_y.npy"

FUSED_PATH = (
    "outputs/umn_risk/feature_fusion/"
    "umn_cmn_fused_features_A.csv"
)

MODEL_PATH = (
    "outputs/umn_risk/lstm/"
    "best_lstm_model.pth"
)

OUTPUT_DIR = (
    "outputs/umn_risk/lstm/"
    "test_error_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_COLUMNS = [
    "count",
    "delta_count",
    "mean_magnitude",
    "motion_ratio",
    "mean_acceleration",
    "mean_divergence",
    "scene_change",
    "motion_entropy",
]

# ============================================================
# TEST SEQUENCES
# ============================================================

TEST_SEQUENCES = {
    9: {
        "scene": "Plaza",
        "frames": 658,
        "global_start": 5597,
        "transition_frame": 6148,
    },
    10: {
        "scene": "Plaza",
        "frames": 677,
        "global_start": 6255,
        "transition_frame": 6825,
    },
    11: {
        "scene": "Plaza",
        "frames": 807,
        "global_start": 6932,
        "transition_frame": 7649,
    },
}

# ============================================================
# MODEL
# ============================================================

class RiskLSTM(nn.Module):

    def __init__(
        self,
        input_size=8,
        hidden_size=32,
        num_classes=2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.dropout1 = nn.Dropout(0.20)

        self.fc1 = nn.Linear(
            hidden_size,
            16
        )

        self.relu = nn.ReLU()

        self.dropout2 = nn.Dropout(0.10)

        self.fc2 = nn.Linear(
            16,
            num_classes
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.dropout1(out)

        out = self.fc1(out)

        out = self.relu(out)

        out = self.dropout2(out)

        out = self.fc2(out)

        return out


# ============================================================
# BUILD WINDOW METADATA
# ============================================================

def build_window_metadata(test_y):

    rows = []

    global_window_index = 0

    for sequence_id, info in TEST_SEQUENCES.items():

        frames = info["frames"]
        global_start = info["global_start"]
        transition_frame = info["transition_frame"]

        num_windows = (
            (frames - WINDOW_SIZE)
            // STRIDE
            + 1
        )

        for window_index in range(num_windows):

            # Local frame positions
            local_start_frame = (
                window_index * STRIDE
            )

            local_end_frame = (
                local_start_frame
                + WINDOW_SIZE
                - 1
            )

            # Convert local frame IDs
            # into global frame IDs.
            start_frame = (
                global_start
                + local_start_frame
            )

            end_frame = (
                global_start
                + local_end_frame
            )

            label = int(
                test_y[global_window_index]
            )

            distance_to_transition = (
                transition_frame
                - end_frame
            )

            if distance_to_transition >= 0:
                transition_relation = (
                    "before_transition"
                )
            else:
                transition_relation = (
                    "after_transition"
                )

            rows.append({
                "window_index":
                    global_window_index,

                "sequence_id":
                    sequence_id,

                "scene":
                    info["scene"],

                "local_start_frame":
                    local_start_frame,

                "local_end_frame":
                    local_end_frame,

                "start_frame":
                    start_frame,

                "end_frame":
                    end_frame,

                "transition_frame":
                    transition_frame,

                "distance_to_transition":
                    distance_to_transition,

                "transition_relation":
                    transition_relation,

                "true_label":
                    label,
            })

            global_window_index += 1

    metadata = pd.DataFrame(rows)

    if len(metadata) != len(test_y):

        raise ValueError(
            f"Metadata mismatch: "
            f"{len(metadata)} windows vs "
            f"{len(test_y)} labels"
        )

    return metadata


# ============================================================
# JSON SAFE CONVERSION
# ============================================================

def json_safe(value):

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    return value


# ============================================================
# LOAD DATA
# ============================================================

print("\nPHASE 11 - LSTM TEST ERROR ANALYSIS")

device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else
    "cuda"
    if torch.cuda.is_available()
    else
    "cpu"
)

print("Device:", device)

X_test = np.load(
    TEST_X_PATH
)

y_test = np.load(
    TEST_Y_PATH
)

print(
    "TEST X:",
    X_test.shape
)

print(
    "TEST y:",
    y_test.shape
)

fused = pd.read_csv(
    FUSED_PATH
)

print(
    "Fused feature rows:",
    len(fused)
)

# ============================================================
# LOAD MODEL
# ============================================================

model = RiskLSTM(
    input_size=8,
    hidden_size=32,
    num_classes=2
).to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

if "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

model.eval()

epoch = checkpoint.get(
    "epoch",
    None
)

print(
    "Checkpoint loading PASS"
)

if epoch is not None:

    print(
        "Checkpoint epoch:",
        epoch
    )

# ============================================================
# PREDICTION
# ============================================================

X_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
).to(device)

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

predictions = (
    risk_probabilities >= THRESHOLD
).astype(int)

# ============================================================
# WINDOW METADATA
# ============================================================

metadata = build_window_metadata(
    y_test
)

print(
    "Generated window metadata:",
    len(metadata)
)

# ============================================================
# WINDOW FEATURE AGGREGATION
# ============================================================

feature_rows = []

for _, row in metadata.iterrows():

    sequence_id = int(
        row["sequence_id"]
    )

    start_frame = int(
        row["start_frame"]
    )

    end_frame = int(
        row["end_frame"]
    )

    subset = fused[
        (fused["sequence_id"] == sequence_id)
        &
        (fused["frame_id"] >= start_frame)
        &
        (fused["frame_id"] <= end_frame)
    ]

    if len(subset) != WINDOW_SIZE:

        raise ValueError(
            f"Window mismatch: "
            f"Seq {sequence_id}, "
            f"frames {start_frame}-{end_frame}, "
            f"found {len(subset)} rows"
        )

    feature_data = {
        "window_index":
            int(row["window_index"]),

        "sequence_id":
            sequence_id,

        "start_frame":
            start_frame,

        "end_frame":
            end_frame,
    }

    for feature in FEATURE_COLUMNS:

        feature_data[
            f"{feature}_mean"
        ] = float(
            subset[feature].mean()
        )

        feature_data[
            f"{feature}_std"
        ] = float(
            subset[feature].std()
        )

        feature_data[
            f"{feature}_max"
        ] = float(
            subset[feature].max()
        )

    feature_rows.append(
        feature_data
    )

window_features = pd.DataFrame(
    feature_rows
)

# ============================================================
# COMBINE PREDICTIONS + METADATA
# ============================================================

predictions_df = metadata.copy()

predictions_df[
    "risk_probability"
] = risk_probabilities

predictions_df[
    "prediction"
] = predictions

predictions_df[
    "correct"
] = (
    predictions == y_test
)

# Error type

predictions_df[
    "error_type"
] = "correct"

predictions_df.loc[
    (y_test == 0)
    &
    (predictions == 1),
    "error_type"
] = "false_positive"

predictions_df.loc[
    (y_test == 1)
    &
    (predictions == 0),
    "error_type"
] = "false_negative"

predictions_df.loc[
    (y_test == 1)
    &
    (predictions == 1),
    "error_type"
] = "true_positive"

predictions_df.loc[
    (y_test == 0)
    &
    (predictions == 0),
    "error_type"
] = "true_negative"

# Merge features

predictions_df = predictions_df.merge(
    window_features,
    on=[
        "window_index",
        "sequence_id",
        "start_frame",
        "end_frame",
    ],
    how="left"
)

# ============================================================
# FALSE POSITIVES
# ============================================================

false_positives = predictions_df[
    (predictions_df["true_label"] == 0)
    &
    (predictions_df["prediction"] == 1)
].copy()

# ============================================================
# SAVE WINDOW PREDICTIONS
# ============================================================

predictions_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_window_predictions.csv"
    ),
    index=False
)

false_positives.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "false_positive_windows.csv"
    ),
    index=False
)

# ============================================================
# ERROR SUMMARY BY SEQUENCE
# ============================================================

sequence_summary = []

for sequence_id in TEST_SEQUENCES.keys():

    subset = predictions_df[
        predictions_df["sequence_id"]
        == sequence_id
    ]

    normal_count = int(
        (subset["true_label"] == 0).sum()
    )

    risk_count = int(
        (subset["true_label"] == 1).sum()
    )

    fp_count = int(
        (
            (subset["true_label"] == 0)
            &
            (subset["prediction"] == 1)
        ).sum()
    )

    fn_count = int(
        (
            (subset["true_label"] == 1)
            &
            (subset["prediction"] == 0)
        ).sum()
    )

    tp_count = int(
        (
            (subset["true_label"] == 1)
            &
            (subset["prediction"] == 1)
        ).sum()
    )

    tn_count = int(
        (
            (subset["true_label"] == 0)
            &
            (subset["prediction"] == 0)
        ).sum()
    )

    sequence_summary.append({

        "sequence_id":
            sequence_id,

        "scene":
            TEST_SEQUENCES[
                sequence_id
            ]["scene"],

        "total_windows":
            len(subset),

        "normal_windows":
            normal_count,

        "risk_windows":
            risk_count,

        "true_positive":
            tp_count,

        "true_negative":
            tn_count,

        "false_positive":
            fp_count,

        "false_negative":
            fn_count,

        "fp_rate":
            (
                fp_count / normal_count
                if normal_count > 0
                else 0.0
            ),

        "mean_risk_probability":
            float(
                subset[
                    "risk_probability"
                ].mean()
            ),

        "mean_fp_probability":
            (
                float(
                    subset.loc[
                        subset["prediction"] == 1,
                        "risk_probability"
                    ].mean()
                )
                if fp_count > 0
                else None
            ),
    })

sequence_summary_df = pd.DataFrame(
    sequence_summary
)

sequence_summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "error_summary_by_sequence.csv"
    ),
    index=False
)

# ============================================================
# FALSE POSITIVE FEATURE COMPARISON
# ============================================================

comparison_rows = []

normal_windows = predictions_df[
    predictions_df["true_label"] == 0
]

for feature in FEATURE_COLUMNS:

    mean_col = (
        f"{feature}_mean"
    )

    max_col = (
        f"{feature}_max"
    )

    comparison_rows.append({

        "feature":
            feature,

        "all_normal_mean":
            float(
                normal_windows[
                    mean_col
                ].mean()
            ),

        "false_positive_mean":
            (
                float(
                    false_positives[
                        mean_col
                    ].mean()
                )
                if len(false_positives) > 0
                else None
            ),

        "all_normal_std":
            float(
                normal_windows[
                    mean_col
                ].std()
            ),

        "false_positive_std":
            (
                float(
                    false_positives[
                        mean_col
                    ].std()
                )
                if len(false_positives) > 0
                else None
            ),

        "all_normal_max_mean":
            float(
                normal_windows[
                    max_col
                ].mean()
            ),

        "false_positive_max_mean":
            (
                float(
                    false_positives[
                        max_col
                    ].mean()
                )
                if len(false_positives) > 0
                else None
            ),
    })

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "false_positive_feature_comparison.csv"
    ),
    index=False
)

# ============================================================
# FALSE POSITIVE TRANSITION ANALYSIS
# ============================================================

if len(false_positives) > 0:

    fp_transition_summary = (
        false_positives[
            "transition_relation"
        ]
        .value_counts()
        .to_dict()
    )

    fp_distance_mean = float(
        false_positives[
            "distance_to_transition"
        ].mean()
    )

    fp_distance_median = float(
        false_positives[
            "distance_to_transition"
        ].median()
    )

    fp_probability_mean = float(
        false_positives[
            "risk_probability"
        ].mean()
    )

    fp_probability_median = float(
        false_positives[
            "risk_probability"
        ].median()
    )

else:

    fp_transition_summary = {}

    fp_distance_mean = None
    fp_distance_median = None

    fp_probability_mean = None
    fp_probability_median = None

# ============================================================
# JSON SUMMARY
# ============================================================

summary = {

    "phase": 11,

    "device": str(device),

    "checkpoint_epoch": (
        int(epoch)
        if epoch is not None
        else None
    ),

    "threshold": THRESHOLD,

    "test_windows":
        int(len(y_test)),

    "test_normal_windows":
        int((y_test == 0).sum()),

    "test_risk_windows":
        int((y_test == 1).sum()),

    "confusion_matrix": {

        "false_positives":
            int(
                (
                    (y_test == 0)
                    &
                    (predictions == 1)
                ).sum()
            ),

        "false_negatives":
            int(
                (
                    (y_test == 1)
                    &
                    (predictions == 0)
                ).sum()
            ),

        "true_positives":
            int(
                (
                    (y_test == 1)
                    &
                    (predictions == 1)
                ).sum()
            ),

        "true_negatives":
            int(
                (
                    (y_test == 0)
                    &
                    (predictions == 0)
                ).sum()
            ),
    },

    "false_positive_analysis": {

        "count":
            int(len(false_positives)),

        "mean_risk_probability":
            fp_probability_mean,

        "median_risk_probability":
            fp_probability_median,

        "mean_distance_to_transition":
            fp_distance_mean,

        "median_distance_to_transition":
            fp_distance_median,

        "transition_relation_counts": {
            str(k): int(v)
            for k, v
            in fp_transition_summary.items()
        },
    },

    "false_positives_by_sequence": {

        str(int(row["sequence_id"])):
            int(row["false_positive"])

        for _, row
        in sequence_summary_df.iterrows()
    },
}

with open(
    os.path.join(
        OUTPUT_DIR,
        "error_analysis_summary.json"
    ),
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        default=json_safe
    )

# ============================================================
# PLOT 1 - FALSE POSITIVES BY SEQUENCE
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.bar(
    sequence_summary_df[
        "sequence_id"
    ].astype(str),

    sequence_summary_df[
        "false_positive"
    ]
)

plt.xlabel(
    "Sequence"
)

plt.ylabel(
    "False Positives"
)

plt.title(
    "False Positives by Test Sequence"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "false_positive_count_by_sequence.png"
    ),
    dpi=200
)

plt.close()

# ============================================================
# PLOT 2 - RISK PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(8, 5)
)

normal_probabilities = (
    predictions_df[
        predictions_df["true_label"] == 0
    ]["risk_probability"]
)

plt.hist(
    normal_probabilities,
    bins=30,
    alpha=0.6,
    label="All Normal Windows"
)

if len(false_positives) > 0:

    plt.hist(
        false_positives[
            "risk_probability"
        ],
        bins=30,
        alpha=0.7,
        label="False Positives"
    )

plt.axvline(
    THRESHOLD,
    linestyle="--",
    label="Threshold 0.50"
)

plt.xlabel(
    "Risk Probability"
)

plt.ylabel(
    "Number of Windows"
)

plt.title(
    "Risk Probability Distribution"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "false_positive_probability_distribution.png"
    ),
    dpi=200
)

plt.close()

# ============================================================
# FINAL OUTPUT
# ============================================================

print(
    "\nPHASE 11 COMPLETE"
)

print(
    "False positives @ 0.50:",
    len(false_positives)
)

print(
    "\nFalse positives by sequence:"
)

print(
    sequence_summary_df[
        [
            "sequence_id",
            "total_windows",
            "normal_windows",
            "risk_windows",
            "false_positive",
            "false_negative",
            "fp_rate",
            "mean_fp_probability",
        ]
    ].to_string(
        index=False
    )
)

print(
    "\nOutput directory:"
)

print(
    OUTPUT_DIR
)