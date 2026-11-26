"""
UMN Optical Flow + CSRNet Validation

Usage:
    python Finaltraining/RiskModel/validate_optical_flow.py --csrnet A
    python Finaltraining/RiskModel/validate_optical_flow.py --csrnet B

Purpose:
- Validate frame alignment
- Validate sequence structure
- Validate NORMAL/RISK labels
- Validate Optical Flow features
- Analyze NORMAL -> RISK transitions
- Combine Optical Flow with selected CSRNet features
- Compare CSRNet-A and CSRNet-B using the same validation procedure

This script DOES NOT train any model.
"""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# ARGUMENT
# ============================================================

parser = argparse.ArgumentParser(
    description="Validate UMN Optical Flow with CSRNet-A or CSRNet-B"
)

parser.add_argument(
    "--csrnet",
    type=str,
    choices=["A", "B"],
    required=True,
    help="Select CSRNet version: A or B"
)

args = parser.parse_args()

CSRNET_VERSION = args.csrnet


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

LABELS_FILE = (
    ROOT
    / "outputs/umn_risk/labels/umn_frame_labels.csv"
)

FLOW_FILE = (
    ROOT
    / "outputs/umn_risk/optical_flow/"
      "umn_optical_flow_features.csv"
)

# ------------------------------------------------------------
# CSRNet paths
# ------------------------------------------------------------

CSRNET_A_FILE = (
    ROOT
    / "outputs/umn_risk/csrnet/umn_csrnet_features.csv"
)

CSRNET_B_DIR = (
    ROOT
    / "outputs/umn_risk/csrnet/partB"
)


# ============================================================
# SELECT CSRNET
# ============================================================

if CSRNET_VERSION == "A":

    CSRNET_PATH = CSRNET_A_FILE

else:

    CSRNET_PATH = CSRNET_B_DIR
# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "outputs/umn_risk/validation"
    / f"csrnet_{CSRNET_VERSION}"
)

PLOT_DIR = OUTPUT_DIR / "transition_plots"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PLOT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HELPERS
# ============================================================

def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

def find_csrnet_file():

    if CSRNET_VERSION == "A":

        if not CSRNET_PATH.exists():
            raise FileNotFoundError(
                f"CSRNet-A CSV not found:\n{CSRNET_PATH}"
            )

        return CSRNET_PATH

    else:

        candidates = list(
            CSRNET_PATH.glob("*.csv")
        )

        if not candidates:
            raise FileNotFoundError(
                f"No CSRNet-B CSV found inside:\n{CSRNET_PATH}"
            )

        preferred = [
            f
            for f in candidates
            if "partb" in f.name.lower()
        ]

        if preferred:
            return preferred[0]

        return candidates[0]

def check_columns(df, required, name):

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        print(
            f"[FAIL] {name} missing columns:"
        )

        for column in missing:
            print("   -", column)

        return False

    print(
        f"[PASS] {name} columns OK"
    )

    return True


# ============================================================
# LOAD DATA
# ============================================================

print_section("LOADING DATA")

print(
    f"CSRNet version : Part {CSRNET_VERSION}"
)

print(
    f"Project root   : {ROOT}"
)

print(
    f"Labels         : {LABELS_FILE}"
)

print(
    f"Optical Flow   : {FLOW_FILE}"
)

CSRNET_FILE = find_csrnet_file()

print(
    f"CSRNet         : {CSRNET_FILE}"
)

print(
    f"Output         : {OUTPUT_DIR}"
)


labels = pd.read_csv(
    LABELS_FILE
)

flow = pd.read_csv(
    FLOW_FILE
)

csrnet = pd.read_csv(
    CSRNET_FILE
)

print()

print(
    f"Labels rows       : {len(labels)}"
)

print(
    f"Optical Flow rows : {len(flow)}"
)

print(
    f"CSRNet rows       : {len(csrnet)}"
)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

print_section("COLUMN CHECK")

# NOTE:
# 'frame' is intentionally NOT required for labels.
# The project uses sequence_id + frame_id for alignment.

required_labels = [
    "sequence_id",
    "scene",
    "frame_id",
    "label"
]

required_flow = [
    "sequence_id",
    "scene",
    "frame_id",
    "frame",
    "mean_magnitude",
    "std_magnitude",
    "max_magnitude",
    "mean_angle",
    "mean_dx",
    "mean_dy",
    "motion_ratio",
    "mean_acceleration",
    "mean_divergence",
    "scene_change",
    "motion_entropy",
    "label"
]

required_csrnet = [
    "sequence_id",
    "scene",
    "frame_id",
    "frame",
    "count",
    "delta_count",
    "label"
]

columns_ok = True

columns_ok &= check_columns(
    labels,
    required_labels,
    "Labels"
)

columns_ok &= check_columns(
    flow,
    required_flow,
    "Optical Flow"
)

columns_ok &= check_columns(
    csrnet,
    required_csrnet,
    f"CSRNet-{CSRNET_VERSION}"
)

if not columns_ok:

    raise ValueError(
        "Required columns are missing. "
        "Fix the input CSV before continuing."
    )


# ============================================================
# ROW COUNT
# ============================================================

print_section("ROW COUNT VALIDATION")

EXPECTED_FRAMES = 7739

print(
    f"Expected frames : {EXPECTED_FRAMES}"
)

for name, df in [
    ("Labels", labels),
    ("Optical Flow", flow),
    (
        f"CSRNet-{CSRNET_VERSION}",
        csrnet
    )
]:

    if len(df) == EXPECTED_FRAMES:

        print(
            f"[PASS] {name}: {len(df)} rows"
        )

    else:

        print(
            f"[FAIL] {name}: {len(df)} rows "
            f"(expected {EXPECTED_FRAMES})"
        )


# ============================================================
# DUPLICATES
# ============================================================

print_section("DUPLICATE FRAME CHECK")

KEY_COLS = [
    "sequence_id",
    "frame_id"
]

for name, df in [
    ("Labels", labels),
    ("Optical Flow", flow),
    (
        f"CSRNet-{CSRNET_VERSION}",
        csrnet
    )
]:

    duplicates = df.duplicated(
        subset=KEY_COLS
    ).sum()

    if duplicates == 0:

        print(
            f"[PASS] {name}: "
            "no duplicate sequence/frame pairs"
        )

    else:

        print(
            f"[FAIL] {name}: "
            f"{duplicates} duplicate rows"
        )


# ============================================================
# SEQUENCE VALIDATION
# ============================================================

print_section("SEQUENCE VALIDATION")

EXPECTED_SEQUENCE_LENGTHS = {

    1: 625,
    2: 828,
    3: 549,
    4: 685,
    5: 769,
    6: 579,
    7: 895,
    8: 667,
    9: 658,
    10: 677,
    11: 807
}

sequence_results = []

for seq_id, expected_length in (
    EXPECTED_SEQUENCE_LENGTHS.items()
):

    subset = labels[
        labels["sequence_id"] == seq_id
    ]

    actual_length = len(subset)

    status = (
        "PASS"
        if actual_length == expected_length
        else "FAIL"
    )

    sequence_results.append({

        "sequence_id": seq_id,

        "expected_frames":
            expected_length,

        "actual_frames":
            actual_length,

        "status":
            status
    })

    print(
        f"Seq {seq_id:02d}: "
        f"{actual_length}/{expected_length} "
        f"-> {status}"
    )


sequence_df = pd.DataFrame(
    sequence_results
)

sequence_df.to_csv(
    OUTPUT_DIR / "sequence_validation.csv",
    index=False
)


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print_section("LABEL DISTRIBUTION")

label_counts = (
    labels["label"]
    .value_counts()
    .rename_axis("label")
    .reset_index(name="count")
)

label_counts["percentage"] = (
    label_counts["count"]
    / len(labels)
    * 100
)

print(
    label_counts.to_string(
        index=False
    )
)

label_counts.to_csv(
    OUTPUT_DIR / "label_statistics.csv",
    index=False
)


# ============================================================
# DATASET ALIGNMENT
# ============================================================

print_section("CROSS-DATASET ALIGNMENT")

label_keys = set(
    map(
        tuple,
        labels[KEY_COLS].to_numpy()
    )
)

flow_keys = set(
    map(
        tuple,
        flow[KEY_COLS].to_numpy()
    )
)

csrnet_keys = set(
    map(
        tuple,
        csrnet[KEY_COLS].to_numpy()
    )
)

labels_flow_missing = (
    label_keys - flow_keys
)

flow_labels_missing = (
    flow_keys - label_keys
)

labels_csrnet_missing = (
    label_keys - csrnet_keys
)

csrnet_labels_missing = (
    csrnet_keys - label_keys
)

print(
    "Labels vs Flow missing:",
    len(labels_flow_missing)
)

print(
    "Flow vs Labels missing:",
    len(flow_labels_missing)
)

print(
    "Labels vs CSRNet missing:",
    len(labels_csrnet_missing)
)

print(
    "CSRNet vs Labels missing:",
    len(csrnet_labels_missing)
)

if (
    label_keys == flow_keys
    and label_keys == csrnet_keys
):

    print(
        "[PASS] All three datasets "
        "are frame-aligned."
    )

else:

    print(
        "[FAIL] Dataset alignment "
        "problem detected."
    )


# ============================================================
# LABEL CONSISTENCY
# ============================================================

print_section("LABEL CONSISTENCY")

flow_label_check = flow.merge(
    labels[
        KEY_COLS + ["label"]
    ],
    on=KEY_COLS,
    how="left",
    suffixes=(
        "_flow",
        "_label"
    )
)

flow_label_mismatch = (
    flow_label_check["label_flow"]
    != flow_label_check["label_label"]
).sum()

print(
    "Optical Flow label mismatches:",
    flow_label_mismatch
)


csrnet_label_check = csrnet.merge(
    labels[
        KEY_COLS + ["label"]
    ],
    on=KEY_COLS,
    how="left",
    suffixes=(
        "_csrnet",
        "_label"
    )
)

csrnet_label_mismatch = (
    csrnet_label_check["label_csrnet"]
    != csrnet_label_check["label_label"]
).sum()

print(
    f"CSRNet-{CSRNET_VERSION} "
    f"label mismatches:",
    csrnet_label_mismatch
)


# ============================================================
# SEQUENCE BOUNDARY CHECK
# ============================================================

print_section("SEQUENCE BOUNDARY CHECK")

flow_sorted = (
    flow
    .sort_values(
        ["sequence_id", "frame_id"]
    )
    .reset_index(drop=True)
)

flow_sorted["previous_sequence"] = (
    flow_sorted["sequence_id"].shift(1)
)

boundary_rows = flow_sorted[
    flow_sorted["sequence_id"]
    != flow_sorted["previous_sequence"]
].copy()

print(
    "Sequence starts detected:",
    len(boundary_rows)
)

print(
    boundary_rows[
        [
            "sequence_id",
            "frame_id"
        ]
    ].to_string(index=False)
)


# ============================================================
# OPTICAL FLOW LABEL STATISTICS
# ============================================================

print_section(
    "NORMAL vs RISK MOTION STATISTICS"
)

MOTION_FEATURES = [

    "mean_magnitude",

    "std_magnitude",

    "max_magnitude",

    "motion_ratio",

    "mean_acceleration",

    "mean_divergence",

    "scene_change",

    "motion_entropy"
]

stats_rows = []

for feature in MOTION_FEATURES:

    grouped = (
        flow
        .groupby("label")[feature]
        .agg(
            [
                "count",
                "mean",
                "std",
                "min",
                "median",
                "max"
            ]
        )
        .reset_index()
    )

    for _, row in grouped.iterrows():

        stats_rows.append({

            "feature":
                feature,

            "label":
                row["label"],

            "count":
                row["count"],

            "mean":
                row["mean"],

            "std":
                row["std"],

            "min":
                row["min"],

            "median":
                row["median"],

            "max":
                row["max"]
        })


stats_df = pd.DataFrame(
    stats_rows
)

print(
    stats_df.to_string(
        index=False
    )
)

stats_df.to_csv(
    OUTPUT_DIR
    / "motion_label_statistics.csv",
    index=False
)


# ============================================================
# CSRNET COUNT STATISTICS BY LABEL
# ============================================================

print_section(
    f"CSRNet-{CSRNET_VERSION} COUNT "
    "STATISTICS"
)

csrnet_label_stats = (
    csrnet
    .groupby("label")
    [["count", "delta_count"]]
    .agg(
        [
            "count",
            "mean",
            "std",
            "min",
            "median",
            "max"
        ]
    )
)

print(
    csrnet_label_stats.to_string()
)

csrnet_label_stats.to_csv(
    OUTPUT_DIR
    / "csrnet_count_statistics.csv"
)


# ============================================================
# OUTLIER CHECK
# ============================================================

print_section("OUTLIER CHECK")

outlier_rows = []

for feature in MOTION_FEATURES:

    q1 = flow[feature].quantile(0.25)

    q3 = flow[feature].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr

    upper = q3 + 1.5 * iqr

    outlier_count = (
        (flow[feature] < lower)
        |
        (flow[feature] > upper)
    ).sum()

    outlier_rows.append({

        "feature":
            feature,

        "Q1":
            q1,

        "Q3":
            q3,

        "IQR":
            iqr,

        "lower_bound":
            lower,

        "upper_bound":
            upper,

        "outlier_count":
            outlier_count,

        "outlier_percentage":
            outlier_count
            / len(flow)
            * 100
    })


outlier_df = pd.DataFrame(
    outlier_rows
)

print(
    outlier_df.to_string(
        index=False
    )
)

outlier_df.to_csv(
    OUTPUT_DIR
    / "outlier_statistics.csv",
    index=False
)


# ============================================================
# UMN TRANSITION FRAMES
# ============================================================

print_section(
    "NORMAL -> RISK TRANSITION ANALYSIS"
)

# Global frame IDs where abnormal/risk starts
TRANSITIONS = {

    1: 484,

    2: 1290,

    3: 1756,

    4: 2565,

    5: 3179,

    6: 3906,

    7: 4769,

    8: 5384,

    9: 6148,

    10: 6825,

    11: 7649
}

BEFORE = 30
AFTER = 30

transition_results = []

for seq_id, transition_frame in (
    TRANSITIONS.items()
):

    seq_flow = flow[
        flow["sequence_id"] == seq_id
    ].copy()

    seq_flow = seq_flow.sort_values(
        "frame_id"
    )

    target = seq_flow[
        seq_flow["frame_id"]
        == transition_frame
    ]

    if target.empty:

        print(
            f"[WARNING] Seq {seq_id}: "
            f"frame {transition_frame} "
            "not found"
        )

        continue

    local_frame = int(
        target.iloc[0]["frame_id"]
    )

    window = seq_flow[
        (
            seq_flow["frame_id"]
            >= local_frame - BEFORE
        )
        &
        (
            seq_flow["frame_id"]
            <= local_frame + AFTER
        )
    ].copy()

    window["relative_frame"] = (
        window["frame_id"]
        - local_frame
    )

    window["sequence_id"] = seq_id

    transition_results.append(

        window[
            [
                "sequence_id",
                "frame_id",
                "relative_frame",
                "label",
                "mean_magnitude",
                "motion_ratio",
                "mean_acceleration",
                "mean_divergence",
                "scene_change",
                "motion_entropy"
            ]
        ]
    )

    print(
        f"Seq {seq_id:02d}: "
        f"transition at frame "
        f"{local_frame}"
    )


if transition_results:

    transition_df = pd.concat(
        transition_results,
        ignore_index=True
    )

else:

    transition_df = pd.DataFrame()


transition_df.to_csv(
    OUTPUT_DIR
    / "transition_analysis.csv",
    index=False
)


# ============================================================
# BEFORE / AFTER SUMMARY
# ============================================================

print_section(
    "BEFORE vs AFTER TRANSITION"
)

transition_summary = []

for seq_id in TRANSITIONS.keys():

    seq_data = transition_df[
        transition_df["sequence_id"]
        == seq_id
    ]

    if seq_data.empty:
        continue

    before = seq_data[
        seq_data["relative_frame"] < 0
    ]

    after = seq_data[
        seq_data["relative_frame"] >= 0
    ]

    row = {
        "sequence_id": seq_id
    }

    for feature in [

        "mean_magnitude",

        "motion_ratio",

        "mean_acceleration",

        "mean_divergence",

        "scene_change",

        "motion_entropy"
    ]:

        before_mean = (
            before[feature].mean()
        )

        after_mean = (
            after[feature].mean()
        )

        row[
            f"{feature}_before"
        ] = before_mean

        row[
            f"{feature}_after"
        ] = after_mean

        row[
            f"{feature}_change"
        ] = (
            after_mean
            - before_mean
        )

    transition_summary.append(row)


transition_summary_df = pd.DataFrame(
    transition_summary
)

print(
    transition_summary_df.to_string(
        index=False
    )
)

transition_summary_df.to_csv(
    OUTPUT_DIR
    / "transition_summary.csv",
    index=False
)


# ============================================================
# TRANSITION PLOTS
# ============================================================

print_section(
    "CREATING TRANSITION PLOTS"
)

PLOT_FEATURES = [

    "mean_magnitude",

    "motion_ratio",

    "mean_acceleration",

    "mean_divergence"
]

for seq_id in TRANSITIONS.keys():

    seq_data = transition_df[
        transition_df["sequence_id"]
        == seq_id
    ]

    if seq_data.empty:
        continue

    for feature in PLOT_FEATURES:

        plt.figure(
            figsize=(10, 5)
        )

        plt.plot(
            seq_data["relative_frame"],
            seq_data[feature],
            linewidth=1.5
        )

        plt.axvline(
            x=0,
            linestyle="--",
            label="NORMAL -> RISK"
        )

        plt.xlabel(
            "Frames relative to transition"
        )

        plt.ylabel(
            feature
        )

        plt.title(
            f"UMN Sequence {seq_id} - "
            f"{feature} "
            f"(CSRNet-{CSRNET_VERSION})"
        )

        plt.legend()

        plt.grid(
            alpha=0.3
        )

        filename = (
            f"seq_{seq_id:02d}_"
            f"{feature}.png"
        )

        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / filename,
            dpi=150
        )

        plt.close()


# ============================================================
# CSRNET + OPTICAL FLOW CORRELATION
# ============================================================

print_section(
    f"CSRNet-{CSRNET_VERSION} + "
    "OPTICAL FLOW CORRELATION"
)

combined = (
    csrnet[
        KEY_COLS
        + [
            "count",
            "delta_count"
        ]
    ]
    .merge(
        flow[
            KEY_COLS
            + MOTION_FEATURES
        ],
        on=KEY_COLS,
        how="inner"
    )
)

CORRELATION_FEATURES = [

    "count",

    "delta_count"

] + MOTION_FEATURES

correlation_matrix = (
    combined[
        CORRELATION_FEATURES
    ].corr()
)

print(
    correlation_matrix.to_string()
)

correlation_matrix.to_csv(
    OUTPUT_DIR
    / "feature_correlation_matrix.csv"
)


# ============================================================
# COMBINED FEATURE SUMMARY
# ============================================================

print_section(
    "FUSED FEATURE SUMMARY"
)

fused_features = [

    "count",

    "delta_count",

    "mean_magnitude",

    "motion_ratio",

    "mean_acceleration",

    "mean_divergence",

    "scene_change",

    "motion_entropy"
]

fused_label_stats = (
    combined
    .groupby(
        flow.loc[
            combined.index,
            "label"
        ]
    )[fused_features]
    .mean()
)

# Safer direct merge for labels
combined_with_labels = combined.merge(
    labels[
        KEY_COLS + ["label"]
    ],
    on=KEY_COLS,
    how="left"
)

fused_label_stats = (
    combined_with_labels
    .groupby("label")[fused_features]
    .mean()
)

print(
    fused_label_stats.to_string()
)

fused_label_stats.to_csv(
    OUTPUT_DIR
    / "fused_feature_label_means.csv"
)


# ============================================================
# FINAL REPORT
# ============================================================

print_section(
    "FINAL VALIDATION REPORT"
)

report_lines = []

report_lines.append(
    "UMN Optical Flow + CSRNet Validation Report"
)

report_lines.append(
    "=" * 55
)

report_lines.append(
    f"CSRNet version: Part {CSRNET_VERSION}"
)

report_lines.append(
    f"Expected frames: {EXPECTED_FRAMES}"
)

report_lines.append(
    f"Labels rows: {len(labels)}"
)

report_lines.append(
    f"Optical Flow rows: {len(flow)}"
)

report_lines.append(
    f"CSRNet rows: {len(csrnet)}"
)

report_lines.append(
    f"Flow label mismatches: "
    f"{flow_label_mismatch}"
)

report_lines.append(
    f"CSRNet label mismatches: "
    f"{csrnet_label_mismatch}"
)

report_lines.append(
    f"Duplicate flow frames: "
    f"{flow.duplicated(subset=KEY_COLS).sum()}"
)

report_lines.append(
    f"Number of sequences: "
    f"{labels['sequence_id'].nunique()}"
)

report_lines.append("")

report_lines.append(
    "Label distribution:"
)

for _, row in label_counts.iterrows():

    report_lines.append(

        f"  {row['label']}: "
        f"{int(row['count'])} "
        f"({row['percentage']:.2f}%)"
    )

report_lines.append("")

report_lines.append(
    f"Transition analysis completed for "
    f"{len(transition_summary_df)} sequences."
)

report_lines.append("")

report_lines.append(
    "This validation checks data integrity, "
    "motion statistics, transitions and "
    "CSRNet/Optical-Flow feature relationships."
)

report_lines.append(
    "It does NOT train or evaluate the final LSTM."
)

report_lines.append(
    "CSRNet-A is currently treated as the "
    "primary candidate; CSRNet-B is retained "
    "for later comparison/ablation."
)


REPORT_FILE = (
    OUTPUT_DIR
    / "validation_report.txt"
)

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "\n".join(report_lines)
    )


# ============================================================
# DONE
# ============================================================

print()
print("=" * 70)
print(
    f"CSRNet-{CSRNET_VERSION} "
    "VALIDATION COMPLETE"
)
print("=" * 70)

print()
print(
    "Generated files:"
)

for file in sorted(
    OUTPUT_DIR.rglob("*")
):

    if file.is_file():

        print(
            " -",
            file.relative_to(
                OUTPUT_DIR
            )
        )

print()
print(
    f"Validation output:\n"
    f"{OUTPUT_DIR}"
)