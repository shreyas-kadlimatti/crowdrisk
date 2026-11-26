from pathlib import Path
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------
# Input files
# ------------------------------------------------------------

CSRNET_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "umn_risk"
    / "csrnet"
    / "umn_csrnet_features.csv"
)

FLOW_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "umn_risk"
    / "optical_flow"
    / "umn_optical_flow_features.csv"
)

LABEL_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "umn_risk"
    / "labels"
    / "umn_frame_labels.csv"
)

# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "umn_risk"
    / "feature_fusion"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "umn_cmn_fused_features_A.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

CSRNET_FEATURES = [
    "count",
    "delta_count",
]

FLOW_FEATURES = [
    "mean_magnitude",
    "motion_ratio",
    "mean_acceleration",
    "mean_divergence",
    "scene_change",
    "motion_entropy",
]

KEY_COLUMNS = [
    "sequence_id",
    "frame_id",
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING UMN FEATURE DATA")
print("=" * 70)

print("\nLoading CSRNet-A...")
csrnet_df = pd.read_csv(CSRNET_FILE)

print("Loading Optical Flow...")
flow_df = pd.read_csv(FLOW_FILE)

print("Loading UMN labels...")
labels_df = pd.read_csv(LABEL_FILE)

print(f"\nCSRNet-A rows   : {len(csrnet_df)}")
print(f"Optical Flow rows: {len(flow_df)}")
print(f"Labels rows      : {len(labels_df)}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("COLUMN VALIDATION")
print("=" * 70)

required_csrnet = set(
    KEY_COLUMNS
    + ["scene", "frame", "label"]
    + CSRNET_FEATURES
)

required_flow = set(
    KEY_COLUMNS
    + ["scene", "frame", "label"]
    + FLOW_FEATURES
)

required_labels = set(
    KEY_COLUMNS
    + ["scene", "label"]
)

missing_csrnet = required_csrnet - set(csrnet_df.columns)
missing_flow = required_flow - set(flow_df.columns)
missing_labels = required_labels - set(labels_df.columns)

if missing_csrnet:
    raise ValueError(
        f"Missing CSRNet-A columns: {sorted(missing_csrnet)}"
    )

if missing_flow:
    raise ValueError(
        f"Missing Optical Flow columns: {sorted(missing_flow)}"
    )

if missing_labels:
    raise ValueError(
        f"Missing label columns: {sorted(missing_labels)}"
    )

print("[PASS] CSRNet-A columns OK")
print("[PASS] Optical Flow columns OK")
print("[PASS] Label columns OK")


# ============================================================
# DUPLICATE CHECK
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATE KEY CHECK")
print("=" * 70)

csrnet_duplicates = csrnet_df.duplicated(
    subset=KEY_COLUMNS
).sum()

flow_duplicates = flow_df.duplicated(
    subset=KEY_COLUMNS
).sum()

label_duplicates = labels_df.duplicated(
    subset=KEY_COLUMNS
).sum()

print(f"CSRNet-A duplicate keys   : {csrnet_duplicates}")
print(f"Optical Flow duplicate keys: {flow_duplicates}")
print(f"Label duplicate keys      : {label_duplicates}")

if csrnet_duplicates > 0:
    raise ValueError("Duplicate CSRNet-A sequence/frame keys found.")

if flow_duplicates > 0:
    raise ValueError("Duplicate Optical Flow sequence/frame keys found.")

if label_duplicates > 0:
    raise ValueError("Duplicate label sequence/frame keys found.")

print("[PASS] No duplicate keys")


# ============================================================
# FRAME COUNT CHECK
# ============================================================

print("\n" + "=" * 70)
print("FRAME COUNT CHECK")
print("=" * 70)

EXPECTED_FRAMES = 7739

if len(csrnet_df) != EXPECTED_FRAMES:
    raise ValueError(
        f"Unexpected CSRNet-A rows: {len(csrnet_df)}"
    )

if len(flow_df) != EXPECTED_FRAMES:
    raise ValueError(
        f"Unexpected Optical Flow rows: {len(flow_df)}"
    )

if len(labels_df) != EXPECTED_FRAMES:
    raise ValueError(
        f"Unexpected label rows: {len(labels_df)}"
    )

print(f"Expected frames : {EXPECTED_FRAMES}")
print(f"CSRNet-A        : {len(csrnet_df)}")
print(f"Optical Flow    : {len(flow_df)}")
print(f"Labels          : {len(labels_df)}")
print("[PASS] All datasets contain 7739 frames")


# ============================================================
# SORT DATA
# ============================================================

csrnet_df = csrnet_df.sort_values(
    KEY_COLUMNS
).reset_index(drop=True)

flow_df = flow_df.sort_values(
    KEY_COLUMNS
).reset_index(drop=True)

labels_df = labels_df.sort_values(
    KEY_COLUMNS
).reset_index(drop=True)


# ============================================================
# CHECK KEY ALIGNMENT
# ============================================================

print("\n" + "=" * 70)
print("KEY ALIGNMENT CHECK")
print("=" * 70)

csrnet_keys = set(
    zip(
        csrnet_df["sequence_id"],
        csrnet_df["frame_id"]
    )
)

flow_keys = set(
    zip(
        flow_df["sequence_id"],
        flow_df["frame_id"]
    )
)

label_keys = set(
    zip(
        labels_df["sequence_id"],
        labels_df["frame_id"]
    )
)

print(
    f"CSRNet-A keys   : {len(csrnet_keys)}"
)

print(
    f"Optical Flow keys: {len(flow_keys)}"
)

print(
    f"Label keys      : {len(label_keys)}"
)

if csrnet_keys != flow_keys:
    raise ValueError(
        "CSRNet-A and Optical Flow frame keys do not match."
    )

if csrnet_keys != label_keys:
    raise ValueError(
        "CSRNet-A and Labels frame keys do not match."
    )

print("[PASS] All frame keys are aligned")


# ============================================================
# MERGE CSRNet + OPTICAL FLOW
# ============================================================

print("\n" + "=" * 70)
print("FEATURE FUSION")
print("=" * 70)

# Keep only the required columns from CSRNet
csrnet_selected = csrnet_df[
    KEY_COLUMNS
    + ["scene", "frame", "label"]
    + CSRNET_FEATURES
].copy()

# Keep only the required columns from Optical Flow
flow_selected = flow_df[
    KEY_COLUMNS
    + FLOW_FEATURES
].copy()

# Merge using sequence_id + frame_id
fused_df = pd.merge(
    csrnet_selected,
    flow_selected,
    on=KEY_COLUMNS,
    how="inner",
    validate="one_to_one"
)


# ============================================================
# ADD LABEL FROM OFFICIAL LABEL FILE
# ============================================================

label_selected = labels_df[
    KEY_COLUMNS
    + ["label"]
].copy()

label_selected = label_selected.rename(
    columns={"label": "label_reference"}
)

fused_df = pd.merge(
    fused_df,
    label_selected,
    on=KEY_COLUMNS,
    how="inner",
    validate="one_to_one"
)


# ============================================================
# LABEL CONSISTENCY CHECK
# ============================================================

print("\nChecking label consistency...")

label_mismatch = (
    fused_df["label"] != fused_df["label_reference"]
)

mismatch_count = label_mismatch.sum()

print(
    f"CSRNet label vs official label mismatches: "
    f"{mismatch_count}"
)

if mismatch_count > 0:
    raise ValueError(
        "Label mismatch detected between CSRNet and official labels."
    )

print("[PASS] Labels are consistent")


# ============================================================
# REMOVE DUPLICATE REFERENCE LABEL COLUMN
# ============================================================

fused_df = fused_df.drop(
    columns=["label_reference"]
)


# ============================================================
# FINAL COLUMN ORDER
# ============================================================

FINAL_COLUMNS = [
    "sequence_id",
    "scene",
    "frame_id",
    "frame",

    # CSRNet-A
    "count",
    "delta_count",

    # Optical Flow
    "mean_magnitude",
    "motion_ratio",
    "mean_acceleration",
    "mean_divergence",
    "scene_change",
    "motion_entropy",

    # Target
    "label",
]

fused_df = fused_df[FINAL_COLUMNS]


# ============================================================
# FINAL ROW VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL FUSED DATA VALIDATION")
print("=" * 70)

print(f"Fused rows: {len(fused_df)}")

if len(fused_df) != EXPECTED_FRAMES:
    raise RuntimeError(
        f"Expected {EXPECTED_FRAMES} fused rows, "
        f"but got {len(fused_df)}."
    )

if fused_df[FINAL_COLUMNS].isnull().any().any():
    null_counts = fused_df[FINAL_COLUMNS].isnull().sum()

    print("\nNull values found:")
    print(null_counts[null_counts > 0])

    raise ValueError(
        "Null values detected in fused features."
    )

print("[PASS] 7739 fused rows")
print("[PASS] No missing values")
print("[PASS] Correct feature structure")


# ============================================================
# SEQUENCE VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("SEQUENCE VALIDATION")
print("=" * 70)

sequence_counts = (
    fused_df
    .groupby("sequence_id")
    .size()
)

print(sequence_counts.to_string())

expected_sequence_counts = {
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
    11: 807,
}

for sequence_id, expected_count in expected_sequence_counts.items():

    actual_count = sequence_counts.get(
        sequence_id,
        0
    )

    if actual_count != expected_count:
        raise ValueError(
            f"Sequence {sequence_id}: "
            f"expected {expected_count}, "
            f"got {actual_count}"
        )

print("[PASS] All 11 sequence lengths are correct")


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION")
print("=" * 70)

label_counts = fused_df["label"].value_counts()

print(label_counts)

expected_normal = 5983
expected_risk = 1756

if label_counts.get("NORMAL", 0) != expected_normal:
    raise ValueError(
        "Unexpected NORMAL frame count."
    )

if label_counts.get("RISK", 0) != expected_risk:
    raise ValueError(
        "Unexpected RISK frame count."
    )

print("[PASS] Label distribution is correct")


# ============================================================
# FEATURE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FUSED FEATURE SUMMARY")
print("=" * 70)

print(
    fused_df[
        CSRNET_FEATURES + FLOW_FEATURES
    ].describe().round(4)
)


# ============================================================
# SAVE OUTPUT
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fused_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("FEATURE FUSION COMPLETE")
print("=" * 70)

print(f"Total fused rows : {len(fused_df)}")

print("\nFeatures:")
for feature in CSRNET_FEATURES + FLOW_FEATURES:
    print(f"  - {feature}")

print("\nOutput:")
print(OUTPUT_FILE)

print("\nFirst 5 rows:")
print(
    fused_df.head().to_string(index=False)
)

print("=" * 70)