import os
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

INPUT_CSV = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "umn_risk",
    "feature_fusion",
    "umn_cmn_fused_features_A.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "umn_risk",
    "splits"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "umn_scene_split.csv"
)


# ============================================================
# SCENE-AWARE SPLIT
# ============================================================
#
# TRAIN:
#   Seq 1  -> Lawn
#   Seq 3  -> Indoor
#   Seq 4  -> Indoor
#   Seq 5  -> Indoor
#   Seq 6  -> Indoor
#   Seq 8  -> Indoor
#
# VALIDATION:
#   Seq 2  -> Lawn
#   Seq 7  -> Indoor
#
# TEST:
#   Seq 9  -> Plaza
#   Seq 10 -> Plaza
#   Seq 11 -> Plaza
#
# IMPORTANT:
# The complete Plaza scene is kept completely unseen
# during training and validation.
# ============================================================

TRAIN_SEQUENCES = {1, 3, 4, 5, 6, 8}
VAL_SEQUENCES = {2, 7}
TEST_SEQUENCES = {9, 10, 11}


# Expected sequence lengths from UMN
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
    11: 807,
}


# ============================================================
# HELPER
# ============================================================

def assign_split(sequence_id):
    if sequence_id in TRAIN_SEQUENCES:
        return "TRAIN"

    if sequence_id in VAL_SEQUENCES:
        return "VAL"

    if sequence_id in TEST_SEQUENCES:
        return "TEST"

    raise ValueError(
        f"Sequence {sequence_id} is not assigned to any split."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("UMN SCENE-AWARE TRAIN / VALIDATION / TEST SPLIT")
    print("=" * 70)

    # --------------------------------------------------------
    # Load fused features
    # --------------------------------------------------------

    print("\nLoading:")
    print(INPUT_CSV)

    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(
            f"\nInput file not found:\n{INPUT_CSV}"
        )

    df = pd.read_csv(INPUT_CSV)

    print(f"\nLoaded rows: {len(df)}")

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = {
        "sequence_id",
        "scene",
        "frame_id",
        "frame",
        "count",
        "delta_count",
        "mean_magnitude",
        "motion_ratio",
        "mean_acceleration",
        "mean_divergence",
        "scene_change",
        "motion_entropy",
        "label",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"\nMissing required columns:\n{sorted(missing_columns)}"
        )

    print("[PASS] Required columns present")

    # --------------------------------------------------------
    # Duplicate check
    # --------------------------------------------------------

    duplicate_count = df.duplicated(
        subset=["sequence_id", "frame_id"]
    ).sum()

    print(f"\nDuplicate sequence/frame pairs: {duplicate_count}")

    if duplicate_count != 0:
        raise ValueError(
            "Duplicate sequence/frame pairs detected."
        )

    print("[PASS] No duplicate sequence/frame pairs")

    # --------------------------------------------------------
    # Total row check
    # --------------------------------------------------------

    expected_total = sum(EXPECTED_SEQUENCE_LENGTHS.values())

    print(f"\nExpected total rows: {expected_total}")
    print(f"Actual total rows:   {len(df)}")

    if len(df) != expected_total:
        raise ValueError(
            f"Expected {expected_total} rows, "
            f"but found {len(df)}."
        )

    print("[PASS] Total row count correct")

    # --------------------------------------------------------
    # Sequence validation
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SEQUENCE VALIDATION")
    print("=" * 70)

    actual_sequences = set(df["sequence_id"].unique())
    expected_sequences = set(EXPECTED_SEQUENCE_LENGTHS.keys())

    if actual_sequences != expected_sequences:
        raise ValueError(
            f"Unexpected sequence IDs.\n"
            f"Expected: {sorted(expected_sequences)}\n"
            f"Found:    {sorted(actual_sequences)}"
        )

    for seq_id, expected_length in EXPECTED_SEQUENCE_LENGTHS.items():

        actual_length = len(
            df[df["sequence_id"] == seq_id]
        )

        if actual_length != expected_length:
            raise ValueError(
                f"Sequence {seq_id}: "
                f"expected {expected_length}, "
                f"found {actual_length}"
            )

        scene = df.loc[
            df["sequence_id"] == seq_id,
            "scene"
        ].iloc[0]

        print(
            f"Seq {seq_id:02d} | "
            f"{scene:<6} | "
            f"{actual_length:4d} frames | PASS"
        )

    # --------------------------------------------------------
    # Assign split
    # --------------------------------------------------------

    df["split"] = df["sequence_id"].apply(assign_split)

    # --------------------------------------------------------
    # Verify no sequence overlap
    # --------------------------------------------------------

    train_seq = set(
        df.loc[df["split"] == "TRAIN", "sequence_id"]
    )

    val_seq = set(
        df.loc[df["split"] == "VAL", "sequence_id"]
    )

    test_seq = set(
        df.loc[df["split"] == "TEST", "sequence_id"]
    )

    if train_seq & val_seq:
        raise ValueError(
            f"TRAIN/VAL sequence overlap: {train_seq & val_seq}"
        )

    if train_seq & test_seq:
        raise ValueError(
            f"TRAIN/TEST sequence overlap: {train_seq & test_seq}"
        )

    if val_seq & test_seq:
        raise ValueError(
            f"VAL/TEST sequence overlap: {val_seq & test_seq}"
        )

    print("\n[PASS] No sequence overlap between splits")

    # --------------------------------------------------------
    # Split statistics
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SPLIT SUMMARY")
    print("=" * 70)

    split_counts = df["split"].value_counts()

    for split_name in ["TRAIN", "VAL", "TEST"]:

        count = int(split_counts.get(split_name, 0))

        percentage = (
            count / len(df) * 100
        )

        sequences = sorted(
            df.loc[
                df["split"] == split_name,
                "sequence_id"
            ].unique()
        )

        print(
            f"{split_name:<6} : "
            f"{count:4d} frames "
            f"({percentage:6.2f}%) | "
            f"Sequences: {sequences}"
        )

    # --------------------------------------------------------
    # Scene distribution
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SCENE DISTRIBUTION")
    print("=" * 70)

    scene_split = pd.crosstab(
        df["scene"],
        df["split"]
    )

    print(scene_split)

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("LABEL DISTRIBUTION")
    print("=" * 70)

    label_split = pd.crosstab(
        df["split"],
        df["label"]
    )

    print(label_split)

    # --------------------------------------------------------
    # Label percentages per split
    # --------------------------------------------------------

    print("\nLabel percentages within each split:")

    for split_name in ["TRAIN", "VAL", "TEST"]:

        subset = df[df["split"] == split_name]

        distribution = (
            subset["label"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

        print(f"\n{split_name}:")
        print(distribution)

    # --------------------------------------------------------
    # Check missing values
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("MISSING VALUE CHECK")
    print("=" * 70)

    missing_values = df.isnull().sum()

    total_missing = int(
        missing_values.sum()
    )

    print(f"Total missing values: {total_missing}")

    if total_missing != 0:

        print(
            missing_values[
                missing_values > 0
            ]
        )

        raise ValueError(
            "Missing values detected."
        )

    print("[PASS] No missing values")

    # --------------------------------------------------------
    # Check that every row belongs to exactly one split
    # --------------------------------------------------------

    if df["split"].isnull().any():
        raise ValueError(
            "Some rows were not assigned to a split."
        )

    print("[PASS] Every row assigned to exactly one split")

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\n" + "=" * 70)
    print("OUTPUT")
    print("=" * 70)

    print(f"\nSaved split file:")
    print(OUTPUT_CSV)

    print("\n" + "=" * 70)
    print("SPLIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()