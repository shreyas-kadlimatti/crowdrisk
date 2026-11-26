import os
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# ============================================================
# PATHS
# ============================================================

FUSED_PATH = "outputs/umn_risk/feature_fusion/umn_cmn_fused_features_A.csv"
SPLIT_PATH = "outputs/umn_risk/splits/umn_scene_split.csv"

OUTPUT_DIR = "outputs/umn_risk/normalized"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "umn_normalized_features_A.csv")
SCALER_PATH = os.path.join(OUTPUT_DIR, "scaler_A.pkl")


# ============================================================
# FEATURES
# ============================================================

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
# EXPECTED SPLIT
# ============================================================

EXPECTED_SPLITS = {
    "TRAIN": {1, 3, 4, 5, 6, 8},
    "VAL": {2, 7},
    "TEST": {9, 10, 11},
}


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("UMN FEATURE NORMALIZATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\nLoading fused features:")
    print(FUSED_PATH)

    df = pd.read_csv(FUSED_PATH)

    print(f"Loaded fused rows: {len(df)}")

    print("\nLoading split file:")
    print(SPLIT_PATH)

    split_df = pd.read_csv(SPLIT_PATH)

    print(f"Loaded split rows: {len(split_df)}")

    # --------------------------------------------------------
    # Validate required columns
    # --------------------------------------------------------

    required_fused = {
        "sequence_id",
        "scene",
        "frame_id",
        "frame",
        "label",
        *FEATURE_COLUMNS,
    }

    required_split = {
        "sequence_id",
        "frame_id",
        "split",
    }

    missing_fused = required_fused - set(df.columns)
    missing_split = required_split - set(split_df.columns)

    if missing_fused:
        raise ValueError(
            f"Missing fused columns: {sorted(missing_fused)}"
        )

    if missing_split:
        raise ValueError(
            f"Missing split columns: {sorted(missing_split)}"
        )

    print("[PASS] Required columns present")

    # --------------------------------------------------------
    # Validate row counts
    # --------------------------------------------------------

    if len(df) != 7739:
        raise ValueError(
            f"Expected 7739 fused rows, found {len(df)}"
        )

    if len(split_df) != 7739:
        raise ValueError(
            f"Expected 7739 split rows, found {len(split_df)}"
        )

    print("[PASS] Both datasets contain 7739 rows")

    # --------------------------------------------------------
    # Validate split keys
    # --------------------------------------------------------

    key_cols = ["sequence_id", "frame_id"]

    if split_df.duplicated(key_cols).sum() != 0:
        raise ValueError(
            "Duplicate sequence_id/frame_id pairs found in split file"
        )

    if df.duplicated(key_cols).sum() != 0:
        raise ValueError(
            "Duplicate sequence_id/frame_id pairs found in fused data"
        )

    print("[PASS] No duplicate sequence/frame pairs")

    # --------------------------------------------------------
    # Merge split assignment
    # --------------------------------------------------------

    df = df.merge(
        split_df[key_cols + ["split"]],
        on=key_cols,
        how="left",
        validate="one_to_one",
    )

    if df["split"].isna().any():
        raise ValueError(
            "Some fused rows did not receive a split assignment"
        )

    print("[PASS] Every frame received a split assignment")

    # --------------------------------------------------------
    # Validate sequence → split mapping
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SEQUENCE / SPLIT VALIDATION")
    print("=" * 70)

    for split_name, expected_sequences in EXPECTED_SPLITS.items():

        actual_sequences = set(
            df.loc[df["split"] == split_name, "sequence_id"]
        )

        if actual_sequences != expected_sequences:
            raise ValueError(
                f"{split_name} sequence mismatch. "
                f"Expected {sorted(expected_sequences)}, "
                f"found {sorted(actual_sequences)}"
            )

        print(
            f"{split_name:5s} | "
            f"Sequences: {sorted(actual_sequences)} | PASS"
        )

    # --------------------------------------------------------
    # Check sequence overlap
    # --------------------------------------------------------

    sequence_sets = {
        split: set(df.loc[df["split"] == split, "sequence_id"])
        for split in EXPECTED_SPLITS
    }

    for split_a, sequences_a in sequence_sets.items():
        for split_b, sequences_b in sequence_sets.items():

            if split_a >= split_b:
                continue

            overlap = sequences_a & sequences_b

            if overlap:
                raise ValueError(
                    f"Sequence overlap between {split_a} and {split_b}: "
                    f"{sorted(overlap)}"
                )

    print("[PASS] No sequence overlap")

    # --------------------------------------------------------
    # Check missing feature values
    # --------------------------------------------------------

    missing_values = df[FEATURE_COLUMNS].isna().sum()

    if missing_values.sum() != 0:
        print("\nMissing feature values:")
        print(missing_values[missing_values > 0])
        raise ValueError("Missing feature values detected")

    print("[PASS] No missing feature values")

    # --------------------------------------------------------
    # Check infinite values
    # --------------------------------------------------------

    infinite_count = np.isinf(
        df[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).sum()

    if infinite_count != 0:
        raise ValueError(
            f"Found {infinite_count} infinite feature values"
        )

    print("[PASS] No infinite feature values")

    # ========================================================
    # FIT SCALER ON TRAIN ONLY
    # ========================================================

    print("\n" + "=" * 70)
    print("SCALER FIT")
    print("=" * 70)

    train_mask = df["split"] == "TRAIN"

    train_features = df.loc[
        train_mask,
        FEATURE_COLUMNS
    ].copy()

    print(f"Training rows used for scaler fitting: {len(train_features)}")

    scaler = StandardScaler()

    scaler.fit(train_features)

    print("[PASS] StandardScaler fitted using TRAIN only")

    # --------------------------------------------------------
    # Show learned parameters
    # --------------------------------------------------------

    print("\nTRAIN SCALER PARAMETERS")
    print("-" * 70)

    for feature, mean, std in zip(
        FEATURE_COLUMNS,
        scaler.mean_,
        scaler.scale_,
    ):
        print(
            f"{feature:20s} | "
            f"mean = {mean:10.6f} | "
            f"std = {std:10.6f}"
        )

    # ========================================================
    # TRANSFORM ALL SPLITS
    # ========================================================

    df_normalized = df.copy()

    df_normalized[FEATURE_COLUMNS] = scaler.transform(
        df[FEATURE_COLUMNS]
    )

    print("\n[PASS] TRAIN transformed")
    print("[PASS] VAL transformed using TRAIN scaler")
    print("[PASS] TEST transformed using TRAIN scaler")

    # --------------------------------------------------------
    # Preserve chronological order
    # --------------------------------------------------------

    df_normalized = df_normalized.sort_values(
        ["sequence_id", "frame_id"]
    ).reset_index(drop=True)

    # ========================================================
    # VALIDATE NORMALIZATION
    # ========================================================

    print("\n" + "=" * 70)
    print("NORMALIZATION VALIDATION")
    print("=" * 70)

    train_normalized = df_normalized.loc[
        df_normalized["split"] == "TRAIN",
        FEATURE_COLUMNS
    ]

    train_means = train_normalized.mean()
    train_stds = train_normalized.std(ddof=0)

    print("\nTRAIN normalized statistics:")

    for feature in FEATURE_COLUMNS:
        print(
            f"{feature:20s} | "
            f"mean = {train_means[feature]: .6f} | "
            f"std = {train_stds[feature]: .6f}"
        )

    # Check that TRAIN is approximately zero mean / unit variance

    if not np.allclose(
        train_means.values,
        0.0,
        atol=1e-6,
    ):
        raise ValueError(
            "TRAIN normalized means are not approximately zero"
        )

    if not np.allclose(
        train_stds.values,
        1.0,
        atol=1e-6,
    ):
        raise ValueError(
            "TRAIN normalized standard deviations are not approximately one"
        )

    print("\n[PASS] TRAIN mean ≈ 0")
    print("[PASS] TRAIN std ≈ 1")

    # --------------------------------------------------------
    # Check row count after transformation
    # --------------------------------------------------------

    if len(df_normalized) != 7739:
        raise ValueError(
            "Row count changed during normalization"
        )

    print("[PASS] Row count preserved: 7739")

    # --------------------------------------------------------
    # Check split counts
    # --------------------------------------------------------

    print("\nSPLIT COUNTS")

    for split_name in ["TRAIN", "VAL", "TEST"]:

        count = (df_normalized["split"] == split_name).sum()

        print(
            f"{split_name:5s}: {count:4d} frames"
        )

    # ========================================================
    # SAVE
    # ========================================================

    df_normalized.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    print("\n" + "=" * 70)
    print("OUTPUT")
    print("=" * 70)

    print(f"\nNormalized CSV:")
    print(OUTPUT_CSV)

    print(f"\nScaler:")
    print(SCALER_PATH)

    print("\n" + "=" * 70)
    print("NORMALIZATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()