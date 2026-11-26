import os
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

INPUT_PATH = "outputs/umn_risk/normalized/umn_normalized_features_A.csv"

OUTPUT_DIR = "outputs/umn_risk/temporal"

TRAIN_X_PATH = os.path.join(OUTPUT_DIR, "train_X.npy")
TRAIN_Y_PATH = os.path.join(OUTPUT_DIR, "train_y.npy")

VAL_X_PATH = os.path.join(OUTPUT_DIR, "val_X.npy")
VAL_Y_PATH = os.path.join(OUTPUT_DIR, "val_y.npy")

TEST_X_PATH = os.path.join(OUTPUT_DIR, "test_X.npy")
TEST_Y_PATH = os.path.join(OUTPUT_DIR, "test_y.npy")

METADATA_PATH = os.path.join(
    OUTPUT_DIR,
    "window_metadata.csv"
)


# ============================================================
# TEMPORAL SETTINGS
# ============================================================

WINDOW_SIZE = 16
STRIDE = 4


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
# EXPECTED SEQUENCE LENGTHS
# ============================================================

EXPECTED_LENGTHS = {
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
# LABEL ENCODING
# ============================================================

LABEL_MAP = {
    "NORMAL": 0,
    "RISK": 1,
}


# ============================================================
# CREATE WINDOWS FOR ONE SEQUENCE
# ============================================================

def create_windows(sequence_df):

    X = []
    y = []
    metadata = []

    sequence_id = int(sequence_df["sequence_id"].iloc[0])
    scene = sequence_df["scene"].iloc[0]
    split = sequence_df["split"].iloc[0]

    sequence_df = sequence_df.sort_values(
        "frame_id"
    ).reset_index(drop=True)

    features = sequence_df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    labels = sequence_df["label"].map(
        LABEL_MAP
    ).to_numpy(dtype=np.int64)

    frame_ids = sequence_df["frame_id"].to_numpy()

    n = len(sequence_df)

    for start in range(
        0,
        n - WINDOW_SIZE + 1,
        STRIDE
    ):

        end = start + WINDOW_SIZE

        window_features = features[start:end]

        # Label = final frame's label
        window_label = labels[end - 1]

        start_frame = int(frame_ids[start])
        end_frame = int(frame_ids[end - 1])

        X.append(window_features)
        y.append(window_label)

        metadata.append({
            "sequence_id": sequence_id,
            "scene": scene,
            "split": split,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "label": (
                "NORMAL"
                if window_label == 0
                else "RISK"
            ),
        })

    return X, y, metadata


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("UMN TEMPORAL WINDOW CREATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Create output directory automatically
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load normalized features
    # --------------------------------------------------------

    print("\nLoading:")
    print(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    print(f"Loaded rows: {len(df)}")

    # --------------------------------------------------------
    # Validate required columns
    # --------------------------------------------------------

    required_columns = {
        "sequence_id",
        "scene",
        "frame_id",
        "split",
        "label",
        *FEATURE_COLUMNS,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    print("[PASS] Required columns present")

    # --------------------------------------------------------
    # Validate total rows
    # --------------------------------------------------------

    if len(df) != 7739:
        raise ValueError(
            f"Expected 7739 rows, found {len(df)}"
        )

    print("[PASS] Total row count = 7739")

    # --------------------------------------------------------
    # Validate sequence lengths
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SEQUENCE VALIDATION")
    print("=" * 70)

    for sequence_id, expected_length in EXPECTED_LENGTHS.items():

        seq_df = df[
            df["sequence_id"] == sequence_id
        ]

        actual_length = len(seq_df)

        if actual_length != expected_length:
            raise ValueError(
                f"Seq {sequence_id}: "
                f"expected {expected_length}, "
                f"found {actual_length}"
            )

        print(
            f"Seq {sequence_id:02d} | "
            f"{actual_length:4d} frames | PASS"
        )

    # --------------------------------------------------------
    # Validate frame ordering
    # --------------------------------------------------------

    for sequence_id in EXPECTED_LENGTHS:

        seq_df = df[
            df["sequence_id"] == sequence_id
        ].sort_values("frame_id")

        frame_ids = seq_df["frame_id"].to_numpy()

        if len(frame_ids) != EXPECTED_LENGTHS[sequence_id]:
            raise ValueError(
                f"Frame count mismatch for sequence {sequence_id}"
            )

        if not np.all(np.diff(frame_ids) == 1):
            raise ValueError(
                f"Frame IDs are not continuous for sequence "
                f"{sequence_id}"
            )

    print(
        "[PASS] Frame IDs continuous within every sequence"
    )

    # --------------------------------------------------------
    # Validate labels
    # --------------------------------------------------------

    invalid_labels = set(
        df["label"].unique()
    ) - {"NORMAL", "RISK"}

    if invalid_labels:
        raise ValueError(
            f"Invalid labels: {invalid_labels}"
        )

    print("[PASS] Labels are NORMAL/RISK")

    # ========================================================
    # CREATE WINDOWS
    # ========================================================

    print("\n" + "=" * 70)
    print("WINDOW CREATION")
    print("=" * 70)

    all_X = {
        "TRAIN": [],
        "VAL": [],
        "TEST": [],
    }

    all_y = {
        "TRAIN": [],
        "VAL": [],
        "TEST": [],
    }

    all_metadata = []

    # Process each sequence independently.
    # This guarantees that no temporal window crosses
    # a sequence boundary.

    for sequence_id in EXPECTED_LENGTHS:

        seq_df = df[
            df["sequence_id"] == sequence_id
        ].copy()

        seq_df = seq_df.sort_values(
            "frame_id"
        ).reset_index(drop=True)

        # Every sequence must belong to exactly one split
        unique_splits = seq_df["split"].unique()

        if len(unique_splits) != 1:
            raise ValueError(
                f"Sequence {sequence_id} contains multiple splits: "
                f"{unique_splits}"
            )

        split = unique_splits[0]

        if split not in all_X:
            raise ValueError(
                f"Invalid split '{split}' for sequence {sequence_id}"
            )

        X_seq, y_seq, metadata_seq = create_windows(
            seq_df
        )

        all_X[split].extend(X_seq)
        all_y[split].extend(y_seq)
        all_metadata.extend(metadata_seq)

        print(
            f"Seq {sequence_id:02d} | "
            f"{split:5s} | "
            f"{len(X_seq):4d} windows"
        )

    # ========================================================
    # CONVERT TO NUMPY
    # ========================================================

    train_X = np.asarray(
        all_X["TRAIN"],
        dtype=np.float32
    )

    train_y = np.asarray(
        all_y["TRAIN"],
        dtype=np.int64
    )

    val_X = np.asarray(
        all_X["VAL"],
        dtype=np.float32
    )

    val_y = np.asarray(
        all_y["VAL"],
        dtype=np.int64
    )

    test_X = np.asarray(
        all_X["TEST"],
        dtype=np.float32
    )

    test_y = np.asarray(
        all_y["TEST"],
        dtype=np.int64
    )

    # ========================================================
    # SHAPE VALIDATION
    # ========================================================

    print("\n" + "=" * 70)
    print("WINDOW SHAPE VALIDATION")
    print("=" * 70)

    expected_feature_count = len(
        FEATURE_COLUMNS
    )

    if train_X.ndim != 3:
        raise ValueError(
            f"TRAIN X should be 3D, got {train_X.ndim}D"
        )

    if val_X.ndim != 3:
        raise ValueError(
            f"VAL X should be 3D, got {val_X.ndim}D"
        )

    if test_X.ndim != 3:
        raise ValueError(
            f"TEST X should be 3D, got {test_X.ndim}D"
        )

    expected_train_shape = (
        len(train_X),
        WINDOW_SIZE,
        expected_feature_count,
    )

    expected_val_shape = (
        len(val_X),
        WINDOW_SIZE,
        expected_feature_count,
    )

    expected_test_shape = (
        len(test_X),
        WINDOW_SIZE,
        expected_feature_count,
    )

    if train_X.shape != expected_train_shape:
        raise ValueError(
            f"Unexpected TRAIN shape: {train_X.shape}"
        )

    if val_X.shape != expected_val_shape:
        raise ValueError(
            f"Unexpected VAL shape: {val_X.shape}"
        )

    if test_X.shape != expected_test_shape:
        raise ValueError(
            f"Unexpected TEST shape: {test_X.shape}"
        )

    print(
        f"TRAIN X: {train_X.shape} | PASS"
    )

    print(
        f"VAL   X: {val_X.shape} | PASS"
    )

    print(
        f"TEST  X: {test_X.shape} | PASS"
    )

    # ========================================================
    # WINDOW LABEL DISTRIBUTION
    # ========================================================

    print("\n" + "=" * 70)
    print("WINDOW LABEL DISTRIBUTION")
    print("=" * 70)

    for split_name, y in [
        ("TRAIN", train_y),
        ("VAL", val_y),
        ("TEST", test_y),
    ]:

        normal = int(
            (y == 0).sum()
        )

        risk = int(
            (y == 1).sum()
        )

        print(
            f"{split_name:5s} | "
            f"NORMAL: {normal:4d} | "
            f"RISK: {risk:4d} | "
            f"TOTAL: {len(y):4d}"
        )

    # --------------------------------------------------------
    # Validate labels contain both classes where expected
    # --------------------------------------------------------

    for split_name, y in [
        ("TRAIN", train_y),
        ("VAL", val_y),
        ("TEST", test_y),
    ]:

        unique_labels = set(
            np.unique(y)
        )

        if not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"{split_name} contains invalid encoded labels"
            )

    print("[PASS] Window labels encoded as 0=NORMAL, 1=RISK")

    # ========================================================
    # NaN / INF CHECK
    # ========================================================

    for name, array in [
        ("TRAIN X", train_X),
        ("VAL X", val_X),
        ("TEST X", test_X),
    ]:

        if not np.isfinite(array).all():
            raise ValueError(
                f"{name} contains NaN or infinite values"
            )

    print(
        "[PASS] No NaN or infinite values in windows"
    )

    # ========================================================
    # METADATA
    # ========================================================

    metadata_df = pd.DataFrame(
        all_metadata
    )

    expected_total_windows = (
        len(train_y)
        + len(val_y)
        + len(test_y)
    )

    if len(metadata_df) != expected_total_windows:
        raise ValueError(
            "Metadata/window count mismatch"
        )

    # --------------------------------------------------------
    # Validate every window length
    # --------------------------------------------------------

    window_lengths = (
        metadata_df["end_frame"]
        - metadata_df["start_frame"]
        + 1
    )

    if not (window_lengths == WINDOW_SIZE).all():
        raise ValueError(
            "One or more windows do not contain exactly "
            f"{WINDOW_SIZE} frames"
        )

    print(
        f"[PASS] Every window contains exactly "
        f"{WINDOW_SIZE} frames"
    )

    # --------------------------------------------------------
    # Validate sequence/split consistency
    # --------------------------------------------------------

    expected_splits = {
        "TRAIN": {1, 3, 4, 5, 6, 8},
        "VAL": {2, 7},
        "TEST": {9, 10, 11},
    }

    for split_name, expected_sequences in expected_splits.items():

        actual_sequences = set(
            metadata_df.loc[
                metadata_df["split"] == split_name,
                "sequence_id"
            ]
        )

        if actual_sequences != expected_sequences:
            raise ValueError(
                f"{split_name} metadata sequence mismatch. "
                f"Expected {sorted(expected_sequences)}, "
                f"found {sorted(actual_sequences)}"
            )

    print(
        "[PASS] Window split assignments correct"
    )

    # --------------------------------------------------------
    # Validate no window crosses a sequence
    # --------------------------------------------------------

    # Each metadata row has one sequence_id, and windows
    # were created independently per sequence.
    # Therefore a window cannot cross sequences.

    print(
        "[PASS] No window crosses a sequence boundary"
    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    np.save(
        TRAIN_X_PATH,
        train_X
    )

    np.save(
        TRAIN_Y_PATH,
        train_y
    )

    np.save(
        VAL_X_PATH,
        val_X
    )

    np.save(
        VAL_Y_PATH,
        val_y
    )

    np.save(
        TEST_X_PATH,
        test_X
    )

    np.save(
        TEST_Y_PATH,
        test_y
    )

    metadata_df.to_csv(
        METADATA_PATH,
        index=False
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    print("\n" + "=" * 70)
    print("OUTPUT")
    print("=" * 70)

    print(f"\nTRAIN X: {TRAIN_X_PATH}")
    print(f"TRAIN y: {TRAIN_Y_PATH}")

    print(f"\nVAL X:   {VAL_X_PATH}")
    print(f"VAL y:   {VAL_Y_PATH}")

    print(f"\nTEST X:  {TEST_X_PATH}")
    print(f"TEST y:  {TEST_Y_PATH}")

    print(f"\nMetadata: {METADATA_PATH}")

    print("\n" + "=" * 70)
    print("TEMPORAL WINDOW CREATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()