import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from skimage.metrics import structural_similarity as ssim


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FRAMES_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "UMN"
    / "frames"
)

LABELS_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "umn_risk"
    / "labels"
    / "umn_frame_labels.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "umn_risk"
    / "optical_flow"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "umn_optical_flow_features.csv"
)

SUMMARY_CSV = (
    OUTPUT_DIR
    / "umn_optical_flow_summary.csv"
)


# ============================================================
# FARNEBACK PARAMETERS
# ============================================================

PYRAMID_SCALE = 0.5
LEVELS = 3
WINDOW_SIZE = 15
ITERATIONS = 3
POLY_N = 5
POLY_SIGMA = 1.2
FLAGS = 0


# ============================================================
# MOTION PARAMETERS
# ============================================================

MOTION_THRESHOLD = 1.0
ENTROPY_BINS = 32


# ============================================================
# LOAD UMN LABELS
# ============================================================
def load_labels():

    if not LABELS_CSV.exists():
        raise FileNotFoundError(
            f"\nUMN label file not found:\n{LABELS_CSV}"
        )

    df = pd.read_csv(LABELS_CSV)

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = [
        "sequence_id",
        "scene",
        "frame_id",
        "label"
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns in labels CSV: {missing}"
        )

    # --------------------------------------------------------
    # Frame filename
    #
    # Some versions of the UMN label CSV do not contain
    # the actual filename. Generate it from frame_id.
    #
    # Example:
    # frame_id = 0   -> frame_00000.jpg
    # frame_id = 1   -> frame_00001.jpg
    # frame_id = 484 -> frame_00484.jpg
    # --------------------------------------------------------

    if "frame" not in df.columns:

        df["frame"] = df["frame_id"].apply(
            lambda x: f"frame_{int(x):05d}.jpg"
        )

        print(
            "\n'frame' column not found."
        )

        print(
            "Generated frame filenames "
            "from frame_id."
        )

    # --------------------------------------------------------
    # Sort properly
    # --------------------------------------------------------

    df = df.sort_values(
        by=[
            "sequence_id",
            "frame_id"
        ]
    ).reset_index(drop=True)

    return df

# ============================================================
# CALCULATE FARNEBACK FLOW
# ============================================================

def calculate_farneback_flow(previous_gray, current_gray):

    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        PYRAMID_SCALE,
        LEVELS,
        WINDOW_SIZE,
        ITERATIONS,
        POLY_N,
        POLY_SIGMA,
        FLAGS
    )

    return flow


# ============================================================
# FLOW MAGNITUDE / DIRECTION
# ============================================================

def calculate_motion_statistics(flow):

    fx = flow[..., 0]
    fy = flow[..., 1]

    magnitude, angle = cv2.cartToPolar(
        fx,
        fy,
        angleInDegrees=False
    )

    mean_magnitude = float(
        np.mean(magnitude)
    )

    std_magnitude = float(
        np.std(magnitude)
    )

    max_magnitude = float(
        np.max(magnitude)
    )

    mean_angle = float(
        np.mean(angle)
    )

    mean_dx = float(
        np.mean(fx)
    )

    mean_dy = float(
        np.mean(fy)
    )

    motion_ratio = float(
        np.mean(magnitude > MOTION_THRESHOLD)
    )

    return {
        "mean_magnitude": mean_magnitude,
        "std_magnitude": std_magnitude,
        "max_magnitude": max_magnitude,
        "mean_angle": mean_angle,
        "mean_dx": mean_dx,
        "mean_dy": mean_dy,
        "motion_ratio": motion_ratio
    }


# ============================================================
# FLOW ACCELERATION
# ============================================================

def calculate_acceleration(previous_flow, current_flow):

    if previous_flow is None:
        return 0.0

    flow_difference = (
        current_flow - previous_flow
    )

    acceleration_magnitude = np.sqrt(
        flow_difference[..., 0] ** 2
        +
        flow_difference[..., 1] ** 2
    )

    return float(
        np.mean(acceleration_magnitude)
    )


# ============================================================
# FLOW DIVERGENCE
# ============================================================

def calculate_divergence(flow):

    u = flow[..., 0]
    v = flow[..., 1]

    du_dx = cv2.Sobel(
        u,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    dv_dy = cv2.Sobel(
        v,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    divergence_map = (
        du_dx + dv_dy
    )

    # Mean absolute divergence gives the
    # magnitude of local expansion/contraction
    # without positive/negative cancellation.

    mean_divergence = float(
        np.mean(
            np.abs(divergence_map)
        )
    )

    return mean_divergence


# ============================================================
# SCENE CHANGE — SSIM
# ============================================================

def calculate_scene_change(
    previous_gray,
    current_gray
):

    score = ssim(
        previous_gray,
        current_gray,
        data_range=255
    )

    scene_change = 1.0 - score

    return float(scene_change)


# ============================================================
# MOTION ENTROPY
# ============================================================

def calculate_motion_entropy(flow):

    magnitude, _ = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1]
    )

    magnitude = magnitude.flatten()

    magnitude = magnitude[
        np.isfinite(magnitude)
    ]

    if magnitude.size == 0:
        return 0.0

    max_magnitude = float(
        np.max(magnitude)
    )

    if max_magnitude <= 0:
        return 0.0

    histogram, _ = np.histogram(
        magnitude,
        bins=ENTROPY_BINS,
        range=(0, max_magnitude)
    )

    total = np.sum(histogram)

    if total == 0:
        return 0.0

    probability = (
        histogram.astype(np.float64)
        /
        total
    )

    probability = probability[
        probability > 0
    ]

    entropy = -np.sum(
        probability
        *
        np.log2(probability)
    )

    return float(entropy)


# ============================================================
# PROCESS ONE FRAME
# ============================================================

def process_frame_pair(
    previous_gray,
    current_gray,
    previous_flow
):

    current_flow = calculate_farneback_flow(
        previous_gray,
        current_gray
    )

    # Basic motion statistics
    motion_stats = calculate_motion_statistics(
        current_flow
    )

    # Acceleration
    acceleration = calculate_acceleration(
        previous_flow,
        current_flow
    )

    # Divergence
    divergence = calculate_divergence(
        current_flow
    )

    # Scene change
    scene_change = calculate_scene_change(
        previous_gray,
        current_gray
    )

    # Motion entropy
    entropy = calculate_motion_entropy(
        current_flow
    )

    return (
        current_flow,
        motion_stats,
        acceleration,
        divergence,
        scene_change,
        entropy
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("UMN OPTICAL FLOW FEATURE EXTRACTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Check input directories/files
    # --------------------------------------------------------

    if not FRAMES_DIR.exists():

        raise FileNotFoundError(
            f"\nUMN frames directory not found:\n"
            f"{FRAMES_DIR}"
        )

    if not LABELS_CSV.exists():

        raise FileNotFoundError(
            f"\nUMN labels CSV not found:\n"
            f"{LABELS_CSV}"
        )

    # --------------------------------------------------------
    # Load labels
    # --------------------------------------------------------

    labels_df = load_labels()

    print(
        f"\nLabelled frames : {len(labels_df)}"
    )

    print(
        f"Sequences       : "
        f"{labels_df['sequence_id'].nunique()}"
    )

    print(
        "\nLabel distribution:"
    )

    print(
        labels_df["label"].value_counts()
    )

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    rows = []

    previous_gray = None
    previous_flow = None
    previous_sequence = None

    total_frames = len(labels_df)

    # ========================================================
    # PROCESS FRAMES
    # ========================================================

    for index, row in labels_df.iterrows():

        sequence_id = int(
            row["sequence_id"]
        )

        scene = row["scene"]

        frame_id = int(
            row["frame_id"]
        )

        frame_name = str(
            row["frame"]
        )

        label = row["label"]

        frame_path = (
            FRAMES_DIR
            / frame_name
        )

        # ----------------------------------------------------
        # Read frame
        # ----------------------------------------------------

        frame = cv2.imread(
            str(frame_path)
        )

        if frame is None:

            raise RuntimeError(
                f"\nCould not read frame:\n"
                f"{frame_path}"
            )

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # ====================================================
        # SEQUENCE BOUNDARY
        # ====================================================

        is_new_sequence = (
            previous_sequence != sequence_id
        )

        if is_new_sequence:

            previous_gray = None
            previous_flow = None

        # ====================================================
        # FIRST FRAME OF SEQUENCE
        # ====================================================

        if previous_gray is None:

            rows.append({

                "sequence_id": sequence_id,
                "scene": scene,
                "frame_id": frame_id,
                "frame": frame_name,

                "mean_magnitude": 0.0,
                "std_magnitude": 0.0,
                "max_magnitude": 0.0,

                "mean_angle": 0.0,

                "mean_dx": 0.0,
                "mean_dy": 0.0,

                "motion_ratio": 0.0,

                "mean_acceleration": 0.0,

                "mean_divergence": 0.0,

                "scene_change": 0.0,

                "motion_entropy": 0.0,

                "label": label
            })

            previous_gray = gray
            previous_flow = None
            previous_sequence = sequence_id

            continue

        # ====================================================
        # CALCULATE OPTICAL FLOW
        # ====================================================

        (
            current_flow,
            motion_stats,
            acceleration,
            divergence,
            scene_change,
            entropy
        ) = process_frame_pair(
            previous_gray,
            gray,
            previous_flow
        )

        # ====================================================
        # STORE FEATURES
        # ====================================================

        rows.append({

            "sequence_id": sequence_id,
            "scene": scene,
            "frame_id": frame_id,
            "frame": frame_name,

            # Basic optical flow
            "mean_magnitude":
                motion_stats["mean_magnitude"],

            "std_magnitude":
                motion_stats["std_magnitude"],

            "max_magnitude":
                motion_stats["max_magnitude"],

            "mean_angle":
                motion_stats["mean_angle"],

            "mean_dx":
                motion_stats["mean_dx"],

            "mean_dy":
                motion_stats["mean_dy"],

            "motion_ratio":
                motion_stats["motion_ratio"],

            # Higher-level motion features
            "mean_acceleration":
                acceleration,

            "mean_divergence":
                divergence,

            "scene_change":
                scene_change,

            "motion_entropy":
                entropy,

            # Ground-truth label
            "label": label
        })

        # ----------------------------------------------------
        # Update previous frame/flow
        # ----------------------------------------------------

        previous_gray = gray
        previous_flow = current_flow
        previous_sequence = sequence_id

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            (index + 1) % 100 == 0
            or
            (index + 1) == total_frames
        ):

            print(
                f"Processed "
                f"{index + 1:4d}/"
                f"{total_frames} frames"
            )

    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    features_df = pd.DataFrame(rows)

    # ========================================================
    # VALIDATION
    # ========================================================

    print()
    print("=" * 70)
    print("VALIDATION")
    print("=" * 70)

    print(
        f"Input frames     : "
        f"{len(labels_df)}"
    )

    print(
        f"Output rows      : "
        f"{len(features_df)}"
    )

    print(
        f"Sequences        : "
        f"{features_df['sequence_id'].nunique()}"
    )

    if len(features_df) != len(labels_df):

        raise RuntimeError(
            "\nERROR: Input/output frame counts "
            "do not match."
        )

    # Check duplicate sequence/frame combinations

    duplicates = features_df.duplicated(
        subset=[
            "sequence_id",
            "frame_id"
        ]
    ).sum()

    print(
        f"Duplicate frames : "
        f"{duplicates}"
    )

    if duplicates > 0:

        raise RuntimeError(
            "Duplicate sequence/frame combinations found."
        )

    # Check labels

    print(
        "\nOutput labels:"
    )

    print(
        features_df["label"].value_counts()
    )

    # ========================================================
    # SAVE FEATURE CSV
    # ========================================================

    features_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ========================================================
    # CREATE SUMMARY
    # ========================================================

    feature_columns = [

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
        "motion_entropy"
    ]

    summary = features_df[
        feature_columns
    ].describe().T

    summary.to_csv(
        SUMMARY_CSV
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print("=" * 70)
    print("OPTICAL FLOW EXTRACTION COMPLETE")
    print("=" * 70)

    print(
        f"\nFeature CSV:"
    )

    print(
        OUTPUT_CSV
    )

    print(
        f"\nSummary CSV:"
    )

    print(
        SUMMARY_CSV
    )

    print(
        "\nFeature columns:"
    )

    for column in feature_columns:
        print(
            f"  - {column}"
        )

    print()
    print(
        "First 5 rows:"
    )

    print(
        features_df.head().to_string(
            index=False
        )
    )

    print()
    print(
        "Per-sequence frame counts:"
    )

    print(
        features_df
        .groupby("sequence_id")
        .size()
        .to_string()
    )

    print()
    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()