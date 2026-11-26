import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.metrics import structural_similarity as ssim
import shutil


# ============================================================
# PROJECT PATHS
# ============================================================

# final-project/
# └── Finaltraining/
#     └── OpticalFlow/
#         └── optical_flow.py

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "mall"
    / "frames"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "optical_flow"
)

VISUALIZATION_DIR = (
    OUTPUT_DIR
    / "flow_visualizations"
)

GRAPH_DIR = (
    OUTPUT_DIR
    / "graphs"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "motion_features.csv"
)

SUMMARY_CSV = (
    OUTPUT_DIR
    / "motion_summary.csv"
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
# MOTION ENTROPY
# ============================================================

ENTROPY_BINS = 32


# ============================================================
# REPRESENTATIVE VISUALIZATIONS
# ============================================================

# Save one visualization set every 50 frame pairs.
#
# For example:
# Pair 1
# Pair 50
# Pair 100
# Pair 150
# ...
# Pair 1950
# Final pair
#
# Approximately 41 frame-pair sets.
#
# Each set contains:
# R + G + B + Average
#
# Total ≈ 164 images.

VISUALIZATION_INTERVAL = 50


# ============================================================
# GET MALL FRAMES
# ============================================================

def get_frames():

    if not IMAGE_DIR.exists():

        raise FileNotFoundError(
            f"\nMall frame directory not found:\n"
            f"{IMAGE_DIR}"
        )

    frames = sorted(
        [
            p
            for p in IMAGE_DIR.iterdir()
            if p.suffix.lower()
            in [".jpg", ".jpeg", ".png", ".bmp"]
        ]
    )

    if len(frames) < 2:

        raise RuntimeError(
            "At least two frames are required."
        )

    return frames


# ============================================================
# FARNEBACK OPTICAL FLOW
# ============================================================

def calculate_farneback_flow(
    previous_channel,
    current_channel
):

    flow = cv2.calcOpticalFlowFarneback(
        previous_channel,
        current_channel,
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
# RGB MULTI-CHANNEL FARNEBACK
# ============================================================

def calculate_rgb_average_flow(
    previous_frame,
    current_frame
):

    # OpenCV loads images as BGR.
    # Convert them to RGB.

    previous_rgb = cv2.cvtColor(
        previous_frame,
        cv2.COLOR_BGR2RGB
    )

    current_rgb = cv2.cvtColor(
        current_frame,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Separate RGB channels
    # --------------------------------------------------------

    previous_r = previous_rgb[:, :, 0]
    previous_g = previous_rgb[:, :, 1]
    previous_b = previous_rgb[:, :, 2]

    current_r = current_rgb[:, :, 0]
    current_g = current_rgb[:, :, 1]
    current_b = current_rgb[:, :, 2]

    # --------------------------------------------------------
    # Farneback for each channel
    # --------------------------------------------------------

    flow_r = calculate_farneback_flow(
        previous_r,
        current_r
    )

    flow_g = calculate_farneback_flow(
        previous_g,
        current_g
    )

    flow_b = calculate_farneback_flow(
        previous_b,
        current_b
    )

    # --------------------------------------------------------
    # Average R, G and B flow fields
    # --------------------------------------------------------

    average_flow = (
        flow_r
        + flow_g
        + flow_b
    ) / 3.0

    return (
        flow_r,
        flow_g,
        flow_b,
        average_flow
    )


# ============================================================
# FLOW ACCELERATION
# ============================================================

def calculate_acceleration(
    previous_flow,
    current_flow
):

    # No previous flow exists for the first pair.

    if previous_flow is None:

        return 0.0

    flow_difference = (
        current_flow
        - previous_flow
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

    # u = horizontal flow component
    # v = vertical flow component

    u = flow[..., 0]
    v = flow[..., 1]

    # 3x3 Sobel operators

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

    divergence = (
        du_dx
        + dv_dy
    )

    return float(
        np.mean(divergence)
    )


# ============================================================
# SCENE CHANGE — SSIM
# ============================================================

def calculate_scene_change(
    previous_frame,
    current_frame
):

    # Convert consecutive frames to grayscale.

    previous_gray = cv2.cvtColor(
        previous_frame,
        cv2.COLOR_BGR2GRAY
    )

    current_gray = cv2.cvtColor(
        current_frame,
        cv2.COLOR_BGR2GRAY
    )

    # Structural Similarity

    score = ssim(
        previous_gray,
        current_gray,
        data_range=255
    )

    # Scene change = 1 - SSIM

    scene_change = (
        1.0 - score
    )

    return float(
        scene_change
    )


# ============================================================
# MOTION ENTROPY
# ============================================================

def calculate_motion_entropy(flow):

    # Convert horizontal and vertical flow
    # into magnitude and direction.

    magnitude, _ = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1]
    )

    magnitude = magnitude.flatten()

    # Remove invalid values.

    magnitude = magnitude[
        np.isfinite(magnitude)
    ]

    if magnitude.size == 0:

        return 0.0

    max_magnitude = np.max(
        magnitude
    )

    if max_magnitude <= 0:

        return 0.0

    # 32-bin histogram

    histogram, _ = np.histogram(
        magnitude,
        bins=ENTROPY_BINS,
        range=(
            0,
            max_magnitude
        )
    )

    total = np.sum(histogram)

    if total == 0:

        return 0.0

    # Convert histogram to probability

    probability = (
        histogram.astype(np.float64)
        /
        total
    )

    # Ignore zero probabilities

    probability = probability[
        probability > 0
    ]

    # Shannon entropy

    entropy = -np.sum(
        probability
        *
        np.log2(probability)
    )

    return float(entropy)


# ============================================================
# FLOW VISUALIZATION
# ============================================================

def create_flow_visualization(
    frame,
    flow
):

    magnitude, angle = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1]
    )

    # Create HSV visualization

    hsv = np.zeros_like(frame)

    # Direction → Hue

    hsv[..., 0] = (
        angle
        * 180
        / np.pi
        / 2
    ).astype(np.uint8)

    # Maximum saturation

    hsv[..., 1] = 255

    # Motion magnitude → brightness

    hsv[..., 2] = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Convert HSV to BGR for saving

    visualization = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )

    return visualization


# ============================================================
# SAVE RGB + AVERAGE VISUALIZATIONS
# ============================================================

def save_channel_visualizations(
    previous_path,
    current_path,
    current_frame,
    flow_r,
    flow_g,
    flow_b,
    average_flow
):

    # Create four visualizations.

    r_visualization = (
        create_flow_visualization(
            current_frame,
            flow_r
        )
    )

    g_visualization = (
        create_flow_visualization(
            current_frame,
            flow_g
        )
    )

    b_visualization = (
        create_flow_visualization(
            current_frame,
            flow_b
        )
    )

    average_visualization = (
        create_flow_visualization(
            current_frame,
            average_flow
        )
    )

    # Base filename

    base_name = (
        f"{previous_path.stem}_"
        f"{current_path.stem}"
    )

    # --------------------------------------------------------
    # R
    # --------------------------------------------------------

    cv2.imwrite(
        str(
            VISUALIZATION_DIR
            / "R_channel"
            / f"{base_name}_R_flow.jpg"
        ),
        r_visualization
    )

    # --------------------------------------------------------
    # G
    # --------------------------------------------------------

    cv2.imwrite(
        str(
            VISUALIZATION_DIR
            / "G_channel"
            / f"{base_name}_G_flow.jpg"
        ),
        g_visualization
    )

    # --------------------------------------------------------
    # B
    # --------------------------------------------------------

    cv2.imwrite(
        str(
            VISUALIZATION_DIR
            / "B_channel"
            / f"{base_name}_B_flow.jpg"
        ),
        b_visualization
    )

    # --------------------------------------------------------
    # Average
    # --------------------------------------------------------

    cv2.imwrite(
        str(
            VISUALIZATION_DIR
            / "Average_flow"
            / f"{base_name}_average_flow.jpg"
        ),
        average_visualization
    )


# ============================================================
# CREATE GRAPHS
# ============================================================

def create_graphs(df):

    print(
        "\nCreating graphs..."
    )

    # ========================================================
    # 1. ACCELERATION OVER TIME
    # ========================================================

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        df.index,
        df["mean_acceleration"]
    )

    plt.xlabel(
        "Frame Pair Index"
    )

    plt.ylabel(
        "Mean Acceleration"
    )

    plt.title(
        "Flow Acceleration Across Mall Frames"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "acceleration_over_time.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 2. DIVERGENCE OVER TIME
    # ========================================================

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        df.index,
        df["mean_divergence"]
    )

    plt.xlabel(
        "Frame Pair Index"
    )

    plt.ylabel(
        "Mean Divergence"
    )

    plt.title(
        "Flow Divergence Across Mall Frames"
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "divergence_over_time.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 3. SCENE CHANGE OVER TIME
    # ========================================================

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        df.index,
        df["scene_change"]
    )

    plt.xlabel(
        "Frame Pair Index"
    )

    plt.ylabel(
        "Scene Change (1 - SSIM)"
    )

    plt.title(
        "Scene Change Across Mall Frames"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "scene_change_over_time.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 4. MOTION ENTROPY OVER TIME
    # ========================================================

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        df.index,
        df["motion_entropy"]
    )

    plt.xlabel(
        "Frame Pair Index"
    )

    plt.ylabel(
        "Motion Entropy"
    )

    plt.title(
        "Motion Entropy Across Mall Frames"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "motion_entropy_over_time.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 5. ACCELERATION DISTRIBUTION
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        df["mean_acceleration"],
        bins=40
    )

    plt.xlabel(
        "Mean Acceleration"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "Distribution of Flow Acceleration"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "acceleration_distribution.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 6. DIVERGENCE DISTRIBUTION
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        df["mean_divergence"],
        bins=40
    )

    plt.xlabel(
        "Mean Divergence"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "Distribution of Flow Divergence"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "divergence_distribution.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 7. SCENE CHANGE DISTRIBUTION
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        df["scene_change"],
        bins=40
    )

    plt.xlabel(
        "Scene Change (1 - SSIM)"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "Distribution of Scene Change"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "scene_change_distribution.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # 8. MOTION ENTROPY DISTRIBUTION
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        df["motion_entropy"],
        bins=40
    )

    plt.xlabel(
        "Motion Entropy"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "Distribution of Motion Entropy"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR
        / "motion_entropy_distribution.png",
        dpi=200
    )

    plt.close()

    print(
        "Graphs saved to:"
    )

    print(
        GRAPH_DIR
    )


# ============================================================
# CREATE SUMMARY
# ============================================================

def create_summary(df):

    summary = pd.DataFrame({

        "feature": [
            "mean_acceleration",
            "mean_divergence",
            "scene_change",
            "motion_entropy"
        ],

        "mean": [
            df["mean_acceleration"].mean(),
            df["mean_divergence"].mean(),
            df["scene_change"].mean(),
            df["motion_entropy"].mean()
        ],

        "std": [
            df["mean_acceleration"].std(),
            df["mean_divergence"].std(),
            df["scene_change"].std(),
            df["motion_entropy"].std()
        ],

        "minimum": [
            df["mean_acceleration"].min(),
            df["mean_divergence"].min(),
            df["scene_change"].min(),
            df["motion_entropy"].min()
        ],

        "maximum": [
            df["mean_acceleration"].max(),
            df["mean_divergence"].max(),
            df["scene_change"].max(),
            df["motion_entropy"].max()
        ]
    })

    summary.to_csv(
        SUMMARY_CSV,
        index=False
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n"
        + "=" * 70
    )

    print(
        "RGB FARNEBACK OPTICAL FLOW "
        "+ MOTION FEATURE EXTRACTION"
    )

    print(
        "=" * 70
    )

    # ========================================================
    # PREPARE OUTPUT DIRECTORIES
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Remove old visualization folder
    # --------------------------------------------------------

    if VISUALIZATION_DIR.exists():

        print(
            "\nRemoving old flow visualizations..."
        )

        shutil.rmtree(
            VISUALIZATION_DIR
        )

    # --------------------------------------------------------
    # Create fresh visualization folders
    # --------------------------------------------------------

    (
        VISUALIZATION_DIR
        / "R_channel"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        VISUALIZATION_DIR
        / "G_channel"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        VISUALIZATION_DIR
        / "B_channel"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        VISUALIZATION_DIR
        / "Average_flow"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # LOAD FRAMES
    # ========================================================

    frames = get_frames()

    total_frames = len(
        frames
    )

    total_pairs = (
        total_frames - 1
    )

    print(
        f"\nFrames found       : "
        f"{total_frames}"
    )

    print(
        f"Frame pairs        : "
        f"{total_pairs}"
    )

    print(
        f"Input directory    : "
        f"{IMAGE_DIR}"
    )

    # ========================================================
    # CONFIGURATION
    # ========================================================

    print(
        "\nOptical Flow configuration:"
    )

    print(
        "Resolution         : "
        "Original Mall resolution"
    )

    print(
        "Channels           : "
        "R + G + B"
    )

    print(
        "Farneback          : "
        "3 independent channels"
    )

    print(
        "Final flow         : "
        "Average(R, G, B)"
    )

    print(
        "Entropy bins       : "
        f"{ENTROPY_BINS}"
    )

    print(
        "Scene change       : "
        "1 - SSIM"
    )

    print(
        "Visualizations     : "
        "Every 50 frame pairs"
    )

    # ========================================================
    # CHECK IMAGE RESOLUTION
    # ========================================================

    first_frame = cv2.imread(
        str(frames[0])
    )

    if first_frame is None:

        raise RuntimeError(
            f"Could not read:\n"
            f"{frames[0]}"
        )

    height, width = (
        first_frame.shape[:2]
    )

    print(
        f"\nDetected resolution: "
        f"{width} x {height}"
    )

    # ========================================================
    # PROCESS ALL FRAME PAIRS
    # ========================================================

    rows = []

    previous_flow = None

    for index in range(
        total_pairs
    ):

        previous_path = (
            frames[index]
        )

        current_path = (
            frames[index + 1]
        )

        # ----------------------------------------------------
        # Read frames
        # ----------------------------------------------------

        previous_frame = cv2.imread(
            str(previous_path)
        )

        current_frame = cv2.imread(
            str(current_path)
        )

        if (
            previous_frame is None
            or current_frame is None
        ):

            print(
                f"WARNING: Could not read pair "
                f"{previous_path.name} -> "
                f"{current_path.name}"
            )

            continue

        # ----------------------------------------------------
        # Verify frame dimensions
        # ----------------------------------------------------

        if (
            previous_frame.shape
            != current_frame.shape
        ):

            raise RuntimeError(
                "\nFrame resolution mismatch:\n"
                f"{previous_path.name}: "
                f"{previous_frame.shape}\n"
                f"{current_path.name}: "
                f"{current_frame.shape}"
            )

        # ====================================================
        # RGB FARNEBACK
        # ====================================================

        (
            flow_r,
            flow_g,
            flow_b,
            current_flow
        ) = calculate_rgb_average_flow(
            previous_frame,
            current_frame
        )

        # ====================================================
        # FOUR MOTION FEATURES
        # ====================================================

        acceleration = (
            calculate_acceleration(
                previous_flow,
                current_flow
            )
        )

        divergence = (
            calculate_divergence(
                current_flow
            )
        )

        scene_change = (
            calculate_scene_change(
                previous_frame,
                current_frame
            )
        )

        entropy = (
            calculate_motion_entropy(
                current_flow
            )
        )

        # ====================================================
        # FRAME PAIR NAME
        # ====================================================

        frame_pair = (
            f"{previous_path.name}"
            f"-"
            f"{current_path.name}"
        )

        # ====================================================
        # STORE FEATURES
        # ====================================================

        rows.append({

            "frame_pair":
                frame_pair,

            "mean_acceleration":
                acceleration,

            "mean_divergence":
                divergence,

            "scene_change":
                scene_change,

            "motion_entropy":
                entropy
        })

        # ====================================================
        # SAVE REPRESENTATIVE VISUALIZATIONS
        # ====================================================

        # Save:
        # Pair 1
        # Pair 50
        # Pair 100
        # ...
        # Final pair

        should_save_visualization = (
            index == 0
            or (index + 1)
            % VISUALIZATION_INTERVAL == 0
            or index == total_pairs - 1
        )

        if should_save_visualization:

            save_channel_visualizations(
                previous_path,
                current_path,
                current_frame,
                flow_r,
                flow_g,
                flow_b,
                current_flow
            )

        # ====================================================
        # UPDATE PREVIOUS FLOW
        # ====================================================

        previous_flow = (
            current_flow
        )

        # ====================================================
        # PROGRESS
        # ====================================================

        print(
            f"[{index + 1:04d}/"
            f"{total_pairs:04d}] "
            f"{previous_path.name} -> "
            f"{current_path.name} | "
            f"Acc={acceleration:.4f} | "
            f"Div={divergence:.4f} | "
            f"SSIM-Change="
            f"{scene_change:.4f} | "
            f"Entropy={entropy:.4f}"
        )

    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    if not rows:

        raise RuntimeError(
            "No motion features were generated."
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "frame_pair",
            "mean_acceleration",
            "mean_divergence",
            "scene_change",
            "motion_entropy"
        ]
    )

    # ========================================================
    # SAVE FEATURE CSV
    # ========================================================

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ========================================================
    # CREATE SUMMARY
    # ========================================================

    summary = create_summary(
        df
    )

    # ========================================================
    # CREATE GRAPHS
    # ========================================================

    create_graphs(
        df
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "OPTICAL FLOW FEATURE EXTRACTION COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"\nFrame pairs processed : "
        f"{len(df)}"
    )

    print(
        f"Resolution            : "
        f"{width} x {height}"
    )

    print(
        "\nAverage Features:"
    )

    print(
        f"Mean acceleration     : "
        f"{df['mean_acceleration'].mean():.4f}"
    )

    print(
        f"Mean divergence       : "
        f"{df['mean_divergence'].mean():.4f}"
    )

    print(
        f"Mean scene change     : "
        f"{df['scene_change'].mean():.4f}"
    )

    print(
        f"Mean motion entropy   : "
        f"{df['motion_entropy'].mean():.4f}"
    )

    print(
        "\n--------------------------------------------------"
    )

    print(
        "\nMotion CSV:"
    )

    print(
        OUTPUT_CSV
    )

    print(
        "\nSummary CSV:"
    )

    print(
        SUMMARY_CSV
    )

    print(
        "\nGraphs:"
    )

    print(
        GRAPH_DIR
    )

    print(
        "\nFlow visualizations:"
    )

    print(
        VISUALIZATION_DIR
    )

    print(
        "\nFirst 5 feature rows:"
    )

    print(
        df.head().to_string(
            index=False
        )
    )

    print(
        "\nFeature summary:"
    )

    print(
        summary.to_string(
            index=False
        )
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()