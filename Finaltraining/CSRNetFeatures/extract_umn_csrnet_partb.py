import os

# Allow PyTorch to fall back to CPU for unsupported MPS operations.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# PART B MODEL
# ============================================================

PARTB_DIR = (
    PROJECT_ROOT
    / "Finaltraining"
    / "CSRNet"
    / "PartB"
)

sys.path.insert(0, str(PARTB_DIR))


# IMPORTANT:
# Part B should contain the CSRNet architecture file.
# If your PartB architecture file has a different name,
# we will correct this after the first run if necessary.

from partBcsrnet import CSRNetB


# ============================================================
# INPUT / OUTPUT PATHS
# ============================================================

IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "UMN"
    / "frames"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "partB"
    / "best_csrnet_b_mae.pth"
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
    / "csrnet"
    / "partB"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "umn_csrnet_features_partB.csv"
)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

preprocess = transforms.Compose([
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(checkpoint_path, device):

    print("\nLoading CSRNet Part B model...")

    model = CSRNetB(pretrained=False)

    try:

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

    except TypeError:

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

    # --------------------------------------------------------
    # Handle checkpoint formats
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "ema_state_dict" in checkpoint:

            print("Using EMA state dictionary.")

            state = checkpoint["ema_state_dict"]

        elif "model_state_dict" in checkpoint:

            print("Using model_state_dict.")

            state = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:

            print("Using state_dict.")

            state = checkpoint["state_dict"]

        elif "model" in checkpoint:

            print("Using model state dictionary.")

            state = checkpoint["model"]

        else:

            print("Using checkpoint dictionary directly.")

            state = checkpoint

    else:

        state = checkpoint

    if not isinstance(state, dict):

        raise ValueError(
            "Checkpoint does not contain a valid state dictionary."
        )

    # --------------------------------------------------------
    # Remove DataParallel prefix
    # --------------------------------------------------------

    cleaned_state = {}

    for key, value in state.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned_state[key] = value

    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    model.load_state_dict(
        cleaned_state,
        strict=True
    )

    model = model.to(device)

    model.eval()

    print("CSRNet Part B loaded successfully.")

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("      UMN CSRNet PART B FEATURE EXTRACTION")
    print("=" * 60)

    # --------------------------------------------------------
    # Validate paths
    # --------------------------------------------------------

    if not IMAGE_DIR.is_dir():

        raise FileNotFoundError(
            f"\nUMN frame directory not found:\n{IMAGE_DIR}"
        )

    if not CHECKPOINT.is_file():

        raise FileNotFoundError(
            f"\nPart B checkpoint not found:\n{CHECKPOINT}"
        )

    if not LABELS_CSV.is_file():

        raise FileNotFoundError(
            f"\nUMN label CSV not found:\n{LABELS_CSV}"
        )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load labels
    # --------------------------------------------------------

    print("\nLoading UMN labels...")

    labels_df = pd.read_csv(
        LABELS_CSV
    )

    required_columns = {
        "sequence_id",
        "scene",
        "frame_id",
        "label"
    }

    missing_columns = (
        required_columns
        - set(labels_df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing columns in label CSV: "
            f"{missing_columns}"
        )

    if len(labels_df) != 7739:

        raise ValueError(
            f"Expected 7739 labels, "
            f"found {len(labels_df)}."
        )

    print("Label rows:", len(labels_df))

    # --------------------------------------------------------
    # Find frames
    # --------------------------------------------------------

    images = sorted(
        IMAGE_DIR.glob("frame_*.jpg")
    )

    if not images:

        raise RuntimeError(
            f"No UMN frames found in:\n{IMAGE_DIR}"
        )

    if len(images) != 7739:

        raise ValueError(
            f"Expected 7739 frames, "
            f"found {len(images)}."
        )

    print("Frame files found:", len(images))

    # --------------------------------------------------------
    # Create label lookup
    # --------------------------------------------------------

    labels_lookup = (
        labels_df
        .set_index("frame_id")
        .to_dict(orient="index")
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print("\nDevice:", device)

    if device.type == "mps":
        print("Using Apple Silicon GPU (MPS).")
    else:
        print("Using CPU.")

    # --------------------------------------------------------
    # Load Part B
    # --------------------------------------------------------

    model = load_model(
        CHECKPOINT,
        device
    )

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    rows = []

    previous_count = None
    previous_sequence_id = None

    print("\nStarting Part B CSRNet inference...\n")

    for index, image_path in enumerate(
        images,
        start=1
    ):

        try:

            # ------------------------------------------------
            # Frame ID
            # ------------------------------------------------

            frame_id = int(
                image_path.stem.split("_")[1]
            )

            if frame_id not in labels_lookup:

                raise ValueError(
                    f"Frame {frame_id} not found "
                    f"in label CSV."
                )

            metadata = labels_lookup[frame_id]

            sequence_id = int(
                metadata["sequence_id"]
            )

            scene = metadata["scene"]

            label = metadata["label"]

            # ------------------------------------------------
            # Reset delta at sequence boundary
            # ------------------------------------------------

            if (
                previous_sequence_id is None
                or sequence_id != previous_sequence_id
            ):

                previous_count = None

            # ------------------------------------------------
            # Load image
            # ------------------------------------------------

            with Image.open(image_path) as im:

                im = im.convert("RGB")

            # ------------------------------------------------
            # Preprocess
            # ------------------------------------------------

            x = (
                preprocess(im)
                .unsqueeze(0)
                .to(device)
            )

            # ------------------------------------------------
            # CSRNet inference
            # ------------------------------------------------

            with torch.inference_mode():

                output = model(x)

            if isinstance(
                output,
                (tuple, list)
            ):

                output = output[0]

            # ------------------------------------------------
            # Predicted crowd count
            # ------------------------------------------------

            count = float(
                output
                .squeeze()
                .detach()
                .cpu()
                .sum()
                .item()
            )

            # ------------------------------------------------
            # Delta count
            # ------------------------------------------------

            if previous_count is None:

                delta_count = 0.0

            else:

                delta_count = (
                    count - previous_count
                )

            # ------------------------------------------------
            # Save result
            # ------------------------------------------------

            rows.append({

                "sequence_id":
                    sequence_id,

                "scene":
                    scene,

                "frame_id":
                    frame_id,

                "frame":
                    image_path.name,

                "count":
                    count,

                "delta_count":
                    delta_count,

                "label":
                    label,
            })

            previous_count = count
            previous_sequence_id = sequence_id

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if (
                index % 100 == 0
                or index == 1
            ):

                print(
                    f"[{index:04d}/{len(images):04d}] "
                    f"{image_path.name} | "
                    f"Sequence={sequence_id} | "
                    f"Count={count:.2f} | "
                    f"Delta={delta_count:.2f} | "
                    f"Label={label}"
                )

        except Exception as exc:

            print(
                f"ERROR processing "
                f"{image_path.name}: {exc}"
            )

            raise

    # ========================================================
    # VALIDATE
    # ========================================================

    if len(rows) != 7739:

        raise RuntimeError(
            f"Expected 7739 processed frames, "
            f"got {len(rows)}."
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "sequence_id",
            "scene",
            "frame_id",
            "frame",
            "count",
            "delta_count",
            "label",
        ]
    )

    # --------------------------------------------------------
    # Verify frame IDs
    # --------------------------------------------------------

    expected_ids = list(
        range(7739)
    )

    if df["frame_id"].tolist() != expected_ids:

        raise RuntimeError(
            "Frame IDs are not exactly "
            "0 through 7738."
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("   UMN CSRNet PART B EXTRACTION COMPLETE")
    print("=" * 60)

    print(
        "Frames processed:",
        len(df)
    )

    print(
        "Average predicted count:",
        f"{df['count'].mean():.4f}"
    )

    print(
        "Minimum predicted count:",
        f"{df['count'].min():.4f}"
    )

    print(
        "Maximum predicted count:",
        f"{df['count'].max():.4f}"
    )

    print("\nLabel distribution:")

    print(
        df["label"].value_counts()
    )

    print("\nSequence distribution:")

    print(
        df["sequence_id"]
        .value_counts()
        .sort_index()
    )

    print("\nCSV saved to:")

    print(OUTPUT_CSV)

    print("\nFirst 5 rows:")

    print(
        df.head().to_string(
            index=False
        )
    )

    print("\nLast 5 rows:")

    print(
        df.tail().to_string(
            index=False
        )
    )

    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()