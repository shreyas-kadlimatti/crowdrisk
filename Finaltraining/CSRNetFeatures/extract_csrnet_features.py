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

# File location:
# final-project/Finaltraining/CSRNetFeatures/extract_csrnet_features.py
#
# parents[0] = CSRNetFeatures
# parents[1] = Finaltraining
# parents[2] = final-project

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Part A model location:
# Finaltraining/CSRNet/PartA/
PARTA_DIR = (
    PROJECT_ROOT
    / "Finaltraining"
    / "CSRNet"
    / "PartA"
)

sys.path.insert(0, str(PARTA_DIR))


# ============================================================
# MODEL
# ============================================================

# partAcsrnet.py defines the class as CSRNetB.
from partAcsrnet import CSRNetB


# ============================================================
# PATHS
# ============================================================

IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "mall"
    / "frames"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "partA"
    / "best_csrnet_A_mae.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "csrnet_features"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "csrnet_features.csv"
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
# LOAD CSRNET
# ============================================================

def load_model(checkpoint_path, device):

    print("\nLoading CSRNet model...")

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
    # Remove DataParallel prefix if present
    # --------------------------------------------------------

    cleaned_state = {}

    for key, value in state.items():

        if key.startswith("module."):

            key = key[7:]

        cleaned_state[key] = value

    # --------------------------------------------------------
    # Load weights
    # --------------------------------------------------------

    model.load_state_dict(cleaned_state)

    model = model.to(device)

    model.eval()

    print("CSRNet loaded successfully.")

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("CSRNet FEATURE EXTRACTION")
    print("=" * 60)

    # --------------------------------------------------------
    # Validate paths
    # --------------------------------------------------------

    if not IMAGE_DIR.is_dir():

        raise FileNotFoundError(
            f"Image directory not found:\n{IMAGE_DIR}"
        )

    if not CHECKPOINT.is_file():

        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT}"
        )

    # --------------------------------------------------------
    # Find frames
    # --------------------------------------------------------

    images = sorted(
        p
        for p in IMAGE_DIR.iterdir()
        if p.suffix.lower()
        in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
        }
    )

    if not images:

        raise RuntimeError(
            f"No images found in:\n{IMAGE_DIR}"
        )

    print("Project root:", PROJECT_ROOT)
    print("Image directory:", IMAGE_DIR)
    print("Checkpoint:", CHECKPOINT)
    print("Total frames:", len(images))

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print("Device:", device)

    if device.type == "mps":

        print("Using Apple Silicon GPU (MPS).")

    else:

        print("Using CPU.")

    # --------------------------------------------------------
    # Load model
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

    print("\nStarting frame-by-frame CSRNet inference...\n")

    for index, image_path in enumerate(
        images,
        start=1
    ):

        try:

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

            # Some models may return tuple/list.
            if isinstance(
                output,
                (tuple, list)
            ):

                output = output[0]

            # ------------------------------------------------
            # Crowd count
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
            #
            # Current count - previous count
            # ------------------------------------------------

            if previous_count is None:

                delta_count = 0.0

            else:

                delta_count = (
                    count - previous_count
                )

            # ------------------------------------------------
            # Save row
            # ------------------------------------------------

            rows.append({

                "frame":
                    image_path.name,

                "count":
                    count,

                "delta_count":
                    delta_count,
            })

            previous_count = count

            print(
                f"[{index:04d}/{len(images):04d}] "
                f"{image_path.name} | "
                f"Count={count:.2f} | "
                f"Delta={delta_count:.2f}"
            )

        except Exception as exc:

            print(
                f"ERROR processing "
                f"{image_path.name}: {exc}"
            )

    # --------------------------------------------------------
    # Validate results
    # --------------------------------------------------------

    if not rows:

        raise RuntimeError(
            "No frames were processed successfully."
        )

    # --------------------------------------------------------
    # Create DataFrame
    # --------------------------------------------------------

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "count",
            "delta_count",
        ]
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CSRNet FEATURE EXTRACTION COMPLETE")
    print("=" * 60)

    print("Frames processed:", len(df))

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

    print(
        "\nCSV saved to:"
    )

    print(OUTPUT_CSV)

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()