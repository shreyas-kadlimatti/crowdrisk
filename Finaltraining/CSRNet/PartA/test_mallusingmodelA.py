import os

# Allow PyTorch to fall back to CPU if an operation is not supported on MPS.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ============================================================
# PROJECT PATHS
# ============================================================

# File location:
# final-project/Finaltraining/CSRNet/PartA/test_mallusingmodelA.py
# parents[0] = PartA
# parents[1] = CSRNet
# parents[2] = Finaltraining
# parents[3] = final-project

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# Add the PartA folder so we can import partAcsrnet.py
PARTA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PARTA_DIR))


# ============================================================
# MODEL
# ============================================================

# Your partAcsrnet.py currently defines CSRNetB.
from partAcsrnet import CSRNetB


# ============================================================
# DATASET / CHECKPOINT PATHS
# ============================================================

DEFAULT_IMAGE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "mall"
    / "frames"
)

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "partA"
    / "best_csrnet_A_mae.pth"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "mall_eval_partA"
)


# ============================================================
# GROUND TRUTH FILES
# ============================================================

GT_CANDIDATES = [
    "mall_gt.mat",
    "ground_truth.mat",
    "annotations.csv",
    "ground_truth.csv",
    "gt.csv",
    "annotations.txt",
    "ground_truth.txt",
    "annotations.xlsx",
]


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
    """
    Prefer Apple Silicon MPS on the Mac.
    Fall back to CPU if MPS is unavailable.
    """

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(checkpoint_path, device):

    print("\nLoading CSRNet model...")

    # Your partAcsrnet.py uses the class name CSRNetB.
    model = CSRNetB(pretrained=False)

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

    # --------------------------------------------------------
    # Handle different checkpoint formats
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

    # Remove DataParallel prefix if present.
    cleaned_state = {}

    for key, value in state.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned_state[key] = value

    # Strict loading is intentional.
    # If architecture doesn't match, we want an immediate error.
    model.load_state_dict(cleaned_state)

    model = model.to(device)
    model.eval()

    print("Model loaded successfully.")

    return model


# ============================================================
# FIND GROUND TRUTH FILE
# ============================================================

def find_gt_file(image_dir, explicit_path=None):

    if explicit_path:

        path = Path(explicit_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        if not path.is_file():
            raise FileNotFoundError(
                f"Ground-truth file not found: {path}"
            )

        return path

    # For:
    # datasets/mall/frames
    #
    # parent = datasets/mall
    dataset_dir = image_dir.parent

    for folder in (
        dataset_dir,
        image_dir,
        PROJECT_ROOT / "datasets"
    ):

        if not folder.is_dir():
            continue

        for name in GT_CANDIDATES:

            candidate = folder / name

            if candidate.is_file():
                return candidate

    return None


# ============================================================
# LOAD GROUND TRUTH
# ============================================================

def load_ground_truth(path):

    if path is None:

        print(
            "WARNING: No ground-truth annotation file found."
        )

        return {}, None

    print("Ground-truth file:", path)

    suffix = path.suffix.lower()

    # --------------------------------------------------------
    # MATLAB .MAT
    # --------------------------------------------------------

    if suffix == ".mat":

        from scipy.io import loadmat

        data = loadmat(path)

        keys = [
            key
            for key in data
            if not key.startswith("__")
        ]

        print("MAT variables:", keys)

        selected = None

        # Common possible variable names
        for key in (
            "count",
            "counts",
            "gt_count",
            "ground_truth",
            "groundTruth",
            "mall_gt",
        ):

            if key in data:

                arr = np.asarray(data[key])

                if (
                    arr.size
                    and np.issubdtype(arr.dtype, np.number)
                ):

                    selected = arr

                    print(
                        "Using MAT variable:",
                        key
                    )

                    break

        # If no known variable name is found,
        # look for a numeric vector.
        if selected is None:

            vectors = []

            for key in keys:

                arr = np.asarray(data[key])

                vector_shape = (
                    arr.ndim == 1
                    or (
                        arr.ndim == 2
                        and 1 in arr.shape
                    )
                )

                if (
                    arr.size
                    and np.issubdtype(
                        arr.dtype,
                        np.number
                    )
                    and vector_shape
                ):

                    vectors.append(
                        (key, arr)
                    )

            if len(vectors) == 1:

                print(
                    "Using numeric vector:",
                    vectors[0][0]
                )

                selected = vectors[0][1]

        if selected is None:

            raise ValueError(
                "Could not identify GT count vector. "
                f"MAT variables: {keys}"
            )

        counts = np.asarray(
            selected,
            dtype=np.float64
        ).reshape(-1)

        if not np.all(np.isfinite(counts)):

            raise ValueError(
                "GT values contain NaN/Inf."
            )

        return {}, counts

    # --------------------------------------------------------
    # CSV / EXCEL / TXT
    # --------------------------------------------------------

    if suffix in {".xlsx", ".xls"}:

        df = pd.read_excel(path)

    elif suffix == ".csv":

        df = pd.read_csv(path)

    elif suffix in {".txt", ".tsv"}:

        df = pd.read_csv(
            path,
            sep=None,
            engine="python",
            header=None
        )

    else:

        raise ValueError(
            f"Unsupported GT format: {suffix}"
        )

    print(
        "Annotation columns:",
        list(df.columns)
    )

    norm = {
        str(c)
        .strip()
        .lower()
        .replace(" ", "_"): c
        for c in df.columns
    }

    image_aliases = {
        "image",
        "filename",
        "file_name",
        "frame",
        "frame_name",
        "img",
        "image_name",
        "path",
        "image_path",
    }

    count_aliases = {
        "gt_count",
        "count",
        "counts",
        "ground_truth",
        "groundtruth",
        "people",
        "people_count",
        "num_people",
        "number_of_people",
        "target",
        "label",
    }

    image_col = next(
        (
            norm[k]
            for k in image_aliases
            if k in norm
        ),
        None
    )

    count_col = next(
        (
            norm[k]
            for k in count_aliases
            if k in norm
        ),
        None
    )

    if (
        image_col is None
        or count_col is None
    ):

        if df.shape[1] >= 2:

            first = df.columns[0]
            second = df.columns[1]

            looks_like_filename = (
                df[first]
                .astype(str)
                .str.contains(
                    r"\.(jpg|jpeg|png|bmp)$",
                    case=False,
                    regex=True,
                )
                .mean()
                > 0.5
            )

            if looks_like_filename:

                image_col = first
                count_col = second

    if count_col is None:

        vals = pd.to_numeric(
            df.iloc[:, -1],
            errors="coerce"
        ).dropna()

        if len(vals):

            return (
                {},
                vals.to_numpy(
                    dtype=np.float64
                ),
            )

        raise ValueError(
            "Could not identify GT count column."
        )

    counts = pd.to_numeric(
        df[count_col],
        errors="coerce"
    )

    if image_col is not None:

        mapping = {}

        for filename, count in zip(
            df[image_col],
            counts
        ):

            if (
                pd.notna(filename)
                and pd.notna(count)
            ):

                mapping[
                    Path(str(filename)).name
                ] = float(count)

        print(
            "Filename-matched GT entries:",
            len(mapping)
        )

        return mapping, None

    return (
        {},
        counts.dropna().to_numpy(
            dtype=np.float64
        ),
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(gt, pred):

    gt = np.asarray(
        gt,
        dtype=np.float64
    )

    pred = np.asarray(
        pred,
        dtype=np.float64
    )

    err = pred - gt
    abs_err = np.abs(err)

    return {

        "number_of_images":
            int(len(gt)),

        "mean_ground_truth_count":
            float(np.mean(gt)),

        "mean_predicted_count":
            float(np.mean(pred)),

        "total_ground_truth_count":
            float(np.sum(gt)),

        "total_predicted_count":
            float(np.sum(pred)),

        "MAE":
            float(np.mean(abs_err)),

        "MSE":
            float(np.mean(err ** 2)),

        "RMSE":
            float(
                np.sqrt(
                    np.mean(err ** 2)
                )
            ),

        "mean_signed_error":
            float(np.mean(err)),

        "median_absolute_error":
            float(np.median(abs_err)),

        "maximum_absolute_error":
            float(np.max(abs_err)),

        "std_signed_error":
            float(
                np.std(
                    err,
                    ddof=1
                )
            )
            if len(err) > 1
            else 0.0,
    }


# ============================================================
# SAVE VISUALIZATION
# ============================================================

def save_annotated(
    image_path,
    pred,
    out_path,
    gt=None
):

    with Image.open(image_path) as im:

        im = im.convert("RGB")

    im.thumbnail((1280, 720))

    draw = ImageDraw.Draw(im)

    label = (
        f"Predicted: {pred:.2f}"
    )

    if gt is not None:

        label += (
            f" | Ground truth: {gt:.0f}"
        )

    draw.rectangle(
        (
            0,
            0,
            min(im.width, 700),
            42
        ),
        fill="black"
    )

    draw.text(
        (10, 10),
        label,
        fill="white"
    )

    im.save(
        out_path,
        quality=95
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ShanghaiTech Part-A "
            "CSRNet checkpoint on Mall dataset."
        )
    )

    parser.add_argument(
        "--image_dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--gt_file",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Resolve paths
    # --------------------------------------------------------

    def project_path(p):

        if p.is_absolute():
            return p

        return PROJECT_ROOT / p

    image_dir = project_path(
        args.image_dir
    )

    checkpoint = project_path(
        args.checkpoint
    )

    output_dir = project_path(
        args.output_dir
    )

    # --------------------------------------------------------
    # Validate paths
    # --------------------------------------------------------

    if not image_dir.is_dir():

        raise FileNotFoundError(
            f"Image directory not found:\n{image_dir}"
        )

    if not checkpoint.is_file():

        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint}"
        )

    # --------------------------------------------------------
    # Find images
    # --------------------------------------------------------

    images = sorted(
        p
        for p in image_dir.iterdir()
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
            f"No images found in:\n{image_dir}"
        )

    # --------------------------------------------------------
    # Create output folders
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    annotated_dir = (
        output_dir
        / "annotated_images"
    )

    annotated_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Ground truth
    # --------------------------------------------------------

    gt_map, ordered_gt = load_ground_truth(
        find_gt_file(
            image_dir,
            args.gt_file
        )
    )

    if ordered_gt is not None:

        if len(ordered_gt) != len(images):

            print(
                f"\nWARNING:"
                f" {len(ordered_gt)} GT counts "
                f"for {len(images)} images."
            )

            print(
                "Ordered matching uses the "
                "shorter length."
            )

            print(
                "Verify Mall frame ordering."
            )

        ordered_map = {

            images[i].name:
                float(ordered_gt[i])

            for i in range(
                min(
                    len(images),
                    len(ordered_gt)
                )
            )
        }

        gt_map = {
            **ordered_map,
            **gt_map
        }

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    print("\n" + "=" * 60)
    print("DEVICE INFORMATION")
    print("=" * 60)

    print("Device:", device)

    if device.type == "mps":

        print(
            "Apple Silicon GPU: MPS"
        )

    else:

        print(
            "MPS unavailable. Using CPU."
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model(
        checkpoint,
        device
    )

    print("\n" + "=" * 60)
    print("MALL EVALUATION")
    print("=" * 60)

    print(
        "Model: CSRNet"
    )

    print(
        "Checkpoint:",
        checkpoint
    )

    print(
        "Images:",
        len(images)
    )

    print(
        "GT matched:",
        sum(
            p.name in gt_map
            for p in images
        )
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    rows = []

    for i, image_path in enumerate(
        images,
        1
    ):

        try:

            with Image.open(
                image_path
            ) as im:

                im = im.convert("RGB")

            x = (
                preprocess(im)
                .unsqueeze(0)
                .to(device)
            )

            with torch.inference_mode():

                output = model(x)

            if isinstance(
                output,
                (tuple, list)
            ):

                output = output[0]

            pred = float(
                output
                .squeeze()
                .detach()
                .cpu()
                .sum()
                .item()
            )

            gt = gt_map.get(
                image_path.name
            )

            ann_path = (
                annotated_dir
                / f"{image_path.stem}_pred.jpg"
            )

            save_annotated(
                image_path,
                pred,
                ann_path,
                gt
            )

            rows.append({

                "image":
                    image_path.name,

                "gt_count":
                    gt,

                "predicted_count":
                    pred,

                "signed_error":
                    (
                        pred - gt
                        if gt is not None
                        else None
                    ),

                "absolute_error":
                    (
                        abs(pred - gt)
                        if gt is not None
                        else None
                    ),

                "squared_error":
                    (
                        (pred - gt) ** 2
                        if gt is not None
                        else None
                    ),

                "annotated_image_path":
                    str(ann_path),
            })

            print(
                f"[{i:03d}/{len(images):03d}] "
                f"{image_path.name}: "
                f"Pred={pred:.2f}, "
                f"GT={gt}"
            )

        except Exception as exc:

            print(
                f"ERROR processing "
                f"{image_path.name}: {exc}"
            )

    if not rows:

        raise RuntimeError(
            "No images were processed successfully."
        )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    df = pd.DataFrame(rows)

    csv_path = (
        output_dir
        / "mall_partA_predictions.csv"
    )

    df.to_csv(
        csv_path,
        index=False
    )

    print(
        "\nPredictions saved:",
        csv_path
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    valid = df.dropna(
        subset=[
            "gt_count"
        ]
    )

    if not valid.empty:

        metrics = calculate_metrics(

            valid[
                "gt_count"
            ].to_numpy(float),

            valid[
                "predicted_count"
            ].to_numpy(float),
        )

        json_path = (
            output_dir
            / "mall_partA_metrics.json"
        )

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                metrics,
                f,
                indent=4
            )

        print(
            "\n" + "=" * 60
        )

        print(
            "FINAL MALL RESULTS"
        )

        print(
            "=" * 60
        )

        for key, value in metrics.items():

            if isinstance(
                value,
                float
            ):

                print(
                    f"{key}: {value:.4f}"
                )

            else:

                print(
                    f"{key}: {value}"
                )

        print(
            "\nMetrics saved:",
            json_path
        )

    else:

        print(
            "\nNo GT matches."
        )

        print(
            "Predictions available, "
            "but metrics cannot be calculated."
        )

    print(
        "\nAnnotated images:",
        annotated_dir
    )

    print(
        "\nEvaluation completed."
    )


if __name__ == "__main__":
    main()