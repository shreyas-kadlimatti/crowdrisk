
import sys
import json
import argparse
from pathlib import Path

# Ensure E:\Stampede is importable when running scripts/test_mall.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from models.csrnetB import CSRNetB


# ============================================================
# DEFAULT PATHS
# ============================================================

DEFAULT_IMAGE_DIR = PROJECT_ROOT / "dataset" / "mall_dataset" / "frames"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "partB_csrnet_v1"
    / "best_csrnet_b_mae.pth"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "mall_eval_partB_model"
)

# Automatically search for common annotation filenames.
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
# PREPROCESSING
# Must match your Part B training preprocessing.
# ============================================================

preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(checkpoint_path, device):
    model = CSRNetB(pretrained=False)

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "ema_state_dict" in checkpoint:
            state = checkpoint["ema_state_dict"]
        elif "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        else:
            state = checkpoint
    else:
        state = checkpoint

    if not isinstance(state, dict):
        raise ValueError("Could not find a model state dictionary.")

    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
    }

    model.load_state_dict(state)
    model.to(device).eval()
    return model


# ============================================================
# GROUND-TRUTH DISCOVERY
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

    dataset_dir = image_dir.parent

    # Search the dataset folder and project dataset folder.
    search_dirs = [dataset_dir, image_dir, PROJECT_ROOT / "dataset"]

    for folder in search_dirs:
        if not folder.is_dir():
            continue

        for filename in GT_CANDIDATES:
            candidate = folder / filename
            if candidate.is_file():
                return candidate

    # Search one level beneath the dataset folder.
    if dataset_dir.is_dir():
        for candidate in dataset_dir.glob("*/*"):
            if candidate.is_file() and candidate.name.lower() in {
                name.lower() for name in GT_CANDIDATES
            }:
                return candidate

    return None


# ============================================================
# LOAD GROUND TRUTH FROM CSV / EXCEL / TXT / MAT
#
# Returns:
#   filename_to_count: mapping of filename -> actual count
#   ordered_counts: optional counts aligned to sorted image list
# ============================================================

def load_ground_truth(gt_path):
    if gt_path is None:
        print("WARNING: No annotation file was discovered.")
        return {}, None

    print(f"Ground-truth file: {gt_path}")
    suffix = gt_path.suffix.lower()

    # Common Shanghai/Mall benchmark format: mall_gt.mat
    if suffix == ".mat":
        from scipy.io import loadmat

        data = loadmat(gt_path)
        public_keys = [k for k in data if not k.startswith("__")]

        print("MAT variables:", public_keys)

        # Prefer common count variable names.
        preferred = [
            "count", "counts", "gt_count", "ground_truth",
            "groundTruth", "mall_gt"
        ]

        selected = None
        for key in preferred:
            if key in data:
                arr = np.asarray(data[key])
                if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                    selected = arr
                    print("Using MAT variable:", key)
                    break

        # If names differ, use a numeric vector with one count per frame.
        if selected is None:
            candidates = []
            for key in public_keys:
                arr = np.asarray(data[key])
                if (
                    arr.size > 0
                    and np.issubdtype(arr.dtype, np.number)
                    and arr.ndim <= 2
                    and 1 in arr.shape or arr.ndim == 1
                ):
                    candidates.append((key, arr))

            if len(candidates) == 1:
                key, selected = candidates[0]
                print("Using numeric vector:", key)

        if selected is None:
            raise ValueError(
                "Could not identify a ground-truth count vector in "
                f"{gt_path}. MAT variables: {public_keys}"
            )

        counts = np.asarray(selected, dtype=np.float64).reshape(-1)
        counts = counts[np.isfinite(counts)]

        return {}, counts

    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(gt_path)
    elif suffix == ".csv":
        df = pd.read_csv(gt_path)
    elif suffix in {".txt", ".tsv"}:
        # Try common delimiters.
        df = pd.read_csv(gt_path, sep=None, engine="python", header=None)
    else:
        raise ValueError(f"Unsupported annotation format: {suffix}")

    print("Annotation columns:", list(df.columns))
    print("Annotation rows:", len(df))

    # Normalize column names.
    normalized = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    filename_names = {
        "image", "filename", "file_name", "frame", "frame_name",
        "img", "image_name", "path", "image_path"
    }
    count_names = {
        "gt_count", "count", "counts", "ground_truth",
        "groundtruth", "people", "people_count", "num_people",
        "number_of_people", "target", "label"
    }

    image_col = next(
        (normalized[k] for k in filename_names if k in normalized), None
    )
    count_col = next(
        (normalized[k] for k in count_names if k in normalized), None
    )

    # Handle headerless TXT or CSV containing filename,count.
    if image_col is None or count_col is None:
        if df.shape[1] >= 2:
            first_col = df.columns[0]
            second_col = df.columns[1]

            first_values = df[first_col].astype(str)
            looks_like_filenames = first_values.str.contains(
                r"\.(jpg|jpeg|png|bmp)$", case=False, regex=True
            ).mean() > 0.5

            if looks_like_filenames:
                image_col, count_col = first_col, second_col

    if count_col is None:
        # Single-column files may contain only ordered counts.
        numeric = pd.to_numeric(df.iloc[:, -1], errors="coerce")
        numeric = numeric.dropna()

        if len(numeric) > 0:
            return {}, numeric.to_numpy(dtype=np.float64)

        raise ValueError(
            "Could not identify the ground-truth count column. "
            "Please inspect the printed annotation columns."
        )

    counts = pd.to_numeric(df[count_col], errors="coerce")

    if image_col is not None:
        mapping = {}
        for filename, count in zip(df[image_col], counts):
            if pd.isna(filename) or pd.isna(count):
                continue
            mapping[Path(str(filename)).name] = float(count)

        print("Filename-based ground-truth entries:", len(mapping))
        return mapping, None

    counts = counts.dropna().to_numpy(dtype=np.float64)
    return {}, counts


# ============================================================
# EVALUATION METRICS (NO MAPE OR R2)
# ============================================================

def calculate_metrics(gt, pred):
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)

    error = pred - gt
    abs_error = np.abs(error)

    return {
        "number_of_images": int(len(gt)),
        "mean_ground_truth_count": float(np.mean(gt)),
        "mean_predicted_count": float(np.mean(pred)),
        "total_ground_truth_count": float(np.sum(gt)),
        "total_predicted_count": float(np.sum(pred)),
        "MAE": float(np.mean(abs_error)),
        "MSE": float(np.mean(error ** 2)),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "mean_signed_error": float(np.mean(error)),
        "median_absolute_error": float(np.median(abs_error)),
        "maximum_absolute_error": float(np.max(abs_error)),
        "std_signed_error": (
            float(np.std(error, ddof=1)) if len(error) > 1 else 0.0
        ),
    }


# ============================================================
# ANNOTATED IMAGE
# ============================================================

def save_annotated_image(image_path, pred_count, output_path, gt=None):
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    image.thumbnail((1280, 720))
    draw = ImageDraw.Draw(image)

    label = f"Predicted: {pred_count:.2f}"
    if gt is not None:
        label += f" | Ground truth: {gt:.0f}"

    draw.rectangle((0, 0, 520, 42), fill="black")
    draw.text((10, 10), label, fill="white")
    image.save(output_path)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image_dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--gt_file",
        type=Path,
        default=None,
        help="Optional explicit GT CSV/TXT/XLSX/MAT file."
    )

    args = parser.parse_args()

    def project_path(path):
        return path if path.is_absolute() else PROJECT_ROOT / path

    image_dir = project_path(args.image_dir)
    checkpoint_path = project_path(args.checkpoint)
    output_dir = project_path(args.output_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_dir / "annotated_images"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not images:
        raise RuntimeError(f"No images found in {image_dir}")

    gt_file = find_gt_file(image_dir, args.gt_file)
    gt_map, ordered_gt = load_ground_truth(gt_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model = load_model(checkpoint_path, device)

    # Align ordered ground-truth vectors with sorted images.
    if ordered_gt is not None:
        if len(ordered_gt) != len(images):
            print(
                f"WARNING: {len(ordered_gt)} GT counts but "
                f"{len(images)} images. Ordered matching will use "
                "the shorter length only; verify ordering."
            )
        ordered_count_map = {
            images[i].name: float(ordered_gt[i])
            for i in range(min(len(images), len(ordered_gt)))
        }
        gt_map = {**ordered_count_map, **gt_map}

    print("Images found:", len(images))
    print("Ground-truth counts matched:", sum(p.name in gt_map for p in images))
    print("Starting prediction...\n")

    results = []

    for i, image_path in enumerate(images, start=1):
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")

            x = preprocess(image).unsqueeze(0).to(device)

            with torch.inference_mode():
                output = model(x)

            if isinstance(output, (tuple, list)):
                output = output[0]

            density = output.squeeze().detach().cpu().numpy()
            predicted_count = float(np.sum(density))

            gt = gt_map.get(image_path.name)

            annotated_path = annotated_dir / f"{image_path.stem}_pred.jpg"
            save_annotated_image(image_path, predicted_count, annotated_path, gt)

            results.append({
                "image": image_path.name,
                "gt_count": gt,
                "predicted_count": predicted_count,
                "signed_error": predicted_count - gt if gt is not None else None,
                "absolute_error": abs(predicted_count - gt) if gt is not None else None,
                "squared_error": (predicted_count - gt) ** 2 if gt is not None else None,
                "annotated_image_path": str(annotated_path),
            })

            print(
                f"[{i}/{len(images)}] {image_path.name}: "
                f"predicted={predicted_count:.2f}, GT={gt}"
            )

        except Exception as exc:
            print(f"ERROR processing {image_path.name}: {exc}")

    if not results:
        raise RuntimeError("No images were successfully processed.")

    df = pd.DataFrame(results)
    predictions_path = output_dir / "mall_predictions.csv"
    df.to_csv(predictions_path, index=False)
    print("\nPredictions saved:", predictions_path)

    valid = df.dropna(subset=["gt_count"])

    if not valid.empty:
        metrics = calculate_metrics(
            valid["gt_count"].to_numpy(dtype=float),
            valid["predicted_count"].to_numpy(dtype=float)
        )

        metrics_path = output_dir / "mall_evaluation_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)

        print("\n========== EVALUATION METRICS ==========")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

        print("Metrics saved:", metrics_path)
    else:
        print(
            "\nNo ground-truth counts matched the images. "
            "Check the annotation file and image ordering."
        )

    print("\nAnnotated images:", annotated_dir)
    print("Testing completed.")


if __name__ == "__main__":
    main()