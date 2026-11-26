from pathlib import Path
import argparse
import csv
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat

ROOT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT_DIR / "dataset" / "ShanghaiTech" / "part_B" / "test_data" / "images"
GROUND_TRUTH_DIR = ROOT_DIR / "dataset" / "ShanghaiTech" / "part_B" / "test_data" / "ground-truth"
EXPERIMENT_NAME = "partB_csrnet_v1"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints" / EXPERIMENT_NAME
OUTPUT_DIR = ROOT_DIR / "outputs" / EXPERIMENT_NAME
CSV_PATH = OUTPUT_DIR / "csrnet_b_partB_test_analysis.csv"
VISUALIZATION_DIR = OUTPUT_DIR / "test_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_CHECKPOINT_PATH = CHECKPOINT_DIR / "best_csrnet_b_mae.pth"

sys.path.insert(0, str(ROOT_DIR))
from models.csrnet import CSRNetB
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate CSRNet-B trained on ShanghaiTech Part B.")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH))
    return p.parse_args()


def extract_points_from_mat(mat, gt_path):
    if "image_info" in mat:
        try:
            obj = mat["image_info"]
            while isinstance(obj, np.ndarray) and obj.size:
                obj = obj.flat[0]
            if hasattr(obj, "location"):
                pts = np.asarray(obj.location)
                return pts.reshape(-1, 2) if pts.size else np.empty((0, 2))
        except Exception:
            pass
        try:
            info = mat["image_info"]
            if info.dtype.names and "location" in info.dtype.names:
                pts = np.asarray(info["location"])
                while pts.dtype == object and pts.size == 1:
                    pts = np.asarray(pts.flat[0])
                return pts.reshape(-1, 2) if pts.size else np.empty((0, 2))
        except Exception:
            pass
    for key in ("annPoints", "points", "location", "head_points", "annotations"):
        if key not in mat:
            continue
        pts = np.asarray(mat[key])
        if pts.size == 0:
            return np.empty((0, 2))
        if pts.ndim == 2:
            if pts.shape[1] == 2:
                return pts
            if pts.shape[0] == 2:
                return pts.T
    raise ValueError(f"Could not extract annotation points from {gt_path}")


def load_gt_count(image_name):
    gt_path = GROUND_TRUTH_DIR / f"GT_{Path(image_name).stem}.mat"
    if not gt_path.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {gt_path}")
    mat = loadmat(gt_path, squeeze_me=False, struct_as_record=False)
    return float(extract_points_from_mat(mat, gt_path).shape[0])


def preprocess(path):
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3,1,1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3,1,1)
    return torch.from_numpy((image-mean)/std).float()


def save_visualization(path, gt, pred, err):
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    text = f"GT: {gt:.0f}  Pred: {pred:.2f}  Abs Error: {err:.2f}"
    draw.rectangle([0, 0, min(image.width-1, 850), min(image.height-1, 45)], fill=(0,0,0))
    draw.text((8, 8), text, fill=(255,255,255), font=font)
    image.save(VISUALIZATION_DIR / path.name, quality=95)


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = ROOT_DIR / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not IMAGE_DIR.is_dir() or not GROUND_TRUTH_DIR.is_dir():
        raise FileNotFoundError(f"Part B test images/ground truth folders not found under {ROOT_DIR / 'dataset' / 'ShanghaiTech' / 'part_B' / 'test_data'}")
    images = sorted(IMAGE_DIR.glob("*.jpg"))
    if not images:
        raise RuntimeError(f"No JPG images found in {IMAGE_DIR}")

    model = CSRNetB(pretrained=False).to(DEVICE)
    ckpt = torch.load(checkpoint, map_location=DEVICE)
    if isinstance(ckpt, dict) and "ema_state_dict" in ckpt:
        state = ckpt["ema_state_dict"]
        print("Using EMA weights.")
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        print("EMA weights not present; using model weights.")
    elif isinstance(ckpt, dict) and ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
        state = ckpt
        print("Using plain state_dict.")
    else:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint}")
    model.load_state_dict(state)
    model.eval()

    rows = []
    with torch.no_grad():
        for i, path in enumerate(images, 1):
            x = preprocess(path).unsqueeze(0).to(DEVICE)
            gt = load_gt_count(path.name)
            pred = float(model(x).float().sum().item())
            error = pred - gt
            rows.append({
                "image": path.name, "gt_count": gt, "predicted_count": pred,
                "signed_error": error, "absolute_error": abs(error),
                "squared_error": error**2,
            })
            save_visualization(path, gt, pred, abs(error))
            print(f"[{i:03d}/{len(images):03d}] {path.name:<15} GT={gt:8.2f} Pred={pred:8.2f} AbsErr={abs(error):8.2f}")

    errors = np.array([r["predicted_count"]-r["gt_count"] for r in rows], dtype=np.float64)
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors**2))
    rmse = float(np.sqrt(mse))
    signed = float(np.mean(errors))
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image","gt_count","predicted_count","signed_error","absolute_error","squared_error"])
        writer.writeheader()
        writer.writerows(rows)

    print("="*68)
    print("SHANGHAITECH PART B TEST RESULTS")
    print(f"Checkpoint: {checkpoint}")
    print(f"Device: {DEVICE}")
    print(f"Test images: {len(rows)}")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Mean signed error: {signed:.4f}")
    print(f"CSV: {CSV_PATH}")
    print(f"Visualizations: {VISUALIZATION_DIR}")
    print("="*68)


if __name__ == "__main__":
    main()
