from pathlib import Path
import argparse
import csv
import sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat

ROOT_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT_DIR / "dataset" / "ShanghaiTech" / "part_A" / "test_data" / "images"
GROUND_TRUTH_DIR = ROOT_DIR / "dataset" / "ShanghaiTech" / "part_A" / "test_data" / "ground-truth"

EXPERIMENT_NAME = "mae_tuned_v1"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints" / EXPERIMENT_NAME
OUTPUT_DIR = ROOT_DIR / "outputs" / EXPERIMENT_NAME
CSV_PATH = OUTPUT_DIR / "csrnet_b_test_analysis.csv"
VISUALIZATION_DIR = OUTPUT_DIR / "test_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CHECKPOINT_PATH = CHECKPOINT_DIR / "best_csrnet_b_mae.pth"
sys.path.insert(0, str(ROOT_DIR))
from models.csrnet import CSRNetB

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the multiscale/differential-LR/EMA CSRNet-B.")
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
            if pts.shape[1] == 2: return pts
            if pts.shape[0] == 2: return pts.T
    raise ValueError(f"Could not extract annotation points from {gt_path}")


def load_gt_count(image_name):
    gt_path = GROUND_TRUTH_DIR / f"GT_{Path(image_name).stem}.mat"
    mat = loadmat(gt_path, squeeze_me=False, struct_as_record=False)
    return float(extract_points_from_mat(mat, gt_path).shape[0])


def preprocess(image_path):
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3,1,1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3,1,1)
    return torch.from_numpy((image - mean) / std).float()


def save_visualization(path, gt, pred, err):
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 32)
    except Exception:
        font = ImageFont.load_default()
    text = f"GT: {gt:.0f}  Pred: {pred:.2f}  Abs Error: {err:.2f}"
    draw.rectangle([10,10,700,60], fill=(0,0,0))
    draw.text((20,20), text, fill=(255,255,255), font=font)
    image.save(VISUALIZATION_DIR / path.name, quality=95)


def main():
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    images = sorted(IMAGE_DIR.glob("*.jpg"))
    if not images:
        raise RuntimeError("No test images found.")

    model = CSRNetB(pretrained=False).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    # Prefer EMA weights when present; support plain state_dict checkpoints too.
    if isinstance(ckpt, dict) and "ema_state_dict" in ckpt:
        state = ckpt["ema_state_dict"]
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        print("Warning: EMA weights not found; using model_state_dict.")
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
        print("Loading a plain model state_dict checkpoint.")
        state = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")
    model.load_state_dict(state)
    model.eval()

    results = []
    with torch.no_grad():
        for i, path in enumerate(images, 1):
            x = preprocess(path).unsqueeze(0).to(DEVICE)
            gt = load_gt_count(path.name)
            pred = float(model(x).float().sum().item())
            err = pred - gt
            results.append({
                "image": path.name, "gt_count": gt, "predicted_count": pred,
                "signed_error": err, "absolute_error": abs(err), "squared_error": err*err
            })
            save_visualization(path, gt, pred, abs(err))
            print(f"[{i:03d}/{len(images):03d}] {path.name:<15} GT={gt:8.2f} Pred={pred:8.2f} Error={abs(err):8.2f}")

    errors = np.array([r["predicted_count"]-r["gt_count"] for r in results], dtype=np.float64)
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors**2))
    rmse = float(np.sqrt(mse))
    signed = float(np.mean(errors))

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        fields = ["image","gt_count","predicted_count","signed_error","absolute_error","squared_error"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)

    print("="*72)
    print("OFFICIAL TEST RESULTS - MULTISCALE + DIFFERENTIAL LR + EMA")
    print("="*72)
    print(f"Checkpoint: {ckpt_path}")
    print(f"Test images: {len(results)}")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Mean signed error: {signed:.4f}")
    print(f"CSV: {CSV_PATH}")
    print(f"Visualizations: {VISUALIZATION_DIR}")


if __name__ == "__main__":
    main()
