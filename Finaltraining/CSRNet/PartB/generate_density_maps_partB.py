"""
Density-map generator for ShanghaiTech Part B.
Uses the same annotation extraction and Gaussian construction approach as the
provided Part A generator, but writes maps to density_maps/part_B to avoid
overwriting Part A maps.
"""
import os
import cv2
import numpy as np
import torch
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMAGE_DIR = os.path.join(PROJECT_ROOT, "dataset", "ShanghaiTech", "part_B", "train_data", "images")
GT_DIR = os.path.join(PROJECT_ROOT, "dataset", "ShanghaiTech", "part_B", "train_data", "ground-truth")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "density_maps", "part_B")

NEIGHBOR_COUNT = 4
SIGMA_FACTOR = 0.3
MIN_SIGMA = 1.0
MAX_SIGMA = 15.0
SINGLE_PERSON_SIGMA = 15.0
GAUSSIAN_TRUNCATE = 4.0
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
SKIP_EXISTING_MAPS = False


def load_points(mat_path):
    mat = loadmat(mat_path)
    try:
        points = mat["image_info"][0, 0][0, 0][0]
    except Exception as error:
        raise ValueError(f"Unable to extract points from: {mat_path}") from error
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    return points.reshape(-1, 2)


def gaussian_patch_cpu(height, width, x, y, sigma, density):
    impulse = np.zeros((height, width), dtype=np.float32)
    impulse[y, x] = 1.0
    person_density = gaussian_filter(
        impulse, sigma=sigma, mode="constant", truncate=GAUSSIAN_TRUNCATE
    )
    person_sum = float(person_density.sum())
    if person_sum > 0:
        person_density /= person_sum
    density += person_density


def gaussian_patch_cuda(height, width, x, y, sigma, density_gpu):
    radius = max(1, int(GAUSSIAN_TRUNCATE * float(sigma) + 0.5))
    x0, x1 = max(0, x-radius), min(width, x+radius+1)
    y0, y1 = max(0, y-radius), min(height, y+radius+1)
    xs = torch.arange(x0, x1, device=DEVICE, dtype=torch.float32) - float(x)
    ys = torch.arange(y0, y1, device=DEVICE, dtype=torch.float32) - float(y)
    sigma_t = torch.tensor(float(sigma), device=DEVICE, dtype=torch.float32)
    gx = torch.exp(-(xs*xs)/(2*sigma_t*sigma_t))
    gy = torch.exp(-(ys*ys)/(2*sigma_t*sigma_t))
    kernel = gy[:, None] * gx[None, :]
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    density_gpu[y0:y1, x0:x1] += kernel


def generate_density_map(height, width, points):
    if len(points) == 0:
        return np.zeros((height, width), dtype=np.float32)

    rounded = [
        (int(np.clip(round(float(p[0])), 0, width-1)),
         int(np.clip(round(float(p[1])), 0, height-1)))
        for p in points
    ]

    if len(points) == 1:
        sigmas = [SINGLE_PERSON_SIGMA]
    else:
        tree = KDTree(points)
        k = min(NEIGHBOR_COUNT, len(points))
        distances, _ = tree.query(points, k=k)
        sigmas = []
        for i in range(len(points)):
            neighbors = distances[i, 1:]
            sigma = SIGMA_FACTOR * np.mean(neighbors) if len(neighbors) else SINGLE_PERSON_SIGMA
            sigmas.append(float(np.clip(sigma, MIN_SIGMA, MAX_SIGMA)))

    if not USE_CUDA:
        density = np.zeros((height, width), dtype=np.float32)
        for (x, y), sigma in zip(rounded, sigmas):
            gaussian_patch_cpu(height, width, x, y, sigma, density)
        return density

    density_gpu = torch.zeros((height, width), dtype=torch.float32, device=DEVICE)
    for (x, y), sigma in zip(rounded, sigmas):
        gaussian_patch_cuda(height, width, x, y, sigma, density_gpu)
    return density_gpu.cpu().numpy()


def main():
    for folder in (IMAGE_DIR, GT_DIR):
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Required Part B folder not found: {folder}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    images = sorted(n for n in os.listdir(IMAGE_DIR) if n.lower().endswith(".jpg"))
    if not images:
        raise RuntimeError(f"No JPG images found in {IMAGE_DIR}")

    print("ShanghaiTech Part B density-map generation")
    print(f"Device: {torch.cuda.get_device_name(0) if USE_CUDA else 'CPU'}")
    print(f"Images: {len(images)}")
    print(f"Output: {OUTPUT_DIR}")

    ok = missing = bad_count = 0
    for name in tqdm(images, desc="Part B density maps"):
        stem = os.path.splitext(name)[0]
        gt_path = os.path.join(GT_DIR, f"GT_{stem}.mat")
        image_path = os.path.join(IMAGE_DIR, name)
        out_path = os.path.join(OUTPUT_DIR, f"{stem}.npy")
        if not os.path.isfile(gt_path):
            missing += 1
            tqdm.write(f"Missing GT: {gt_path}")
            continue
        image = cv2.imread(image_path)
        if image is None:
            tqdm.write(f"Could not read image: {image_path}")
            continue
        h, w = image.shape[:2]

        if SKIP_EXISTING_MAPS and os.path.isfile(out_path):
            try:
                old = np.load(out_path)
                pts = load_points(gt_path)
                if old.shape == (h, w) and np.isfinite(old).all() and abs(float(old.sum())-len(pts)) <= 0.05:
                    ok += 1
                    continue
            except Exception:
                pass

        points = load_points(gt_path)
        density = generate_density_map(h, w, points)
        if abs(float(density.sum()) - len(points)) > 0.01:
            bad_count += 1
            tqdm.write(f"Count mismatch warning: {name}, GT={len(points)}, map={density.sum():.4f}")
        np.save(out_path, density.astype(np.float32))
        ok += 1

    if USE_CUDA:
        torch.cuda.synchronize()
    print("="*60)
    print(f"Part B maps processed: {ok}/{len(images)}")
    print(f"Missing annotation files: {missing}")
    print(f"Count-preservation warnings: {bad_count}")
    print(f"Density-map folder: {OUTPUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
