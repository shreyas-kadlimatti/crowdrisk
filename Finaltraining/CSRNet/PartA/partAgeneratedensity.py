"""
CUDA-enabled density-map generator for ShanghaiTech Part A.

Compatibility notes:
- Annotation extraction, KDTree neighbour distances, sigma formula, point rounding
  and clipping, per-person normalization, map dimensions, and .npy output format
  follow the original generator described in the project.
- SciPy KDTree remains on CPU.
- When CUDA is available, Gaussian patches are calculated and accumulated with
  PyTorch on the GPU. This is a replacement implementation for
  scipy.ndimage.gaussian_filter, so output values may differ slightly (and the
  GPU implementation may not be faster for every image).
- When CUDA is unavailable, the original SciPy Gaussian-filter method is used.
- Set SKIP_EXISTING_MAPS = True to preserve valid existing maps; False regenerates
  and overwrites them.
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
IMAGE_DIR = os.path.join(
    PROJECT_ROOT, "dataset", "ShanghaiTech", "part_A", "train_data", "images"
)
GT_DIR = os.path.join(
    PROJECT_ROOT, "dataset", "ShanghaiTech", "part_A", "train_data", "ground-truth"
)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "density_maps")

NEIGHBOR_COUNT = 4
SIGMA_FACTOR = 0.3
MIN_SIGMA = 1.0
MAX_SIGMA = 15.0
SINGLE_PERSON_SIGMA = 15.0
GAUSSIAN_TRUNCATE = 4.0

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")

# False regenerates and overwrites existing .npy files. Set True to reuse valid
# existing maps that match the image shape and whose sum matches the GT count.
SKIP_EXISTING_MAPS = False


def load_points(mat_path):
    """Extract ShanghaiTech Part A annotation points from a GT .mat file."""
    mat = loadmat(mat_path)
    try:
        points = mat["image_info"][0, 0][0, 0][0]
    except Exception as error:
        raise ValueError(
            f"Unable to extract annotation points from:\n{mat_path}"
        ) from error

    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    return points.reshape(-1, 2)


def gaussian_patch_cpu(height, width, x, y, sigma, density):
    """CPU fallback using the original SciPy Gaussian-filter method."""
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
    """
    Create and accumulate one normalized, truncated isotropic Gaussian patch
    on CUDA. This is mathematically equivalent to a sampled separable Gaussian
    away from implementation-level floating-point differences.
    """
    radius = max(1, int(GAUSSIAN_TRUNCATE * float(sigma) + 0.5))
    x0 = max(0, x - radius)
    x1 = min(width, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(height, y + radius + 1)

    xs = torch.arange(x0, x1, device=DEVICE, dtype=torch.float32) - float(x)
    ys = torch.arange(y0, y1, device=DEVICE, dtype=torch.float32) - float(y)
    sigma_t = torch.tensor(float(sigma), device=DEVICE, dtype=torch.float32)

    gx = torch.exp(-(xs * xs) / (2.0 * sigma_t * sigma_t))
    gy = torch.exp(-(ys * ys) / (2.0 * sigma_t * sigma_t))
    kernel = gy[:, None] * gx[None, :]
    kernel_sum = kernel.sum()

    # Normalize each person's contribution to one, including at image edges.
    kernel = kernel / kernel_sum.clamp_min(1e-12)
    density_gpu[y0:y1, x0:x1] += kernel


def generate_density_map(height, width, points):
    number_of_points = len(points)

    if number_of_points == 0:
        return np.zeros((height, width), dtype=np.float32)

    # Match original point rounding and clipping.
    rounded_points = []
    for point in points:
        x = int(np.clip(round(float(point[0])), 0, width - 1))
        y = int(np.clip(round(float(point[1])), 0, height - 1))
        rounded_points.append((x, y))

    # Preserve the original KDTree neighbour-distance sigma rule.
    if number_of_points == 1:
        sigmas = [SINGLE_PERSON_SIGMA]
    else:
        tree = KDTree(points)
        k = min(NEIGHBOR_COUNT, number_of_points)
        distances, _ = tree.query(points, k=k)
        sigmas = []
        for index in range(number_of_points):
            neighbour_distances = distances[index, 1:]
            if len(neighbour_distances) > 0:
                average_distance = np.mean(neighbour_distances)
                sigma = SIGMA_FACTOR * average_distance
            else:
                sigma = SINGLE_PERSON_SIGMA
            sigmas.append(float(np.clip(sigma, MIN_SIGMA, MAX_SIGMA)))

    if not USE_CUDA:
        density = np.zeros((height, width), dtype=np.float32)
        for (x, y), sigma in zip(rounded_points, sigmas):
            gaussian_patch_cpu(height, width, x, y, sigma, density)
        return density

    density_gpu = torch.zeros((height, width), dtype=torch.float32, device=DEVICE)
    for (x, y), sigma in zip(rounded_points, sigmas):
        gaussian_patch_cuda(height, width, x, y, sigma, density_gpu)

    # Moving the completed map back to CPU synchronizes the work for this image.
    return density_gpu.cpu().numpy()


def main():
    if not os.path.isdir(IMAGE_DIR):
        raise FileNotFoundError(f"Image directory not found:\n{IMAGE_DIR}")
    if not os.path.isdir(GT_DIR):
        raise FileNotFoundError(f"Ground-truth directory not found:\n{GT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_files = sorted(
        name for name in os.listdir(IMAGE_DIR)
        if name.lower().endswith(".jpg")
    )
    if not image_files:
        raise RuntimeError(f"No JPG images found in:\n{IMAGE_DIR}")

    print("=" * 64)
    print("CSRNet-B CUDA Density Map Generation")
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print(
        f"Device          : {torch.cuda.get_device_name(0) if USE_CUDA else 'CPU fallback'}"
    )
    print(f"Images found    : {len(image_files)}")
    print(f"Image directory : {IMAGE_DIR}")
    print(f"Ground truth    : {GT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Skip existing   : {SKIP_EXISTING_MAPS}")
    print("=" * 64)

    total_images = len(image_files)
    successful_images = 0
    skipped_images = 0
    missing_gt = 0
    read_errors = 0
    count_errors = []
    total_gt_people = 0.0
    total_density_people = 0.0

    for image_name in tqdm(image_files, desc="Generating density maps"):
        stem = os.path.splitext(image_name)[0]
        image_path = os.path.join(IMAGE_DIR, image_name)
        gt_path = os.path.join(GT_DIR, f"GT_{stem}.mat")
        output_path = os.path.join(OUTPUT_DIR, f"{stem}.npy")

        if not os.path.isfile(gt_path):
            missing_gt += 1
            tqdm.write(f"Missing GT: {gt_path}")
            continue

        image = cv2.imread(image_path)
        if image is None:
            read_errors += 1
            tqdm.write(f"Unable to read image: {image_path}")
            continue

        height, width = image.shape[:2]

        if SKIP_EXISTING_MAPS and os.path.isfile(output_path):
            try:
                existing = np.load(output_path)
                if existing.shape == (height, width) and np.isfinite(existing).all():
                    points = load_points(gt_path)
                    gt_count = len(points)
                    density_count = float(existing.sum())
                    if abs(density_count - gt_count) <= 0.05:
                        total_gt_people += gt_count
                        total_density_people += density_count
                        successful_images += 1
                        skipped_images += 1
                        continue
            except Exception:
                # Invalid or unreadable existing map: regenerate it below.
                pass

        points = load_points(gt_path)
        expected_count = len(points)
        density = generate_density_map(height, width, points)
        generated_count = float(density.sum())
        difference = abs(generated_count - expected_count)

        total_gt_people += expected_count
        total_density_people += generated_count
        if difference > 0.01:
            count_errors.append(
                (image_name, expected_count, generated_count, difference)
            )

        np.save(output_path, density.astype(np.float32))
        successful_images += 1

    if USE_CUDA:
        torch.cuda.synchronize()

    print("\n" + "=" * 64)
    print("DENSITY MAP GENERATION COMPLETED")
    print(f"Total images        : {total_images}")
    print(f"Successfully saved  : {successful_images}")
    print(f"Skipped existing    : {skipped_images}")
    print(f"Missing GT          : {missing_gt}")
    print(f"Image read errors   : {read_errors}")
    print(f"Count warnings      : {len(count_errors)}")
    print(f"Total GT people     : {total_gt_people:.2f}")
    print(f"Total density count : {total_density_people:.2f}")
    if count_errors:
        print("\nFirst count warnings:")
        for name, expected, generated, difference in count_errors[:10]:
            print(
                f"{name}: GT={expected}, density={generated:.6f}, "
                f"difference={difference:.6f}"
            )
    else:
        print("All generated maps passed the count-preservation check.")
    print("=" * 64)


if __name__ == "__main__":
    main()
