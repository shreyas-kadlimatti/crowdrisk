"""Exact feature extraction functions matching UMN training pipeline."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from torchvision import transforms

# Exact ordered 8 features expected by scaler_A.pkl and RiskLSTM
FEATURE_COLUMNS = [
    "count",
    "delta_count",
    "mean_magnitude",
    "motion_ratio",
    "mean_acceleration",
    "mean_divergence",
    "scene_change",
    "motion_entropy",
]

# Exact Farneback Dense Optical Flow parameters from optical_flow_umn.py
PYRAMID_SCALE = 0.5
LEVELS = 3
WINDOW_SIZE = 15
ITERATIONS = 3
POLY_N = 5
POLY_SIGMA = 1.2
FLAGS = 0

# Exact motion feature parameters from optical_flow_umn.py
MOTION_THRESHOLD = 1.0
ENTROPY_BINS = 32

# Exact CSRNet image preprocessing from extract_umn_csrnet_features.py
CSRNET_PREPROCESS = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def calculate_farneback_flow(previous_gray: np.ndarray, current_gray: np.ndarray) -> np.ndarray:
    """Compute dense optical flow using exact Farneback parameters."""
    return cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        PYRAMID_SCALE,
        LEVELS,
        WINDOW_SIZE,
        ITERATIONS,
        POLY_N,
        POLY_SIGMA,
        FLAGS,
    )


def calculate_motion_statistics(flow: np.ndarray) -> Dict[str, float]:
    """Compute flow magnitude statistics and active motion ratio."""
    fx = flow[..., 0]
    fy = flow[..., 1]
    magnitude, _ = cv2.cartToPolar(fx, fy, angleInDegrees=False)
    return {
        "mean_magnitude": float(np.mean(magnitude)),
        "motion_ratio": float(np.mean(magnitude > MOTION_THRESHOLD)),
    }


def calculate_acceleration(
    previous_flow: Optional[np.ndarray], current_flow: np.ndarray
) -> float:
    """Compute mean magnitude of flow velocity difference between consecutive steps."""
    if previous_flow is None:
        return 0.0
    diff = current_flow - previous_flow
    accel_mag = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)
    return float(np.mean(accel_mag))


def calculate_divergence(flow: np.ndarray) -> float:
    """Compute mean absolute spatial divergence of optical flow."""
    u = flow[..., 0]
    v = flow[..., 1]
    du_dx = cv2.Sobel(u, cv2.CV_32F, 1, 0, ksize=3)
    dv_dy = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.abs(du_dx + dv_dy)))


def calculate_scene_change(previous_gray: np.ndarray, current_gray: np.ndarray) -> float:
    """Compute SSIM-derived structural scene change (1 - SSIM)."""
    score = ssim(previous_gray, current_gray, data_range=255)
    return float(1.0 - score)


def calculate_motion_entropy(flow: np.ndarray) -> float:
    """Compute Shannon entropy (base 2) over 32-bin flow magnitude histogram."""
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    magnitude = magnitude.flatten()
    magnitude = magnitude[np.isfinite(magnitude)]
    if magnitude.size == 0:
        return 0.0
    max_magnitude = float(np.max(magnitude))
    if max_magnitude <= 0.0:
        return 0.0
    histogram, _ = np.histogram(magnitude, bins=ENTROPY_BINS, range=(0, max_magnitude))
    total = np.sum(histogram)
    if total == 0:
        return 0.0
    probability = histogram.astype(np.float64) / total
    probability = probability[probability > 0]
    return float(-np.sum(probability * np.log2(probability)))


def compute_optical_flow_features(
    previous_gray: Optional[np.ndarray],
    current_gray: np.ndarray,
    previous_flow: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Compute all 6 fused optical-flow features matching optical_flow_umn.py."""
    if previous_gray is None:
        return None, {
            "mean_magnitude": 0.0,
            "motion_ratio": 0.0,
            "mean_acceleration": 0.0,
            "mean_divergence": 0.0,
            "scene_change": 0.0,
            "motion_entropy": 0.0,
            "spatial_coverage": 0.0,
            "active_region_fraction": 0.0,
            "direction_consistency": 0.0,
        }

    current_flow = calculate_farneback_flow(previous_gray, current_gray)
    fx = current_flow[..., 0]
    fy = current_flow[..., 1]
    magnitude, angle = cv2.cartToPolar(fx, fy, angleInDegrees=False)

    mean_magnitude = float(np.mean(magnitude))
    motion_ratio = float(np.mean(magnitude > MOTION_THRESHOLD))
    acceleration = calculate_acceleration(previous_flow, current_flow)
    divergence = calculate_divergence(current_flow)
    scene_change = calculate_scene_change(previous_gray, current_gray)
    entropy = calculate_motion_entropy(current_flow)

    # Lightweight spatial diagnostic indicators (4x4 grid + circular direction coherence).
    # Computed strictly as diagnostics; not fed to the 8-feature LSTM.
    h, w = magnitude.shape
    grid_h = max(1, h // 4)
    grid_w = max(1, w // 4)
    trimmed_mag = magnitude[: grid_h * 4, : grid_w * 4]
    cells = trimmed_mag.reshape(4, grid_h, 4, grid_w)
    cell_means = cells.mean(axis=(1, 3))
    cell_active = (cells > MOTION_THRESHOLD).mean(axis=(1, 3))
    spatial_coverage = float(np.mean(cell_means > 0.25))
    active_region_fraction = float(np.mean(cell_active > 0.02))

    active_mask = magnitude > 0.5
    if np.any(active_mask):
        active_angles = angle[active_mask]
        mean_cos = float(np.mean(np.cos(active_angles)))
        mean_sin = float(np.mean(np.sin(active_angles)))
        direction_consistency = float(np.hypot(mean_cos, mean_sin))
    else:
        direction_consistency = 0.0

    return current_flow, {
        "mean_magnitude": mean_magnitude,
        "motion_ratio": motion_ratio,
        "mean_acceleration": acceleration,
        "mean_divergence": divergence,
        "scene_change": scene_change,
        "motion_entropy": entropy,
        "spatial_coverage": spatial_coverage,
        "active_region_fraction": active_region_fraction,
        "direction_consistency": direction_consistency,
    }
