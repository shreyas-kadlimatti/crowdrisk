"""Model architectures, checkpoint loading, and device selection for CrowdRisk AI."""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from crowdrisk.features import FEATURE_COLUMNS

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def _make_layers(cfg, in_channels=3, batch_norm=False, dilation_rate=1):
    layers = []
    for value in cfg:
        if value == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv = nn.Conv2d(
                in_channels,
                value,
                kernel_size=3,
                padding=dilation_rate,
                dilation=dilation_rate,
            )
            layers.append(conv)
            if batch_norm:
                layers.append(nn.BatchNorm2d(value))
            layers.append(nn.ReLU(inplace=True))
            in_channels = value
    return nn.Sequential(*layers)


class CSRNetB(nn.Module):
    """Exact CSRNet architecture used by Part A and Part B checkpoints."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.frontend = _make_layers(
            [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
        )
        self.backend = _make_layers(
            [512, 512, 512, 256, 128, 64],
            in_channels=512,
            dilation_rate=2,
        )
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.backend(self.frontend(x)))


class RiskLSTM(nn.Module):
    """Exact 1-layer LSTM + 2-layer MLP head used in training and evaluation."""

    def __init__(
        self,
        input_size: int = 8,
        hidden_size: int = 32,
        dropout: float = 0.20,
        dense_units: int = 16,
        dense_dropout: float = 0.10,
        num_classes: int = 2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, dense_units)
        self.relu = nn.ReLU()
        self.fc_dropout = nn.Dropout(dense_dropout)
        self.fc2 = nn.Linear(dense_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_output, _ = self.lstm(x)
        last_output = lstm_output[:, -1, :]
        x = self.dropout(last_output)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc_dropout(x)
        return self.fc2(x)


@dataclass
class ModelBundle:
    """Loaded models, scaler, device, and UMN sequence boundary metadata."""

    device: torch.device
    device_label: str
    lstm_device: torch.device
    lstm_device_label: str
    csrnet_variant: str
    csrnet: CSRNetB
    lstm: RiskLSTM
    scaler: object
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    csrnet_checkpoint_path: Path
    lstm_checkpoint_path: Path
    scaler_path: Path
    lstm_epoch: Optional[int]
    lstm_val_f1: Optional[float]
    umn_sequence_starts: Dict[int, int]
    umn_sequence_ranges: Dict[int, tuple[int, int, str]]


def select_device() -> tuple[torch.device, str]:
    """Select CUDA, Apple Silicon MPS, or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda"), f"CUDA ({torch.cuda.get_device_name(0)})"
    if torch.backends.mps.is_available():
        return torch.device("mps"), "Apple Silicon MPS"
    return torch.device("cpu"), "CPU"


def _extract_state_dict(checkpoint: object) -> dict:
    if isinstance(checkpoint, dict):
        if "ema_state_dict" in checkpoint:
            state = checkpoint["ema_state_dict"]
        elif "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state = checkpoint["model"]
        else:
            state = checkpoint
    else:
        state = checkpoint

    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a valid state dictionary.")

    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state.items()
    }


def _load_umn_sequences(project_root: Path) -> tuple[Dict[int, int], Dict[int, tuple[int, int, str]]]:
    seq_csv = project_root / "outputs" / "umn_risk" / "labels" / "umn_sequence_info.csv"
    starts: Dict[int, int] = {}
    ranges: Dict[int, tuple[int, int, str]] = {}
    if not seq_csv.is_file():
        return starts, ranges

    df = pd.read_csv(seq_csv)
    for _, row in df.iterrows():
        seq_id = int(row["sequence_id"])
        start_f = int(row["start_frame"])
        end_f = int(row["end_frame"])
        scene = str(row["scene"])
        starts[start_f] = seq_id
        ranges[seq_id] = (start_f, end_f, scene)
    return starts, ranges


def load_model_bundle(
    project_root: Optional[Path] = None,
    csrnet_variant: str = "partA",
) -> ModelBundle:
    """Load matched CSRNet + StandardScaler + RiskLSTM bundle once.

    - partA (default): best_csrnet_A_mae.pth + scaler_A.pkl + best_lstm_model.pth
    - partB (matched): best_csrnet_b_mae.pth + scaler_B.pkl + best_lstm_model_partB.pth
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]

    variant_norm = csrnet_variant.strip().lower()
    if variant_norm in ("partb", "b", "csrnet-b", "csrnet_b"):
        csrnet_variant_label = "partB"
        csrnet_path = root / "checkpoints" / "partB" / "best_csrnet_b_mae.pth"
        lstm_path = root / "outputs" / "umn_risk" / "lstm_partB" / "best_lstm_model_partB.pth"
        scaler_path = root / "outputs" / "umn_risk" / "normalized" / "scaler_B.pkl"
    elif variant_norm in ("parta", "a", "csrnet-a", "csrnet_a"):
        csrnet_variant_label = "partA"
        csrnet_path = root / "checkpoints" / "partA" / "best_csrnet_A_mae.pth"
        lstm_path = root / "outputs" / "umn_risk" / "lstm" / "best_lstm_model.pth"
        scaler_path = root / "outputs" / "umn_risk" / "normalized" / "scaler_A.pkl"
    else:
        raise ValueError(f"Unsupported CSRNet variant: {csrnet_variant}")

    for p, desc in [
        (csrnet_path, f"CSRNet ({csrnet_variant_label}) checkpoint"),
        (lstm_path, "Trained LSTM checkpoint"),
        (scaler_path, "Fitted StandardScaler"),
    ]:
        if not p.is_file():
            raise FileNotFoundError(f"{desc} not found at: {p}")

    device, device_label = select_device()

    # Load CSRNet onto selected accelerator (MPS/CUDA/CPU)
    csrnet = CSRNetB(pretrained=False)
    csrnet_ckpt = torch.load(csrnet_path, map_location=device, weights_only=False)
    csrnet.load_state_dict(_extract_state_dict(csrnet_ckpt))
    csrnet.to(device)
    csrnet.eval()

    # Keep tiny 1-layer RiskLSTM (1x16x8) on CPU: 6x faster (0.20ms vs 1.26ms MPS) with <3e-7 diff
    lstm_device = torch.device("cpu")
    lstm_device_label = "CPU (low-latency tiny tensor)"
    lstm = RiskLSTM(
        input_size=8,
        hidden_size=32,
        dropout=0.20,
        dense_units=16,
        dense_dropout=0.10,
        num_classes=2,
    )
    lstm_ckpt = torch.load(lstm_path, map_location=lstm_device, weights_only=False)
    lstm_epoch = int(lstm_ckpt["epoch"]) if isinstance(lstm_ckpt, dict) and "epoch" in lstm_ckpt else None
    lstm_val_f1 = (
        float(lstm_ckpt["best_val_f1"])
        if isinstance(lstm_ckpt, dict) and "best_val_f1" in lstm_ckpt
        else None
    )
    lstm.load_state_dict(_extract_state_dict(lstm_ckpt))
    lstm.to(lstm_device)
    lstm.eval()

    # Load StandardScaler
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    if getattr(scaler, "n_features_in_", None) != 8:
        raise ValueError(
            f"Expected scaler with 8 features, got {getattr(scaler, 'n_features_in_', None)}."
        )
    if hasattr(scaler, "feature_names_in_"):
        names = list(scaler.feature_names_in_)
        if names != FEATURE_COLUMNS:
            raise ValueError(
                f"Scaler feature order mismatch: expected {FEATURE_COLUMNS}, got {names}."
            )

    scaler_mean = np.asarray(scaler.mean_, dtype=np.float64)
    scaler_scale = np.asarray(scaler.scale_, dtype=np.float64)
    umn_starts, umn_ranges = _load_umn_sequences(root)

    return ModelBundle(
        device=device,
        device_label=device_label,
        lstm_device=lstm_device,
        lstm_device_label=lstm_device_label,
        csrnet_variant=csrnet_variant_label,
        csrnet=csrnet,
        lstm=lstm,
        scaler=scaler,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        csrnet_checkpoint_path=csrnet_path,
        lstm_checkpoint_path=lstm_path,
        scaler_path=scaler_path,
        lstm_epoch=lstm_epoch,
        lstm_val_f1=lstm_val_f1,
        umn_sequence_starts=umn_starts,
        umn_sequence_ranges=umn_ranges,
    )
