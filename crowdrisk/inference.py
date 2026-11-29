"""Stateful unified CrowdRisk inference engine."""

from __future__ import annotations

import concurrent.futures
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import cv2
import numpy as np
import torch

from crowdrisk.alert_policy import AlertConfirmationPolicy
from crowdrisk.annotator import annotate_frame_with_jpeg
from crowdrisk.features import compute_optical_flow_features
from crowdrisk.models import ModelBundle

WINDOW_SIZE = 16
WINDOW_STRIDE = 4


@dataclass
class FrameResult:
    """Inference output and metrics for a single processed frame."""

    frame_index: int
    video_timestamp_sec: Optional[float]
    crowd_count: float
    delta_count: float
    mean_magnitude: float
    motion_ratio: float
    mean_acceleration: float
    mean_divergence: float
    scene_change: float
    motion_entropy: float
    spatial_coverage: float
    active_region_fraction: float
    direction_consistency: float
    relative_motion_spike: float
    status: str  # Effective displayed alert status ("INITIALIZING", "NORMAL", "MONITORING", "RISK")
    raw_status: str  # Raw LSTM status ("INITIALIZING", "NORMAL", "RISK")
    confirmed_status: str  # Temporal confirmation state ("INITIALIZING", "NORMAL", "MONITORING", "RISK")
    risk_score: Optional[float]  # Raw LSTM softmax score; None while INITIALIZING
    is_new_lstm_eval: bool
    buffer_len: int
    window_size: int
    processing_fps: float
    elapsed_sec: float
    sequence_id: Optional[int]
    inference_resolution: tuple[int, int]
    annotated_frame_rgb: Optional[np.ndarray]
    annotated_frame_jpeg: bytes


class CrowdRiskEngine:
    """Processes consecutive OpenCV BGR frames through CSRNet + Optical Flow + LSTM."""

    def __init__(
        self,
        bundle: ModelBundle,
        threshold: float = 0.50,
        use_umn_boundaries: bool = False,
        frame_offset: int = 0,
        max_inference_width: Optional[int] = None,
        csrnet_interval: int = 1,
        compute_rgb: bool = True,
        alert_mode: str = "raw",
        confirm_duration_sec: float = 0.75,
        exit_threshold: float = 0.45,
        recovery_duration_sec: float = 1.00,
    ):
        self.bundle = bundle
        self.threshold = float(threshold)
        self.use_umn_boundaries = bool(use_umn_boundaries)
        self.frame_offset = int(frame_offset)
        self.max_inference_width = max_inference_width
        self.csrnet_interval = max(1, int(csrnet_interval))
        self.compute_rgb = bool(compute_rgb)
        self.alert_mode = alert_mode if alert_mode in ("raw", "confirmed") else "raw"

        self.confirmation_policy = AlertConfirmationPolicy(
            entry_threshold=self.threshold,
            exit_threshold=exit_threshold,
            confirm_duration_sec=confirm_duration_sec,
            recovery_duration_sec=recovery_duration_sec,
        )

        self._norm_mean = torch.tensor(
            [0.485, 0.456, 0.406], device=bundle.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._norm_std = torch.tensor(
            [0.229, 0.224, 0.225], device=bundle.device, dtype=torch.float32
        ).view(1, 3, 1, 1)

        self._previous_count: Optional[float] = None
        self._previous_gray: Optional[np.ndarray] = None
        self._previous_flow: Optional[np.ndarray] = None
        self._buffer: Deque[np.ndarray] = deque(maxlen=WINDOW_SIZE)
        self._mag_history: Deque[float] = deque(maxlen=30)
        self._frames_since_eval: int = 0
        self._frames_since_csrnet: int = 0
        self._latest_risk_score: Optional[float] = None
        self._frame_index: int = 0
        self._current_sequence_id: Optional[int] = None
        self._start_time: Optional[float] = None
        self._timestamps: Deque[float] = deque(maxlen=15)
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="CR-Infer")
        )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def reset(self, frame_offset: int = 0) -> None:
        """Reset all temporal buffers and previous-frame optical flow/count state."""
        self.frame_offset = int(frame_offset)
        self._reset_segment_state()
        self._frame_index = 0
        self._current_sequence_id = None
        self._start_time = None
        self._timestamps.clear()

    def _reset_segment_state(self) -> None:
        self._previous_count = None
        self._previous_gray = None
        self._previous_flow = None
        self._buffer.clear()
        self._mag_history.clear()
        self._frames_since_eval = 0
        self._frames_since_csrnet = 0
        self._latest_risk_score = None
        self.confirmation_policy.reset()

    def set_threshold(self, threshold: float) -> None:
        self.threshold = float(threshold)
        self.confirmation_policy.configure(entry_threshold=self.threshold)

    def set_alert_controls(
        self,
        alert_mode: Optional[str] = None,
        confirm_duration_sec: Optional[float] = None,
        exit_threshold: Optional[float] = None,
        recovery_duration_sec: Optional[float] = None,
    ) -> None:
        if alert_mode in ("raw", "confirmed"):
            self.alert_mode = alert_mode
        self.confirmation_policy.configure(
            entry_threshold=self.threshold,
            exit_threshold=exit_threshold,
            confirm_duration_sec=confirm_duration_sec,
            recovery_duration_sec=recovery_duration_sec,
        )

    def set_max_inference_width(self, max_width: Optional[int]) -> None:
        self.max_inference_width = max_width

    def set_csrnet_interval(self, interval: int) -> None:
        self.csrnet_interval = max(1, int(interval))

    def _prepare_inference_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        max_w = self.max_inference_width
        if max_w is None or max_w <= 0:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        if w <= max_w:
            return frame_bgr
        scale = max_w / float(w)
        new_h = max(16, int(round(h * scale)))
        return cv2.resize(frame_bgr, (max_w, new_h), interpolation=cv2.INTER_AREA)

    def _run_csrnet_count(self, infer_bgr: np.ndarray) -> float:
        rgb = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
        tensor_in = (
            torch.from_numpy(rgb)
            .to(self.bundle.device, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .div_(255.0)
            .sub_(self._norm_mean)
            .div_(self._norm_std)
        )
        with torch.inference_mode():
            density_out = self.bundle.csrnet(tensor_in)
            if isinstance(density_out, (tuple, list)):
                density_out = density_out[0]
            return float(density_out.squeeze().detach().cpu().sum().item())

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        video_timestamp_sec: Optional[float] = None,
        source_frame_index: Optional[int] = None,
    ) -> FrameResult:
        """Run genuine inference on one unannotated BGR frame and return annotated output."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Received empty video frame.")

        now = time.perf_counter()
        if self._start_time is None:
            self._start_time = now

        global_frame_idx = (
            int(source_frame_index)
            if source_frame_index is not None
            else (self.frame_offset + self._frame_index)
        )

        # Respect UMN sequence boundaries when replaying concatenated Crowd-Activity-All.avi
        if self.use_umn_boundaries and self.bundle.umn_sequence_ranges:
            for seq_id, (s_f, e_f, _) in self.bundle.umn_sequence_ranges.items():
                if s_f <= global_frame_idx <= e_f:
                    if self._current_sequence_id is not None and self._current_sequence_id != seq_id:
                        self._reset_segment_state()
                    self._current_sequence_id = seq_id
                    break

        infer_bgr = self._prepare_inference_frame(frame_bgr)
        infer_h, infer_w = infer_bgr.shape[:2]

        gray = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2GRAY)
        if self._previous_gray is not None and self._previous_gray.shape != gray.shape:
            self._previous_gray = None
            self._previous_flow = None

        run_csrnet = (
            self._previous_count is None
            or self.csrnet_interval <= 1
            or self._frames_since_csrnet >= self.csrnet_interval
        )

        # Execute CSRNet (MPS/GPU) and Farneback Optical Flow + SSIM (CPU) concurrently when possible
        if run_csrnet and self._executor is not None and self._previous_gray is not None:
            csr_future = self._executor.submit(self._run_csrnet_count, infer_bgr)
            flow_future = self._executor.submit(
                compute_optical_flow_features,
                self._previous_gray,
                gray,
                self._previous_flow,
            )
            crowd_count = csr_future.result()
            current_flow, flow_feats = flow_future.result()
        else:
            if run_csrnet:
                crowd_count = self._run_csrnet_count(infer_bgr)
            else:
                crowd_count = float(self._previous_count)
            current_flow, flow_feats = compute_optical_flow_features(
                self._previous_gray,
                gray,
                self._previous_flow,
            )

        if run_csrnet:
            delta_count = (
                0.0 if self._previous_count is None else float(crowd_count - self._previous_count)
            )
            self._previous_count = crowd_count
            self._frames_since_csrnet = 1
        else:
            delta_count = 0.0
            self._frames_since_csrnet += 1

        self._previous_gray = gray
        if current_flow is not None:
            self._previous_flow = current_flow

        mean_mag = flow_feats["mean_magnitude"]
        if len(self._mag_history) >= 5:
            baseline_mag = max(1e-3, float(np.median(self._mag_history)))
            relative_motion_spike = float(mean_mag / baseline_mag)
        else:
            relative_motion_spike = 1.0
        self._mag_history.append(mean_mag)

        # Exact 8-feature fusion vector in verified order
        raw_features = np.array(
            [
                crowd_count,
                delta_count,
                mean_mag,
                flow_feats["motion_ratio"],
                flow_feats["mean_acceleration"],
                flow_feats["mean_divergence"],
                flow_feats["scene_change"],
                flow_feats["motion_entropy"],
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(raw_features)):
            raise ValueError(f"Non-finite feature values computed: {raw_features.tolist()}")

        # Apply training-fitted StandardScaler parameters directly (identical to scaler.transform)
        normalized_vec = (
            (raw_features - self.bundle.scaler_mean) / self.bundle.scaler_scale
        ).astype(np.float32)

        # Append to rolling 16-frame buffer
        self._buffer.append(normalized_vec)
        buffer_len = len(self._buffer)

        # LSTM temporal evaluation every 4 eligible frames once buffer has 16 frames
        is_new_lstm_eval = False
        if buffer_len < WINDOW_SIZE:
            raw_status = "INITIALIZING"
            self._latest_risk_score = None
            self._frames_since_eval = 0
        else:
            should_eval = self._latest_risk_score is None or self._frames_since_eval >= WINDOW_STRIDE
            if should_eval:
                window_np = np.asarray(self._buffer, dtype=np.float32)
                window_tensor = torch.from_numpy(window_np).unsqueeze(0).to(self.bundle.lstm_device)
                with torch.inference_mode():
                    logits = self.bundle.lstm(window_tensor)
                    probs = torch.softmax(logits, dim=1)
                    self._latest_risk_score = float(probs[0, 1].item())
                self._frames_since_eval = 0
                is_new_lstm_eval = True
            else:
                self._frames_since_eval += 1

            raw_status = "RISK" if self._latest_risk_score >= self.threshold else "NORMAL"

        frame_done_time = time.perf_counter()
        self._timestamps.append(frame_done_time)
        if len(self._timestamps) >= 2:
            dt = self._timestamps[-1] - self._timestamps[0]
            processing_fps = (len(self._timestamps) - 1) / dt if dt > 0 else 0.0
        else:
            dt_single = frame_done_time - now
            processing_fps = 1.0 / dt_single if dt_single > 0 else 0.0

        elapsed_sec = frame_done_time - self._start_time
        policy_ts = video_timestamp_sec if video_timestamp_sec is not None else elapsed_sec

        conf_snap = self.confirmation_policy.update(
            raw_risk_score=self._latest_risk_score,
            timestamp_sec=policy_ts,
            is_new_eval=is_new_lstm_eval,
        )
        confirmed_status = conf_snap.status
        effective_status = confirmed_status if self.alert_mode == "confirmed" else raw_status

        # Annotate display copy only (never mutates input frame_bgr)
        annotated_rgb, annotated_jpeg = annotate_frame_with_jpeg(
            frame_bgr=frame_bgr,
            crowd_count=crowd_count,
            status=effective_status,
            risk_score=self._latest_risk_score,
            processing_fps=processing_fps,
            buffer_len=buffer_len,
            window_size=WINDOW_SIZE,
            compute_rgb=self.compute_rgb,
            raw_status=raw_status if self.alert_mode == "confirmed" else None,
        )

        result = FrameResult(
            frame_index=global_frame_idx,
            video_timestamp_sec=video_timestamp_sec,
            crowd_count=crowd_count,
            delta_count=delta_count,
            mean_magnitude=mean_mag,
            motion_ratio=flow_feats["motion_ratio"],
            mean_acceleration=flow_feats["mean_acceleration"],
            mean_divergence=flow_feats["mean_divergence"],
            scene_change=flow_feats["scene_change"],
            motion_entropy=flow_feats["motion_entropy"],
            spatial_coverage=flow_feats["spatial_coverage"],
            active_region_fraction=flow_feats["active_region_fraction"],
            direction_consistency=flow_feats["direction_consistency"],
            relative_motion_spike=relative_motion_spike,
            status=effective_status,
            raw_status=raw_status,
            confirmed_status=confirmed_status,
            risk_score=self._latest_risk_score,
            is_new_lstm_eval=is_new_lstm_eval,
            buffer_len=buffer_len,
            window_size=WINDOW_SIZE,
            processing_fps=processing_fps,
            elapsed_sec=elapsed_sec,
            sequence_id=self._current_sequence_id,
            inference_resolution=(infer_w, infer_h),
            annotated_frame_rgb=annotated_rgb,
            annotated_frame_jpeg=annotated_jpeg,
        )

        self._frame_index += 1
        return result
