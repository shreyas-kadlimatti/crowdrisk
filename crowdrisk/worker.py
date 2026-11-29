"""Thread-safe background video/webcam worker and session state manager."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Deque, List, Optional

import cv2
import numpy as np

from crowdrisk.inference import CrowdRiskEngine, FrameResult
from crowdrisk.models import ModelBundle

HISTORY_MAXLEN = 360
ALERT_MAXLEN = 100


@dataclass
class SessionSnapshot:
    """Thread-safe immutable snapshot read by UI consumers."""

    state: str  # "IDLE", "RUNNING", "STOPPED", "COMPLETED", "ERROR"
    source_mode: Optional[str]
    source_label: Optional[str]
    frame_seq: int
    latest_frame_rgb: Optional[np.ndarray]
    latest_frame_jpeg: Optional[bytes]
    latest_result: Optional[FrameResult]
    total_frames: Optional[int]
    source_fps: Optional[float]
    source_resolution: Optional[tuple[int, int]]
    history: List[dict]
    alerts: List[dict]
    error_message: Optional[str]
    use_umn_boundaries: bool
    target_fps: Optional[float]
    frame_stride: int
    max_inference_width: Optional[int]
    csrnet_interval: int
    performance_mode: str
    threshold: float
    alert_mode: str
    confirm_duration_sec: float


class InferenceSession:
    """Manages a single background inference worker, OpenCV capture, and temp file cleanup."""

    def __init__(self, bundle: ModelBundle, compute_rgb: bool = True):
        self.bundle = bundle
        self.compute_rgb = bool(compute_rgb)
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._temp_file_path: Optional[str] = None
        self._staged_upload_path: Optional[str] = None
        self._staged_upload_name: Optional[str] = None

        self._state: str = "IDLE"
        self._source_mode: Optional[str] = None
        self._source_label: Optional[str] = None
        self._threshold: float = 0.50
        self._alert_mode: str = "raw"
        self._confirm_duration_sec: float = 0.75
        self._target_fps: Optional[float] = None
        self._frame_stride: int = 1
        self._max_inference_width: Optional[int] = 320
        self._csrnet_interval: int = 1
        self._performance_mode: str = "original"
        self._use_umn_boundaries: bool = False
        self._total_frames: Optional[int] = None
        self._source_fps: Optional[float] = None
        self._source_resolution: Optional[tuple[int, int]] = None
        self._error_message: Optional[str] = None

        self._frame_seq: int = 0
        self._latest_result: Optional[FrameResult] = None
        self._history: Deque[dict] = deque(maxlen=HISTORY_MAXLEN)
        self._alerts: List[dict] = []
        self._prev_status: Optional[str] = None
        self._engine: Optional[CrowdRiskEngine] = None

    def set_threshold(self, threshold: float) -> None:
        with self._lock:
            self._threshold = float(threshold)
            if self._engine is not None:
                self._engine.set_threshold(self._threshold)

    def set_alert_controls(
        self,
        alert_mode: Optional[str] = None,
        confirm_duration_sec: Optional[float] = None,
    ) -> None:
        with self._lock:
            if alert_mode in ("raw", "confirmed"):
                self._alert_mode = alert_mode
            if confirm_duration_sec is not None:
                self._confirm_duration_sec = max(0.0, float(confirm_duration_sec))
            if self._engine is not None:
                self._engine.set_alert_controls(
                    alert_mode=self._alert_mode,
                    confirm_duration_sec=self._confirm_duration_sec,
                )

    def set_fps_controls(
        self,
        target_fps: Optional[float],
        frame_stride: int = 1,
        max_inference_width: Optional[int] = None,
        csrnet_interval: int = 1,
        performance_mode: Optional[str] = None,
    ) -> None:
        with self._lock:
            self._target_fps = float(target_fps) if target_fps and target_fps > 0 else None
            self._frame_stride = max(1, int(frame_stride))
            self._max_inference_width = max_inference_width
            self._csrnet_interval = max(1, int(csrnet_interval))
            if performance_mode is not None:
                self._performance_mode = performance_mode
            if self._engine is not None:
                self._engine.set_max_inference_width(max_inference_width)
                self._engine.set_csrnet_interval(self._csrnet_interval)

    def set_staged_upload(self, path: str, filename: str) -> None:
        """Stage a newly uploaded video file and clean up any older staged file."""
        with self._lock:
            old = self._staged_upload_path
            self._staged_upload_path = path
            self._staged_upload_name = filename
            if old and old != path and old != self._temp_file_path and os.path.exists(old):
                try:
                    os.remove(old)
                except OSError:
                    pass

    def get_staged_upload(self) -> tuple[Optional[str], Optional[str]]:
        with self._lock:
            return self._staged_upload_path, self._staged_upload_name

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive() and self._state == "RUNNING"

    def stop(self) -> None:
        """Signal the worker thread to stop, wait for it to finish, and clean temp files."""
        self._stop_event.set()
        with self._lock:
            self._frame_cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=5.0)
        with self._lock:
            self._thread = None
            if self._engine is not None:
                self._engine.close()
            if self._state == "RUNNING":
                self._state = "STOPPED"
            self._cleanup_temp_locked()
            self._frame_cond.notify_all()

    def reset(self, clear_staged_upload: bool = True) -> None:
        """Stop any running worker and clear all metrics, charts, and alert history."""
        self.stop()
        with self._lock:
            self._state = "IDLE"
            self._source_mode = None
            self._source_label = None
            self._total_frames = None
            self._source_fps = None
            self._source_resolution = None
            self._error_message = None
            self._frame_seq += 1
            self._latest_result = None
            self._history.clear()
            self._alerts.clear()
            self._prev_status = None
            self._engine = None
            if clear_staged_upload and self._staged_upload_path:
                if os.path.exists(self._staged_upload_path):
                    try:
                        os.remove(self._staged_upload_path)
                    except OSError:
                        pass
                self._staged_upload_path = None
                self._staged_upload_name = None
            self._frame_cond.notify_all()

    def _cleanup_temp_locked(self) -> None:
        path = self._temp_file_path
        self._temp_file_path = None
        if path and path != self._staged_upload_path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def wait_for_frame(
        self, last_seq: int, timeout: float = 0.5
    ) -> tuple[int, Optional[bytes], str]:
        """Block cleanly until a newer processed frame arrives or session stops."""
        with self._lock:
            if self._frame_seq == last_seq and self._state == "RUNNING":
                self._frame_cond.wait(timeout=timeout)
            jpeg = (
                self._latest_result.annotated_frame_jpeg
                if self._latest_result is not None
                else None
            )
            return self._frame_seq, jpeg, self._state

    def start_video(
        self,
        video_path: str,
        source_label: str,
        is_temp_file: bool,
        threshold: float,
        use_umn_boundaries: Optional[bool] = None,
        start_frame: int = 0,
        target_fps: Optional[float] = None,
        frame_stride: int = 1,
        max_inference_width: Optional[int] = 320,
        csrnet_interval: int = 1,
        performance_mode: str = "original",
        alert_mode: str = "raw",
        confirm_duration_sec: float = 0.75,
    ) -> None:
        """Start progressive inference on an uploaded or local video file."""
        self.stop()

        if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
            if is_temp_file and video_path and os.path.exists(video_path):
                try:
                    os.remove(video_path)
                except OSError:
                    pass
            with self._lock:
                self._state = "ERROR"
                self._error_message = "The uploaded video file is empty or could not be found."
                self._frame_cond.notify_all()
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            if is_temp_file and os.path.exists(video_path):
                try:
                    os.remove(video_path)
                except OSError:
                    pass
            with self._lock:
                self._state = "ERROR"
                self._error_message = (
                    "Could not open video file. It may be corrupted or in an unsupported codec."
                )
                self._frame_cond.notify_all()
            return

        raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        total_frames = raw_total if raw_total > 0 else None
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_fps = raw_fps if raw_fps > 0 else None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if use_umn_boundaries is None:
            umn_detected = (
                total_frames == 7739 and width == 320 and height == 240
            ) or ("crowd-activity-all" in source_label.lower())
        else:
            umn_detected = bool(use_umn_boundaries)

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        with self._lock:
            self._stop_event.clear()
            self._temp_file_path = video_path if is_temp_file else None
            self._state = "RUNNING"
            self._source_mode = "video"
            self._source_label = source_label
            self._threshold = float(threshold)
            self._alert_mode = alert_mode if alert_mode in ("raw", "confirmed") else "raw"
            self._confirm_duration_sec = max(0.0, float(confirm_duration_sec))
            self._target_fps = float(target_fps) if target_fps and target_fps > 0 else None
            self._frame_stride = max(1, int(frame_stride))
            self._max_inference_width = max_inference_width
            self._csrnet_interval = max(1, int(csrnet_interval))
            self._performance_mode = performance_mode
            self._use_umn_boundaries = umn_detected
            self._total_frames = total_frames
            self._source_fps = source_fps
            self._source_resolution = (width, height) if width > 0 and height > 0 else None
            self._error_message = None
            self._latest_result = None
            self._history.clear()
            self._alerts.clear()
            self._prev_status = None
            self._engine = CrowdRiskEngine(
                bundle=self.bundle,
                threshold=self._threshold,
                use_umn_boundaries=umn_detected,
                frame_offset=start_frame,
                max_inference_width=max_inference_width,
                csrnet_interval=self._csrnet_interval,
                compute_rgb=self.compute_rgb,
                alert_mode=self._alert_mode,
                confirm_duration_sec=self._confirm_duration_sec,
            )

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(cap, True, source_fps, start_frame),
                daemon=True,
                name="CrowdRisk-VideoWorker",
            )
            self._thread.start()
            self._frame_cond.notify_all()

    def start_webcam(
        self,
        camera_index: int,
        threshold: float,
        target_fps: Optional[float] = None,
        frame_stride: int = 1,
        max_inference_width: Optional[int] = 320,
        csrnet_interval: int = 1,
        performance_mode: str = "original",
        alert_mode: str = "raw",
        confirm_duration_sec: float = 0.75,
    ) -> None:
        """Start continuous live inference from a local OpenCV webcam."""
        self.stop()

        cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened():
            cap.release()
            with self._lock:
                self._state = "ERROR"
                self._source_mode = "webcam"
                self._source_label = f"Camera {camera_index}"
                self._error_message = (
                    f"Unable to open webcam at index {camera_index}. "
                    "Verify camera permissions, ensure no other app is locking the camera, "
                    "or try a different camera index."
                )
                self._frame_cond.notify_all()
            return

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_fps = raw_fps if raw_fps > 0 else None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        with self._lock:
            self._stop_event.clear()
            self._temp_file_path = None
            self._state = "RUNNING"
            self._source_mode = "webcam"
            self._source_label = f"Live Webcam (Index {camera_index})"
            self._threshold = float(threshold)
            self._alert_mode = alert_mode if alert_mode in ("raw", "confirmed") else "raw"
            self._confirm_duration_sec = max(0.0, float(confirm_duration_sec))
            self._target_fps = float(target_fps) if target_fps and target_fps > 0 else None
            self._frame_stride = max(1, int(frame_stride))
            self._max_inference_width = max_inference_width
            self._csrnet_interval = max(1, int(csrnet_interval))
            self._performance_mode = performance_mode
            self._use_umn_boundaries = False
            self._total_frames = None
            self._source_fps = source_fps
            self._source_resolution = (width, height) if width > 0 and height > 0 else None
            self._error_message = None
            self._latest_result = None
            self._history.clear()
            self._alerts.clear()
            self._prev_status = None
            self._engine = CrowdRiskEngine(
                bundle=self.bundle,
                threshold=self._threshold,
                use_umn_boundaries=False,
                frame_offset=0,
                max_inference_width=max_inference_width,
                csrnet_interval=self._csrnet_interval,
                compute_rgb=self.compute_rgb,
                alert_mode=self._alert_mode,
                confirm_duration_sec=self._confirm_duration_sec,
            )

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(cap, False, None, 0),
                daemon=True,
                name="CrowdRisk-WebcamWorker",
            )
            self._thread.start()
            self._frame_cond.notify_all()

    def _run_loop(
        self,
        cap: cv2.VideoCapture,
        is_video_file: bool,
        source_fps: Optional[float],
        start_frame: int = 0,
    ) -> None:
        failed_reads = 0
        processed_any = False
        raw_frame_idx = start_frame

        try:
            while not self._stop_event.is_set():
                iter_start = time.perf_counter()

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    if is_video_file:
                        with self._lock:
                            if not processed_any:
                                self._state = "ERROR"
                                self._error_message = (
                                    "Video opened, but no readable frames were decoded."
                                )
                            elif self._stop_event.is_set():
                                self._state = "STOPPED"
                            else:
                                self._state = "COMPLETED"
                            self._frame_cond.notify_all()
                        break
                    else:
                        failed_reads += 1
                        if failed_reads >= 25:
                            with self._lock:
                                self._state = "ERROR"
                                self._error_message = (
                                    "Webcam stopped providing frames (disconnected or permission revoked)."
                                )
                                self._frame_cond.notify_all()
                            break
                        time.sleep(0.04)
                        continue

                failed_reads = 0
                processed_any = True
                current_source_frame = raw_frame_idx
                raw_frame_idx += 1

                engine = self._engine
                if engine is None:
                    break

                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if is_video_file:
                    if pos_msec > 0:
                        video_ts = pos_msec / 1000.0
                    elif source_fps and source_fps > 0:
                        video_ts = current_source_frame / source_fps
                    else:
                        video_ts = None
                else:
                    if engine._start_time is None:
                        video_ts = 0.0
                    else:
                        video_ts = float(time.perf_counter() - engine._start_time)

                result = engine.process_frame(
                    frame,
                    video_timestamp_sec=video_ts,
                    source_frame_index=current_source_frame,
                )

                with self._lock:
                    target_fps = self._target_fps
                    stride = self._frame_stride
                    self._latest_result = result
                    self._frame_seq += 1
                    self._history.append(
                        {
                            "frame": result.frame_index,
                            "time_s": round(
                                result.video_timestamp_sec
                                if result.video_timestamp_sec is not None
                                else result.elapsed_sec,
                                2,
                            ),
                            "crowd_count": round(result.crowd_count, 2),
                            "risk_score": (
                                round(result.risk_score * 100.0, 2)
                                if result.risk_score is not None
                                else None
                            ),
                            "motion_magnitude": round(result.mean_magnitude, 4),
                        }
                    )

                    if result.status == "RISK" and self._prev_status != "RISK":
                        self._alerts.insert(
                            0,
                            {
                                "alert_time": datetime.now().strftime("%H:%M:%S"),
                                "frame": result.frame_index,
                                "video_time_s": (
                                    f"{result.video_timestamp_sec:.1f}s"
                                    if result.video_timestamp_sec is not None
                                    else f"{result.elapsed_sec:.1f}s"
                                ),
                                "risk_score_pct": round((result.risk_score or 0.0) * 100.0, 1),
                                "crowd_count": round(result.crowd_count, 1),
                                "motion_magnitude": round(result.mean_magnitude, 3),
                            },
                        )
                        if len(self._alerts) > ALERT_MAXLEN:
                            self._alerts.pop()

                    self._prev_status = result.status
                    self._frame_cond.notify_all()

                if is_video_file and stride > 1 and not self._stop_event.is_set():
                    for _ in range(stride - 1):
                        if self._stop_event.is_set():
                            break
                        if not cap.grab():
                            break
                        raw_frame_idx += 1

                if target_fps is not None and target_fps > 0 and not self._stop_event.is_set():
                    target_dt = 1.0 / target_fps
                    spent = time.perf_counter() - iter_start
                    remaining = target_dt - spent
                    if remaining > 0:
                        self._stop_event.wait(timeout=remaining)

        except Exception as exc:
            with self._lock:
                self._state = "ERROR"
                self._error_message = f"Inference error: {exc}"
                self._frame_cond.notify_all()
        finally:
            try:
                cap.release()
            except Exception:
                pass
            with self._lock:
                if self._engine is not None:
                    self._engine.close()
                if self._stop_event.is_set() and self._state == "RUNNING":
                    self._state = "STOPPED"
                self._cleanup_temp_locked()
                self._frame_cond.notify_all()

    def snapshot(self, include_history: bool = True) -> SessionSnapshot:
        """Return a consistent snapshot for UI rendering."""
        with self._lock:
            latest = self._latest_result
            return SessionSnapshot(
                state=self._state,
                source_mode=self._source_mode,
                source_label=self._source_label,
                frame_seq=self._frame_seq,
                latest_frame_rgb=latest.annotated_frame_rgb if latest is not None else None,
                latest_frame_jpeg=latest.annotated_frame_jpeg if latest is not None else None,
                latest_result=latest,
                total_frames=self._total_frames,
                source_fps=self._source_fps,
                source_resolution=self._source_resolution,
                history=list(self._history) if include_history else [],
                alerts=list(self._alerts) if include_history else [],
                error_message=self._error_message,
                use_umn_boundaries=self._use_umn_boundaries,
                target_fps=self._target_fps,
                frame_stride=self._frame_stride,
                max_inference_width=self._max_inference_width,
                csrnet_interval=self._csrnet_interval,
                performance_mode=self._performance_mode,
                threshold=self._threshold,
                alert_mode=self._alert_mode,
                confirm_duration_sec=self._confirm_duration_sec,
            )
