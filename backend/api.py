"""FastAPI routes and WebSocket endpoint for CrowdRisk AI."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Literal, Optional

import cv2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.streaming import DeliveryRateTracker, mjpeg_async_generator
from crowdrisk.models import ModelBundle
from crowdrisk.worker import InferenceSession

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov"}


class StartRequest(BaseModel):
    source_mode: Literal["upload", "bundled_umn", "webcam"]
    camera_index: int = Field(default=0, ge=0, le=10)
    umn_sequence_id: Optional[int] = Field(default=None, ge=1, le=11)
    use_umn_boundaries: Optional[bool] = None
    performance_mode: Literal["original", "fast_demo"] = "original"
    threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    target_fps: Optional[float] = Field(default=None, ge=1.0, le=60.0)
    frame_stride: int = Field(default=1, ge=1, le=10)
    max_inference_width: Optional[int] = Field(default=320, ge=160, le=1920)
    csrnet_interval: int = Field(default=1, ge=1, le=4)
    alert_mode: Literal["raw", "confirmed"] = "raw"
    confirm_duration_sec: float = Field(default=0.75, ge=0.0, le=5.0)


class SettingsRequest(BaseModel):
    performance_mode: Optional[Literal["original", "fast_demo"]] = None
    threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    target_fps: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    frame_stride: Optional[int] = Field(default=None, ge=1, le=10)
    max_inference_width: Optional[int] = Field(default=None, ge=0, le=1920)
    csrnet_interval: Optional[int] = Field(default=None, ge=1, le=4)
    alert_mode: Optional[Literal["raw", "confirmed"]] = None
    confirm_duration_sec: Optional[float] = Field(default=None, ge=0.0, le=5.0)


def _serialize_status(
    bundle: ModelBundle,
    session: InferenceSession,
    tracker: DeliveryRateTracker,
    include_history: bool = True,
) -> dict:
    snap = session.snapshot(include_history=include_history)
    res = snap.latest_result
    staged_path, staged_name = session.get_staged_upload()

    payload = {
        "state": snap.state,
        "source_mode": snap.source_mode,
        "source_label": snap.source_label,
        "staged_upload_name": staged_name if staged_path and os.path.exists(staged_path) else None,
        "frame_seq": snap.frame_seq,
        "frame_index": res.frame_index if res is not None else None,
        "crowd_count": round(res.crowd_count, 2) if res is not None else None,
        "delta_count": round(res.delta_count, 3) if res is not None else None,
        "status": res.status if res is not None else "STANDBY",
        "raw_status": res.raw_status if res is not None else "STANDBY",
        "confirmed_status": res.confirmed_status if res is not None else "STANDBY",
        "risk_score": round(res.risk_score, 6) if (res is not None and res.risk_score is not None) else None,
        "mean_magnitude": round(res.mean_magnitude, 4) if res is not None else None,
        "spatial_coverage": round(res.spatial_coverage, 3) if res is not None else None,
        "active_region_fraction": round(res.active_region_fraction, 3) if res is not None else None,
        "direction_consistency": round(res.direction_consistency, 3) if res is not None else None,
        "relative_motion_spike": round(res.relative_motion_spike, 2) if res is not None else None,
        "processing_fps": round(res.processing_fps, 2) if res is not None else 0.0,
        "delivery_fps": round(tracker.current_fps(), 2),
        "elapsed_sec": round(res.elapsed_sec, 2) if res is not None else 0.0,
        "video_timestamp_sec": (
            round(res.video_timestamp_sec, 2)
            if (res is not None and res.video_timestamp_sec is not None)
            else None
        ),
        "buffer_len": res.buffer_len if res is not None else 0,
        "window_size": res.window_size if res is not None else 16,
        "sequence_id": res.sequence_id if res is not None else None,
        "total_frames": snap.total_frames,
        "source_fps": round(snap.source_fps, 2) if snap.source_fps else None,
        "source_resolution": list(snap.source_resolution) if snap.source_resolution else None,
        "inference_resolution": list(res.inference_resolution) if res is not None else None,
        "use_umn_boundaries": snap.use_umn_boundaries,
        "performance_mode": snap.performance_mode,
        "threshold": snap.threshold,
        "alert_mode": snap.alert_mode,
        "confirm_duration_sec": snap.confirm_duration_sec,
        "target_fps": snap.target_fps,
        "frame_stride": snap.frame_stride,
        "max_inference_width": snap.max_inference_width,
        "csrnet_interval": snap.csrnet_interval,
        "error_message": snap.error_message,
        "alerts": snap.alerts,
        "device": bundle.device_label,
        "lstm_device": bundle.lstm_device_label,
        "csrnet_variant": bundle.csrnet_variant,
        "lstm_epoch": bundle.lstm_epoch,
    }
    if include_history:
        payload["history"] = snap.history
    return payload


def create_api_router(
    project_root: Path,
    bundle: ModelBundle,
    session: InferenceSession,
    tracker: DeliveryRateTracker,
) -> APIRouter:
    router = APIRouter()
    umn_video_path = project_root / "datasets" / "UMN" / "Crowd-Activity-All.avi"

    @router.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "models_loaded": True,
            "device": bundle.device_label,
            "lstm_device": bundle.lstm_device_label,
            "csrnet_variant": bundle.csrnet_variant,
            "csrnet_checkpoint": bundle.csrnet_checkpoint_path.name,
            "lstm_checkpoint": bundle.lstm_checkpoint_path.name,
            "scaler": bundle.scaler_path.name,
            "lstm_epoch": bundle.lstm_epoch,
            "bundled_umn_available": umn_video_path.is_file(),
        }

    @router.get("/api/status")
    def status() -> dict:
        sequences = [
            {
                "sequence_id": sid,
                "start_frame": sf,
                "end_frame": ef,
                "scene": scene,
            }
            for sid, (sf, ef, scene) in sorted(bundle.umn_sequence_ranges.items())
        ]
        data = _serialize_status(bundle, session, tracker, include_history=True)
        data["umn_sequences"] = sequences
        data["bundled_umn_available"] = umn_video_path.is_file()
        return data

    @router.post("/api/upload")
    async def upload_video(file: UploadFile = File(...)) -> dict:
        filename = file.filename or "uploaded_video.mp4"
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '{suffix}'. Allowed formats: MP4, AVI, MOV.",
            )

        # Stop any active inference before replacing the staged video source
        await asyncio.to_thread(session.stop)

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix, prefix="crowdrisk_api_"
            ) as tmp:
                tmp_path = tmp.name
                await asyncio.to_thread(shutil.copyfileobj, file.file, tmp)
        finally:
            await file.close()

        if not tmp_path or not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        def _probe_video(path: str) -> tuple[int, float, int, int]:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                cap.release()
                raise ValueError("Could not open video file (corrupted or unsupported codec).")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            ok, _ = cap.read()
            cap.release()
            if not ok:
                raise ValueError("Video opened, but no readable frames were decoded.")
            return total, fps, w, h

        try:
            total, fps, w, h = await asyncio.to_thread(_probe_video, tmp_path)
        except ValueError as exc:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        session.set_staged_upload(tmp_path, filename)
        return {
            "filename": filename,
            "size_bytes": os.path.getsize(tmp_path),
            "total_frames": total if total > 0 else None,
            "source_fps": round(fps, 2) if fps > 0 else None,
            "resolution": [w, h] if w > 0 and h > 0 else None,
        }

    @router.post("/api/start")
    async def start_inference(req: StartRequest) -> dict:
        if req.source_mode == "bundled_umn":
            if not umn_video_path.is_file():
                raise HTTPException(
                    status_code=404,
                    detail="Bundled UMN video not found at datasets/UMN/Crowd-Activity-All.avi.",
                )
            start_frame = 0
            if req.umn_sequence_id is not None and req.umn_sequence_id in bundle.umn_sequence_ranges:
                start_frame = bundle.umn_sequence_ranges[req.umn_sequence_id][0]
            await asyncio.to_thread(
                session.start_video,
                str(umn_video_path),
                umn_video_path.name,
                False,
                req.threshold,
                True if req.use_umn_boundaries is None else req.use_umn_boundaries,
                start_frame,
                req.target_fps,
                req.frame_stride,
                req.max_inference_width,
                req.csrnet_interval,
                req.performance_mode,
                req.alert_mode,
                req.confirm_duration_sec,
            )
        elif req.source_mode == "upload":
            staged_path, staged_name = session.get_staged_upload()
            if not staged_path or not os.path.exists(staged_path):
                raise HTTPException(
                    status_code=400,
                    detail="No uploaded video is staged. Upload an MP4, AVI, or MOV file first.",
                )
            await asyncio.to_thread(
                session.start_video,
                staged_path,
                staged_name or Path(staged_path).name,
                False,
                req.threshold,
                req.use_umn_boundaries,
                0,
                req.target_fps,
                req.frame_stride,
                req.max_inference_width,
                req.csrnet_interval,
                req.performance_mode,
                req.alert_mode,
                req.confirm_duration_sec,
            )
        else:
            await asyncio.to_thread(
                session.start_webcam,
                req.camera_index,
                req.threshold,
                req.target_fps,
                req.frame_stride,
                req.max_inference_width,
                req.csrnet_interval,
                req.performance_mode,
                req.alert_mode,
                req.confirm_duration_sec,
            )

        return _serialize_status(bundle, session, tracker, include_history=False)

    @router.post("/api/stop")
    async def stop_inference() -> dict:
        await asyncio.to_thread(session.stop)
        return _serialize_status(bundle, session, tracker, include_history=True)

    @router.post("/api/reset")
    async def reset_inference() -> dict:
        await asyncio.to_thread(session.reset, True)
        return _serialize_status(bundle, session, tracker, include_history=True)

    @router.post("/api/settings")
    def update_settings(req: SettingsRequest) -> dict:
        snap = session.snapshot(include_history=False)
        if req.threshold is not None:
            session.set_threshold(req.threshold)

        if req.alert_mode is not None or req.confirm_duration_sec is not None:
            session.set_alert_controls(
                alert_mode=req.alert_mode,
                confirm_duration_sec=req.confirm_duration_sec,
            )

        target_fps = (
            (None if req.target_fps <= 0 else req.target_fps)
            if req.target_fps is not None
            else snap.target_fps
        )
        frame_stride = req.frame_stride if req.frame_stride is not None else snap.frame_stride
        max_w = (
            (None if req.max_inference_width <= 0 else req.max_inference_width)
            if req.max_inference_width is not None
            else snap.max_inference_width
        )
        csr_int = req.csrnet_interval if req.csrnet_interval is not None else snap.csrnet_interval
        perf_mode = req.performance_mode if req.performance_mode is not None else snap.performance_mode

        session.set_fps_controls(
            target_fps=target_fps,
            frame_stride=frame_stride,
            max_inference_width=max_w,
            csrnet_interval=csr_int,
            performance_mode=perf_mode,
        )
        return _serialize_status(bundle, session, tracker, include_history=False)

    @router.get("/api/video-stream")
    async def video_stream(request: Request) -> StreamingResponse:
        return StreamingResponse(
            mjpeg_async_generator(session, request, tracker),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @router.websocket("/ws/metrics")
    async def metrics_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        last_chart_push = 0.0
        last_seq_sent = -1
        last_state_sent = None

        try:
            while True:
                now = time.monotonic()
                snap = session.snapshot(include_history=False)
                include_history = (
                    (now - last_chart_push >= 1.0)
                    or (snap.state != last_state_sent)
                    or (last_chart_push == 0.0)
                )
                if include_history:
                    last_chart_push = now

                if (
                    snap.frame_seq != last_seq_sent
                    or snap.state != last_state_sent
                    or include_history
                ):
                    payload = _serialize_status(
                        bundle, session, tracker, include_history=include_history
                    )
                    await websocket.send_json(payload)
                    last_seq_sent = snap.frame_seq
                    last_state_sent = snap.state

                await asyncio.sleep(0.125)  # ~8 Hz lightweight metric updates
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return router
