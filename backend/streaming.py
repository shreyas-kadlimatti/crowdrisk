"""Non-blocking MJPEG streaming utilities for CrowdRisk AI."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import AsyncIterator

from fastapi import Request

from crowdrisk.worker import InferenceSession


class DeliveryRateTracker:
    """Thread-safe delivery FPS tracker for active MJPEG streams."""

    def __init__(self, maxlen: int = 20):
        self._times: deque[float] = deque(maxlen=maxlen)

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) < 2:
            return 0.0
        dt = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / dt if dt > 0 else 0.0

    def current_fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        if time.perf_counter() - self._times[-1] > 1.5:
            return 0.0
        dt = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / dt if dt > 0 else 0.0

    def reset(self) -> None:
        self._times.clear()


async def mjpeg_async_generator(
    session: InferenceSession,
    request: Request,
    tracker: DeliveryRateTracker,
) -> AsyncIterator[bytes]:
    """Yield multipart/x-mixed-replace JPEG frames without busy-waiting or blocking the event loop."""
    last_seq = -1
    tracker.reset()

    try:
        while True:
            if await request.is_disconnected():
                break

            seq, jpeg, state = await asyncio.to_thread(
                session.wait_for_frame, last_seq, 0.35
            )

            if jpeg is not None and seq != last_seq:
                last_seq = seq
                tracker.tick()
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"

            if state in ("STOPPED", "COMPLETED", "ERROR", "IDLE") and seq == last_seq:
                break
    finally:
        tracker.reset()
