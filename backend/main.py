"""FastAPI entrypoint for CrowdRisk AI high-performance backend."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import create_api_router
from backend.streaming import DeliveryRateTracker
from crowdrisk.models import load_model_bundle
from crowdrisk.worker import InferenceSession


@asynccontextmanager
async def lifespan(app: FastAPI):
    variant = os.environ.get("CROWDRISK_VARIANT", "partA")
    bundle = load_model_bundle(PROJECT_ROOT, csrnet_variant=variant)
    session = InferenceSession(bundle, compute_rgb=False)
    tracker = DeliveryRateTracker(maxlen=20)
    app.state.bundle = bundle
    app.state.session = session
    app.state.tracker = tracker
    app.include_router(create_api_router(PROJECT_ROOT, bundle, session, tracker))
    try:
        yield
    finally:
        session.reset(clear_staged_upload=True)


def create_app() -> FastAPI:
    app = FastAPI(
        title="CrowdRisk AI Inference API",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
