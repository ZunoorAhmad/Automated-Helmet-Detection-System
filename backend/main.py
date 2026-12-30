"""FastAPI endpoints for the local helmet detection dashboard."""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from backend.detection import MAX_UPLOAD_BYTES, DetectionService
from src.helmet_detection import CLASS_NAMES, HelmetDetector, FINAL_CHECKPOINT, INFERENCE_SIZE, resolve_checkpoint

from src.model_config import spec_for, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = resolve_checkpoint()
MODEL_ID, MODEL_SPEC = spec_for(CHECKPOINT)
MODEL = {
    "architecture": MODEL_SPEC["architecture"] if MODEL_SPEC else "Custom Ultralytics detector",
    "model_id": MODEL_ID,
    "checkpoint_sha256": MODEL_SPEC["sha256"] if MODEL_SPEC else None,
    "evaluation": MODEL_SPEC["evaluation"] if MODEL_SPEC else None,
    "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix() if CHECKPOINT.is_relative_to(ROOT) else str(CHECKPOINT),
    "inference_size": INFERENCE_SIZE,
    "selected_final_model": MODEL_ID == DEFAULT_MODEL,
    "classes": CLASS_NAMES,
    "training": MODEL_SPEC["training"] if MODEL_SPEC else None,
    "dataset": {
        "name": "Bike Helmets Detection",
        "url": "https://www.kaggle.com/datasets/brendan45774/bike-helmets-detection",
        "credit": "MakeML",
    },
}


class LimitDetectionBody:
    """Bound request size before the multipart parser can spool a large upload."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith("/api/detect/"):
            return await self.app(scope, receive, send)

        limit = MAX_UPLOAD_BYTES + 64 * 1024
        declared = Headers(scope=scope).get("content-length")
        if declared and declared.isdecimal() and int(declared) > limit:
            response = JSONResponse({"detail": "The request exceeds the 8 MiB upload limit."}, status_code=413)
            return await response(scope, receive, send)

        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "The request exceeds the 8 MiB upload limit.")
            return message

        await self.app(scope, bounded_receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = DetectionService(HelmetDetector(CHECKPOINT))
    yield


app = FastAPI(title="Automated Helmet Detection System", lifespan=lifespan)
app.add_middleware(LimitDetectionBody)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("HELMET_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health(request: Request):
    loaded = hasattr(request.app.state, "detector")
    return {"status": "ok" if loaded else "unavailable", "model_loaded": loaded,
            "model": MODEL["architecture"], "classes": CLASS_NAMES}


@app.get("/api/model/info")
def model_info():
    return MODEL


@app.post("/api/detect/frame")
@app.post("/api/detect/image")
async def detect(request: Request, file: UploadFile = File(...)):
    try:
        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        content_type = file.content_type
    finally:
        await file.close()
    return await run_in_threadpool(request.app.state.detector.detect, payload, content_type)
