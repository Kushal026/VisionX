import asyncio
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.core.config import get_settings

router = APIRouter(tags=["Configuration"])


class InferenceConfigRequest(BaseModel):
    model: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    iou_threshold: float | None = Field(default=None, ge=0.10, le=0.95)
    imgsz: int | None = Field(default=None, ge=160, le=1280)


@router.get("/config")
async def get_inference_config(request: Request) -> dict:
    """Return current active inference and model configuration."""
    settings = get_settings()
    detector = getattr(request.app.state, "detector", None)

    return {
        "model": detector.model_path if detector else settings.yolo_model,
        "allowed_models": settings.allowed_models,
        "confidence_threshold": (
            detector.default_confidence if detector else settings.default_confidence
        ),
        "iou_threshold": (
            detector.default_iou if detector else settings.default_iou
        ),
        "imgsz": detector.default_imgsz if detector else settings.default_imgsz,
    }


@router.post("/config")
async def update_inference_config(
    request: Request,
    payload: InferenceConfigRequest,
) -> dict:
    """Apply updated YOLO model variant, confidence, NMS IoU, and image size."""
    settings = get_settings()
    detector = getattr(request.app.state, "detector", None)
    tracker = getattr(request.app.state, "tracker", None)

    if detector is None or tracker is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection engine is not initialized.",
        )

    if payload.model is not None:
        if payload.model not in settings.allowed_models:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported model '{payload.model}'. Allowed: {settings.allowed_models}",
            )
        if payload.model != detector.model_path:
            loaded_model = await asyncio.to_thread(detector.load_model, payload.model)
            await asyncio.to_thread(tracker.set_model, loaded_model, payload.model)

    if payload.confidence_threshold is not None:
        detector.default_confidence = payload.confidence_threshold
        tracker.default_confidence = payload.confidence_threshold

    if payload.iou_threshold is not None:
        detector.default_iou = payload.iou_threshold
        tracker.default_iou = payload.iou_threshold

    if payload.imgsz is not None:
        detector.default_imgsz = payload.imgsz
        tracker.default_imgsz = payload.imgsz

    return {
        "status": "updated",
        "model": detector.model_path,
        "confidence_threshold": detector.default_confidence,
        "iou_threshold": detector.default_iou,
        "imgsz": detector.default_imgsz,
    }
