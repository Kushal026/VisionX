import asyncio
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.services.model_loader import MODEL_REGISTRY

router = APIRouter(tags=["Configuration"])


class InferenceConfigRequest(BaseModel):
    model: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    iou_threshold: float | None = Field(default=None, ge=0.10, le=0.95)
    imgsz: int | None = Field(default=None, ge=160, le=1280)
    prompts: list[str] | None = None


@router.get("/config")
async def get_inference_config(request: Request) -> dict:
    """Return current active inference, model family, device, and vocabulary configuration."""
    settings = get_settings()
    detector = getattr(request.app.state, "detector", None)
    loader = getattr(request.app.state, "model_loader", None)

    return {
        "model": detector.model_path if detector else settings.yolo_model,
        "family": loader.active_spec.family if loader else "yoloe",
        "supports_open_vocab": loader.active_spec.supports_open_vocab if loader else True,
        "device": loader.device if loader else "cpu",
        "fp16": loader.use_half if loader else False,
        "hardware": loader.hardware if loader else None,
        "allowed_models": [
            {
                "id": spec.model_name,
                "label": spec.label,
                "family": spec.family,
                "supports_open_vocab": spec.supports_open_vocab,
            }
            for spec in MODEL_REGISTRY.values()
        ],
        "confidence_threshold": (
            detector.default_confidence if detector else settings.default_confidence
        ),
        "iou_threshold": (
            detector.default_iou if detector else settings.default_iou
        ),
        "imgsz": detector.default_imgsz if detector else settings.default_imgsz,
        "prompts": loader.prompts if loader else [],
    }


@router.post("/config")
async def update_inference_config(
    request: Request,
    payload: InferenceConfigRequest,
) -> dict:
    """Apply updated model variant, open-vocabulary prompts, confidence, NMS IoU, and image size."""
    settings = get_settings()
    detector = getattr(request.app.state, "detector", None)
    tracker = getattr(request.app.state, "tracker", None)
    loader = getattr(request.app.state, "model_loader", None)

    if detector is None or tracker is None or loader is None:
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
        if payload.model != detector.model_path or payload.prompts is not None:
            loaded_model = await asyncio.to_thread(
                detector.load_model, payload.model, payload.prompts
            )
            await asyncio.to_thread(tracker.set_model, loaded_model, payload.model)
    elif payload.prompts is not None:
        try:
            await asyncio.to_thread(loader.update_prompts, payload.prompts)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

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
        "family": loader.active_spec.family,
        "supports_open_vocab": loader.active_spec.supports_open_vocab,
        "device": loader.device,
        "fp16": loader.use_half,
        "confidence_threshold": detector.default_confidence,
        "iou_threshold": detector.default_iou,
        "imgsz": detector.default_imgsz,
        "prompts": loader.prompts,
    }
