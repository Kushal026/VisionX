import asyncio
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

router = APIRouter(tags=["Detection"])
MAX_FRAME_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("/detect")
async def detect_objects(
    request: Request,
    file: UploadFile = File(...),
    confidence: float | None = Form(default=None),
    iou: float | None = Form(default=None),
    imgsz: int | None = Form(default=None),
    augment: bool = Form(default=False),
) -> dict:
    """Run YOLO object detection on an uploaded image frame."""
    detector = getattr(request.app.state, "detector", None)
    if detector is None or not detector.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Object detection model is not initialized.",
        )

    if confidence is not None and not (0.05 <= confidence <= 0.99):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Confidence threshold must be between 0.05 and 0.99.",
        )

    if iou is not None and not (0.10 <= iou <= 0.95):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="IoU NMS threshold must be between 0.10 and 0.95.",
        )

    try:
        image_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded frame: {exc}",
        ) from exc

    if len(image_bytes) > MAX_FRAME_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded frame exceeds the 10 MB size limit.",
        )

    try:
        return await asyncio.to_thread(
            detector.detect_from_bytes, image_bytes, confidence, iou, imgsz, augment
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        ) from exc
