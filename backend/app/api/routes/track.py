import asyncio
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

router = APIRouter(tags=["Tracking"])
MAX_FRAME_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("/track")
async def track_objects(
    request: Request,
    file: UploadFile = File(...),
    confidence: float | None = Form(default=None),
    iou: float | None = Form(default=None),
    imgsz: int | None = Form(default=None),
) -> dict:
    """Run YOLO + ByteTrack object tracking on an uploaded image frame."""
    tracker = getattr(request.app.state, "tracker", None)
    if tracker is None or not tracker.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Object tracker is not initialized.",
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
            tracker.track_from_bytes, image_bytes, confidence, iou, imgsz
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Tracking failed: {exc}",
        ) from exc


@router.post("/track/reset")
async def reset_tracking(request: Request) -> dict:
    """Reset active tracking IDs and cumulative object counts."""
    tracker = getattr(request.app.state, "tracker", None)
    if tracker is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Object tracker is not initialized.",
        )

    await asyncio.to_thread(tracker.reset)
    return {"status": "reset", "message": "Tracking session state cleared."}
