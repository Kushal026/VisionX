import asyncio
from datetime import date
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import Response
from pydantic import BaseModel

from app.db.repository import (
    create_session,
    export_sessions_csv,
    finalize_session,
    get_analytics_overview,
    list_sessions,
)

router = APIRouter(tags=["Analytics & Sessions"])


class SessionStartRequest(BaseModel):
    camera_source: str = "Default Camera"
    model_name: str = "yolov8n.pt"
    resolution: str = "1280x720"
    confidence_threshold: float = 0.5


@router.post("/sessions/start")
async def start_detection_session(
    request: Request,
    payload: SessionStartRequest,
) -> dict:
    """Create a new detection session in SQLite and reset tracker telemetry."""
    tracker = getattr(request.app.state, "tracker", None)
    if tracker is not None:
        await asyncio.to_thread(tracker.reset)
    detector = getattr(request.app.state, "detector", None)
    if detector is not None:
        await asyncio.to_thread(detector.reset_session_metrics)

    session = await asyncio.to_thread(
        create_session,
        payload.camera_source,
        payload.model_name,
        payload.resolution,
        payload.confidence_threshold,
    )
    return session


@router.post("/sessions/{session_id}/end")
async def end_detection_session(request: Request, session_id: int) -> dict:
    """Finalize a detection session by persisting real tracker metrics to SQLite."""
    tracker = getattr(request.app.state, "tracker", None)
    detector = getattr(request.app.state, "detector", None)
    tracker_metrics = (
        await asyncio.to_thread(tracker.get_session_metrics)
        if tracker is not None
        else None
    )
    detector_metrics = (
        await asyncio.to_thread(detector.get_session_metrics)
        if detector is not None
        else None
    )

    if (
        detector_metrics is not None
        and (
            tracker_metrics is None
            or detector_metrics["frames_processed"] > tracker_metrics["frames_processed"]
        )
    ):
        metrics = detector_metrics
    elif tracker_metrics is not None:
        metrics = tracker_metrics
    else:
        metrics = {
            "total_detected_objects": 0,
            "unique_tracked_objects": 0,
            "avg_confidence": 0.0,
            "avg_fps": 0.0,
            "avg_processing_ms": 0.0,
            "min_processing_ms": 0.0,
            "max_processing_ms": 0.0,
            "frames_processed": 0,
            "category_counts": {},
        }

    result = await asyncio.to_thread(finalize_session, session_id, metrics)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found.",
        )
    return result


def _validate_iso_date(value: str | None, field_name: str) -> str | None:
    if value is None or value == "":
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid {field_name} format. Expected YYYY-MM-DD.",
        ) from exc


@router.get("/sessions")
async def get_detection_history(
    start_date: str | None = Query(default=None, description="Filter from YYYY-MM-DD"),
    end_date: str | None = Query(default=None, description="Filter up to YYYY-MM-DD"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict:
    """Return persisted detection sessions with optional date filtering."""
    valid_start = _validate_iso_date(start_date, "start_date")
    valid_end = _validate_iso_date(end_date, "end_date")
    sessions = await asyncio.to_thread(
        list_sessions, valid_start, valid_end, limit
    )
    return {"sessions": sessions, "count": len(sessions)}


@router.get("/sessions/export")
async def export_history_csv(
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
) -> Response:
    """Export detection history and summaries as a downloadable CSV report."""
    valid_start = _validate_iso_date(start_date, "start_date")
    valid_end = _validate_iso_date(end_date, "end_date")
    csv_content = await asyncio.to_thread(
        export_sessions_csv, valid_start, valid_end
    )
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="visionx-detection-report.csv"'
        },
    )


@router.get("/analytics")
async def get_analytics() -> dict:
    """Return aggregated detection and performance analytics from SQLite."""
    return await asyncio.to_thread(get_analytics_overview)
