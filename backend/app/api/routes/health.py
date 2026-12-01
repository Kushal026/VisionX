from datetime import datetime, timezone
from fastapi import APIRouter, Request
import cv2
import ultralytics

from app.core.config import get_settings
from app.db.database import check_db_health

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check(request: Request) -> dict:
    """Return service health and core dependency status."""
    settings = get_settings()
    db_ok = check_db_health()
    detector = getattr(request.app.state, "detector", None)
    loader = getattr(request.app.state, "model_loader", None)
    model_loaded = bool(detector and detector.is_loaded)

    return {
        "status": "ok" if db_ok else "degraded",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dependencies": {
            "database": "connected" if db_ok else "error",
            "opencv": cv2.__version__,
            "ultralytics": ultralytics.__version__,
            "yolo_model": detector.model_path if detector else settings.yolo_model,
            "yolo_loaded": model_loaded,
            "hardware": loader.hardware if loader else None,
        },
    }
