from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.analytics import router as analytics_router
from app.api.routes.config import router as config_router
from app.api.routes.detect import router as detect_router
from app.api.routes.health import router as health_router
from app.api.routes.track import router as track_router
from app.api.routes.ws import router as ws_router
from app.core.config import get_settings
from app.db.database import init_db
from app.services.detector import ObjectDetector
from app.services.model_loader import ModelLoader
from app.services.tracker import ObjectTracker


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and load active detection & tracking model once on startup."""
    settings = get_settings()
    init_db()

    model_loader = ModelLoader(initial_model=settings.yolo_model)
    model_loader.load(settings.yolo_model)
    app.state.model_loader = model_loader

    detector = ObjectDetector(
        model_loader=model_loader,
        model_path=settings.yolo_model,
        default_confidence=settings.default_confidence,
        classification_confidence_threshold=settings.classification_confidence_threshold,
        default_iou=settings.default_iou,
        default_imgsz=settings.default_imgsz,
        agnostic_nms=settings.agnostic_nms,
    )
    app.state.detector = detector

    tracker = ObjectTracker(
        model=model_loader.get_model(),
        model_path=settings.yolo_model,
        default_confidence=settings.default_confidence,
        default_iou=settings.default_iou,
        default_imgsz=settings.default_imgsz,
    )
    app.state.tracker = tracker

    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(health_router, prefix=settings.api_prefix)
    app.include_router(detect_router, prefix=settings.api_prefix)
    app.include_router(track_router, prefix=settings.api_prefix)
    app.include_router(analytics_router, prefix=settings.api_prefix)
    app.include_router(config_router, prefix=settings.api_prefix)
    app.include_router(ws_router, prefix=settings.api_prefix)

    @app.get("/")
    def root() -> dict:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "health_endpoint": f"{settings.api_prefix}/health",
            "detect_endpoint": f"{settings.api_prefix}/detect",
            "track_endpoint": f"{settings.api_prefix}/track",
        }

    return app


app = create_app()
