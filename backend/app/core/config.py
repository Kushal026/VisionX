from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    app_name: str = "VisionX API"
    app_version: str = "0.3.0"
    environment: str = "development"
    api_prefix: str = "/api"

    # CORS origins allowed to communicate with the backend
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # SQLite database path
    database_path: str = str(BASE_DIR / "visionx.db")

    # YOLO / Open-Vocabulary model configuration
    yolo_model: str = "yolov8s-worldv2.pt"
    allowed_models: list[str] = [
        "yolov8s-worldv2.pt",
        "yoloe-11s-seg.pt",
        "yolo26s.pt",
        "yolo11s.pt",
        "yolo11m.pt",
        "weights/visionx_custom_best.pt",
        "weights/visionx_custom_best.onnx",
    ]
    default_confidence: float = 0.20
    classification_confidence_threshold: float = 0.25
    default_iou: float = 0.50
    default_imgsz: int = 640
    agnostic_nms: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
