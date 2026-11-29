from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    app_name: str = "VisionX API"
    app_version: str = "0.2.0"
    environment: str = "development"
    api_prefix: str = "/api"

    # CORS origins allowed to communicate with the backend
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # SQLite database path
    database_path: str = str(BASE_DIR / "visionx.db")

    # YOLO model & inference configuration
    yolo_model: str = "yolo11s.pt"
    allowed_models: list[str] = [
        "yolo11n.pt",
        "yolo11s.pt",
        "yolo11m.pt",
        "yolov8n.pt",
        "yolov8s.pt",
        "yolov8m.pt",
    ]
    default_confidence: float = 0.25
    default_iou: float = 0.45
    default_imgsz: int = 640

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
