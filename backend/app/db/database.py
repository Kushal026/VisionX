import sqlite3
from pathlib import Path
from app.core.config import get_settings


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS detection_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_source TEXT NOT NULL DEFAULT 'Default Camera',
    model_name TEXT NOT NULL DEFAULT 'yolov8n.pt',
    resolution TEXT NOT NULL DEFAULT '1280x720',
    confidence_threshold REAL NOT NULL DEFAULT 0.5,
    status TEXT NOT NULL DEFAULT 'active',
    started_at TEXT NOT NULL,
    ended_at TEXT
);

CREATE TABLE IF NOT EXISTS detection_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL UNIQUE,
    total_detected_objects INTEGER NOT NULL DEFAULT 0,
    unique_tracked_objects INTEGER NOT NULL DEFAULT 0,
    avg_confidence REAL NOT NULL DEFAULT 0.0,
    avg_fps REAL NOT NULL DEFAULT 0.0,
    avg_processing_ms REAL NOT NULL DEFAULT 0.0,
    frames_processed INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS category_counts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    category_name TEXT NOT NULL,
    object_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE(session_id, category_name),
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS processing_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL UNIQUE,
    min_processing_ms REAL NOT NULL DEFAULT 0.0,
    max_processing_ms REAL NOT NULL DEFAULT 0.0,
    avg_processing_ms REAL NOT NULL DEFAULT 0.0,
    avg_fps REAL NOT NULL DEFAULT 0.0,
    total_frames_processed INTEGER NOT NULL DEFAULT 0,
    recorded_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES detection_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sessions_started_at ON detection_sessions(started_at);
CREATE INDEX IF NOT EXISTS idx_category_counts_session ON category_counts(session_id);
"""


def get_db_connection() -> sqlite3.Connection:
    """Create and return a SQLite database connection with foreign keys enabled."""
    settings = get_settings()
    db_path = Path(settings.database_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Initialize SQLite database tables and indexes."""
    conn = get_db_connection()
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def check_db_health() -> bool:
    """Verify SQLite database is reachable and responsive."""
    conn = get_db_connection()
    try:
        cursor = conn.execute("SELECT 1;")
        row = cursor.fetchone()
        return row is not None and row[0] == 1
    except sqlite3.Error:
        return False
    finally:
        conn.close()
