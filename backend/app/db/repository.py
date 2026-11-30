import csv
from datetime import datetime, timezone
import io
from typing import Any

from app.db.database import get_db_connection


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_csv_cell(value: Any) -> str:
    """Prevent CSV formula injection in spreadsheet applications."""
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def create_session(
    camera_source: str,
    model_name: str,
    resolution: str,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Insert a new detection session and initial summary/stats rows."""
    started_at = _utc_now_iso()
    conn = get_db_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO detection_sessions (
                camera_source, model_name, resolution, confidence_threshold, status, started_at
            ) VALUES (?, ?, ?, ?, 'active', ?)
            """,
            (camera_source, model_name, resolution, confidence_threshold, started_at),
        )
        session_id = cursor.lastrowid

        conn.execute(
            """
            INSERT INTO detection_summaries (
                session_id, total_detected_objects, unique_tracked_objects,
                avg_confidence, avg_fps, avg_processing_ms, frames_processed, updated_at
            ) VALUES (?, 0, 0, 0.0, 0.0, 0.0, 0, ?)
            """,
            (session_id, started_at),
        )

        conn.execute(
            """
            INSERT INTO processing_stats (
                session_id, min_processing_ms, max_processing_ms,
                avg_processing_ms, avg_fps, total_frames_processed, recorded_at
            ) VALUES (?, 0.0, 0.0, 0.0, 0.0, 0, ?)
            """,
            (session_id, started_at),
        )

        conn.commit()
        return {
            "session_id": session_id,
            "camera_source": camera_source,
            "model_name": model_name,
            "resolution": resolution,
            "confidence_threshold": confidence_threshold,
            "status": "active",
            "started_at": started_at,
        }
    finally:
        conn.close()


def finalize_session(
    session_id: int,
    metrics: dict[str, Any],
) -> dict[str, Any] | None:
    """Persist final real detection metrics, category counts, and end timestamp."""
    ended_at = _utc_now_iso()
    conn = get_db_connection()
    try:
        existing = conn.execute(
            "SELECT id, started_at FROM detection_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if existing is None:
            return None

        conn.execute(
            """
            UPDATE detection_sessions
            SET status = 'completed', ended_at = ?
            WHERE id = ?
            """,
            (ended_at, session_id),
        )

        conn.execute(
            """
            UPDATE detection_summaries
            SET total_detected_objects = ?,
                unique_tracked_objects = ?,
                avg_confidence = ?,
                avg_fps = ?,
                avg_processing_ms = ?,
                frames_processed = ?,
                updated_at = ?
            WHERE session_id = ?
            """,
            (
                metrics["total_detected_objects"],
                metrics["unique_tracked_objects"],
                metrics["avg_confidence"],
                metrics["avg_fps"],
                metrics["avg_processing_ms"],
                metrics["frames_processed"],
                ended_at,
                session_id,
            ),
        )

        conn.execute(
            """
            UPDATE processing_stats
            SET min_processing_ms = ?,
                max_processing_ms = ?,
                avg_processing_ms = ?,
                avg_fps = ?,
                total_frames_processed = ?,
                recorded_at = ?
            WHERE session_id = ?
            """,
            (
                metrics["min_processing_ms"],
                metrics["max_processing_ms"],
                metrics["avg_processing_ms"],
                metrics["avg_fps"],
                metrics["frames_processed"],
                ended_at,
                session_id,
            ),
        )

        conn.execute("DELETE FROM category_counts WHERE session_id = ?", (session_id,))
        for category_name, count in metrics.get("category_counts", {}).items():
            conn.execute(
                """
                INSERT INTO category_counts (session_id, category_name, object_count)
                VALUES (?, ?, ?)
                """,
                (session_id, category_name, int(count)),
            )

        conn.commit()
        return {
            "session_id": session_id,
            "status": "completed",
            "started_at": existing["started_at"],
            "ended_at": ended_at,
            **metrics,
        }
    finally:
        conn.close()


def list_sessions(
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Return detection sessions with summaries and category counts, optionally filtered by date."""
    conn = get_db_connection()
    try:
        where_clauses = []
        params: list[Any] = []

        if start_date:
            where_clauses.append("date(s.started_at) >= date(?)")
            params.append(start_date)
        if end_date:
            where_clauses.append("date(s.started_at) <= date(?)")
            params.append(end_date)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        params.append(limit)

        rows = conn.execute(
            f"""
            SELECT
                s.id,
                s.camera_source,
                s.model_name,
                s.resolution,
                s.confidence_threshold,
                s.status,
                s.started_at,
                s.ended_at,
                COALESCE(sum.total_detected_objects, 0) AS total_detected_objects,
                COALESCE(sum.unique_tracked_objects, 0) AS unique_tracked_objects,
                COALESCE(sum.avg_confidence, 0.0) AS avg_confidence,
                COALESCE(sum.avg_fps, 0.0) AS avg_fps,
                COALESCE(sum.avg_processing_ms, 0.0) AS avg_processing_ms,
                COALESCE(sum.frames_processed, 0) AS frames_processed,
                COALESCE(ps.min_processing_ms, 0.0) AS min_processing_ms,
                COALESCE(ps.max_processing_ms, 0.0) AS max_processing_ms
            FROM detection_sessions s
            LEFT JOIN detection_summaries sum ON sum.session_id = s.id
            LEFT JOIN processing_stats ps ON ps.session_id = s.id
            {where_sql}
            ORDER BY s.started_at DESC, s.id DESC
            LIMIT ?
            """,
            params,
        ).fetchall()

        sessions: list[dict[str, Any]] = []
        for row in rows:
            cat_rows = conn.execute(
                """
                SELECT category_name, object_count
                FROM category_counts
                WHERE session_id = ?
                ORDER BY object_count DESC
                """,
                (row["id"],),
            ).fetchall()

            sessions.append(
                {
                    "id": row["id"],
                    "camera_source": row["camera_source"],
                    "model_name": row["model_name"],
                    "resolution": row["resolution"],
                    "confidence_threshold": row["confidence_threshold"],
                    "status": row["status"],
                    "started_at": row["started_at"],
                    "ended_at": row["ended_at"],
                    "total_detected_objects": row["total_detected_objects"],
                    "unique_tracked_objects": row["unique_tracked_objects"],
                    "avg_confidence": round(float(row["avg_confidence"]), 4),
                    "avg_fps": round(float(row["avg_fps"]), 2),
                    "avg_processing_ms": round(float(row["avg_processing_ms"]), 2),
                    "min_processing_ms": round(float(row["min_processing_ms"]), 2),
                    "max_processing_ms": round(float(row["max_processing_ms"]), 2),
                    "frames_processed": row["frames_processed"],
                    "category_counts": {
                        c["category_name"]: c["object_count"] for c in cat_rows
                    },
                }
            )

        return sessions
    finally:
        conn.close()


def get_analytics_overview() -> dict[str, Any]:
    """Compute real aggregated analytics across all persisted detection sessions."""
    conn = get_db_connection()
    try:
        agg = conn.execute(
            """
            SELECT
                COUNT(s.id) AS total_sessions,
                COALESCE(SUM(sum.unique_tracked_objects), 0) AS total_unique_objects,
                COALESCE(SUM(sum.total_detected_objects), 0) AS total_detections,
                COALESCE(SUM(sum.frames_processed), 0) AS total_frames_processed,
                COALESCE(AVG(CASE WHEN sum.frames_processed > 0 AND sum.avg_confidence > 0 THEN sum.avg_confidence END), 0.0) AS mean_confidence,
                COALESCE(AVG(CASE WHEN sum.frames_processed > 0 AND sum.avg_fps > 0 THEN sum.avg_fps END), 0.0) AS mean_fps,
                COALESCE(AVG(CASE WHEN sum.frames_processed > 0 AND sum.avg_processing_ms > 0 THEN sum.avg_processing_ms END), 0.0) AS mean_processing_ms
            FROM detection_sessions s
            LEFT JOIN detection_summaries sum ON sum.session_id = s.id
            """
        ).fetchone()

        cat_rows = conn.execute(
            """
            SELECT category_name, SUM(object_count) AS total_count
            FROM category_counts
            GROUP BY category_name
            ORDER BY total_count DESC
            """
        ).fetchall()

        trend_rows = conn.execute(
            """
            SELECT
                s.id AS session_id,
                s.started_at,
                COALESCE(sum.unique_tracked_objects, 0) AS unique_objects,
                COALESCE(sum.avg_confidence, 0.0) AS avg_confidence,
                COALESCE(sum.avg_fps, 0.0) AS avg_fps,
                COALESCE(sum.avg_processing_ms, 0.0) AS avg_processing_ms
            FROM detection_sessions s
            LEFT JOIN detection_summaries sum ON sum.session_id = s.id
            ORDER BY s.started_at ASC, s.id ASC
            LIMIT 20
            """
        ).fetchall()

        return {
            "total_sessions": agg["total_sessions"] if agg else 0,
            "total_unique_objects": agg["total_unique_objects"] if agg else 0,
            "total_detections": agg["total_detections"] if agg else 0,
            "total_frames_processed": agg["total_frames_processed"] if agg else 0,
            "mean_confidence": round(float(agg["mean_confidence"]), 4) if agg else 0.0,
            "mean_fps": round(float(agg["mean_fps"]), 2) if agg else 0.0,
            "mean_processing_ms": round(float(agg["mean_processing_ms"]), 2) if agg else 0.0,
            "category_distribution": [
                {"category": r["category_name"], "count": r["total_count"]}
                for r in cat_rows
            ],
            "session_trends": [
                {
                    "session": f"#{r['session_id']}",
                    "started_at": r["started_at"],
                    "unique_objects": r["unique_objects"],
                    "avg_confidence_pct": round(float(r["avg_confidence"]) * 100, 1),
                    "avg_fps": round(float(r["avg_fps"]), 2),
                    "avg_processing_ms": round(float(r["avg_processing_ms"]), 2),
                }
                for r in trend_rows
            ],
        }
    finally:
        conn.close()


def export_sessions_csv(
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """Generate a CSV report of detection sessions and category summaries."""
    sessions = list_sessions(start_date=start_date, end_date=end_date, limit=1000)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Session ID",
            "Status",
            "Started At (UTC)",
            "Ended At (UTC)",
            "Camera Source",
            "Model",
            "Resolution",
            "Confidence Threshold",
            "Frames Processed",
            "Unique Objects",
            "Total Frame Detections",
            "Avg Confidence (%)",
            "Avg FPS",
            "Avg Processing (ms)",
            "Category Breakdown",
        ]
    )

    for s in sessions:
        breakdown = "; ".join(
            f"{cat}: {cnt}" for cat, cnt in s["category_counts"].items()
        )
        writer.writerow(
            [
                s["id"],
                _sanitize_csv_cell(s["status"]),
                _sanitize_csv_cell(s["started_at"]),
                _sanitize_csv_cell(s["ended_at"] or ""),
                _sanitize_csv_cell(s["camera_source"]),
                _sanitize_csv_cell(s["model_name"]),
                _sanitize_csv_cell(s["resolution"]),
                s["confidence_threshold"],
                s["frames_processed"],
                s["unique_tracked_objects"],
                s["total_detected_objects"],
                round(s["avg_confidence"] * 100, 2),
                s["avg_fps"],
                s["avg_processing_ms"],
                _sanitize_csv_cell(breakdown),
            ]
        )

    return output.getvalue()
