import os
import sqlite3
from datetime import datetime, timezone

DB_PATH = "data/analytics.db"
os.makedirs("data", exist_ok=True)


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                rewritten_query TEXT,
                answer TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                top_score REAL,
                feedback INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )


def log_query(
    question: str,
    rewritten_query: str | None,
    answer: str,
    latency_ms: float,
    top_score: float | None,
) -> int:
    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO query_logs (question, rewritten_query, answer, latency_ms, top_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                question,
                rewritten_query,
                answer,
                latency_ms,
                top_score,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        return cur.lastrowid


def save_feedback(query_id: int, feedback: int):
    with _get_conn() as conn:
        conn.execute(
            "UPDATE query_logs SET feedback = ? WHERE id = ?",
            (feedback, query_id),
        )


def get_stats() -> dict:
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_queries,
                COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                SUM(CASE WHEN feedback = 1 THEN 1 ELSE 0 END) AS thumbs_up,
                SUM(CASE WHEN feedback = -1 THEN 1 ELSE 0 END) AS thumbs_down
            FROM query_logs
            """
        ).fetchone()
        total_fb = (row["thumbs_up"] or 0) + (row["thumbs_down"] or 0)
        satisfaction = round(((row["thumbs_up"] or 0) / total_fb) * 100, 1) if total_fb else 100.0
        return {
            "total_queries": row["total_queries"],
            "avg_latency_ms": round(row["avg_latency_ms"], 1),
            "thumbs_up": row["thumbs_up"] or 0,
            "thumbs_down": row["thumbs_down"] or 0,
            "satisfaction_pct": satisfaction,
        }


init_db()