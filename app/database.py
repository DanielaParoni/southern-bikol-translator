import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "translator.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS translations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                source_lang TEXT NOT NULL DEFAULT 'bcl-south',
                target_lang TEXT NOT NULL DEFAULT 'tgl_Latn',
                num_beams INTEGER NOT NULL DEFAULT 4,
                latency_ms REAL NOT NULL,
                peak_vram_mb REAL NOT NULL,
                rating INTEGER,
                feedback_note TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_translation(
    source_text: str,
    translated_text: str,
    num_beams: int,
    latency_ms: float,
    peak_vram_mb: float,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO translations (
                source_text, translated_text, num_beams, latency_ms, peak_vram_mb, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (source_text, translated_text, num_beams, latency_ms, peak_vram_mb, created_at),
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_feedback(translation_id: int, rating: int, feedback_note: Optional[str] = None) -> bool:
    with get_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE translations
            SET rating = ?, feedback_note = ?
            WHERE id = ?
            """,
            (rating, feedback_note, translation_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def get_recent_translations(limit: int = 15) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, source_text, translated_text, num_beams, latency_ms, peak_vram_mb, rating, feedback_note, created_at
            FROM translations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]