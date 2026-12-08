import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "translator.db"
_configured_db_path = os.environ.get("TRANSLATOR_DB_PATH")
if _configured_db_path is None:
    DB_PATH = DEFAULT_DB_PATH
elif not _configured_db_path.strip():
    raise ValueError("TRANSLATOR_DB_PATH must be a non-empty path when set.")
else:
    DB_PATH = Path(_configured_db_path).expanduser().resolve()


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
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
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inaccurate_translation_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                translation_id INTEGER NOT NULL,
                problem_description TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (translation_id) REFERENCES translations(id)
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


def create_inaccurate_translation_report(
    translation_id: int,
    problem_description: str,
) -> Optional[Dict[str, Any]]:
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        translation = conn.execute(
            "SELECT 1 FROM translations WHERE id = ?",
            (translation_id,),
        ).fetchone()
        if translation is None:
            return None

        cursor = conn.execute(
            """
            INSERT INTO inaccurate_translation_reports (
                translation_id, problem_description, created_at
            )
            VALUES (?, ?, ?)
            """,
            (translation_id, problem_description, created_at),
        )
        conn.commit()
        return {
            "id": int(cursor.lastrowid),
            "translation_id": translation_id,
            "created_at": created_at,
        }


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