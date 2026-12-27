"""Week 3 SQLite API; preserves the established src.audio.storage layer."""
from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from typing import Any

from src.audio.storage import (
    DEFAULT_DB_PATH, VALID_REVIEW_STATUSES,
    initialize_database as _initialize_database,
    save_lecture, get_lectures, get_segments, get_review_segments,
    get_audio_slice_path, update_segment_review,
)

def initialize_database(db_path=DEFAULT_DB_PATH):
    _initialize_database(db_path)
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(audio_segments)")}
        for name, sql_type in (
            ("conflicts_json", "TEXT"),
            ("evidence_json", "TEXT"),
            ("pass_source", "TEXT"),
        ):
            if name not in columns:
                conn.execute(f"ALTER TABLE audio_segments ADD COLUMN {name} {sql_type}")
        conn.commit()
    return path

def save_segment_evidence(segment_id: int, *, conflicts=None, evidence=None,
                          pass_source=None, db_path=DEFAULT_DB_PATH):
    if pass_source not in (None, "raw", "preprocessed"):
        raise ValueError("pass_source must be raw, preprocessed, or None")
    initialize_database(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """UPDATE audio_segments
               SET conflicts_json=?, evidence_json=?, pass_source=? WHERE id=?""",
            (json.dumps(conflicts or [], ensure_ascii=False),
             json.dumps(evidence or {}, ensure_ascii=False), pass_source, int(segment_id)),
        )
        if cur.rowcount != 1:
            raise ValueError(f"Unknown segment id: {segment_id}")

def get_segment_evidence(segment_id: int, db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT conflicts_json, evidence_json, pass_source FROM audio_segments WHERE id=?",
            (int(segment_id),),
        ).fetchone()
    if row is None:
        return None
    return {
        "conflicts": json.loads(row["conflicts_json"] or "[]"),
        "evidence": json.loads(row["evidence_json"] or "{}"),
        "pass_source": row["pass_source"],
    }

def get_conflict_segments(lecture_id: str, db_path=DEFAULT_DB_PATH):
    initialize_database(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT * FROM audio_segments WHERE lecture_id=?
               AND conflicts_json IS NOT NULL AND conflicts_json NOT IN ('[]', '')
               ORDER BY start""",
            (lecture_id,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["conflicts"] = json.loads(item.pop("conflicts_json") or "[]")
        item["evidence"] = json.loads(item.pop("evidence_json") or "{}")
        result.append(item)
    return result

__all__ = [
    "DEFAULT_DB_PATH", "VALID_REVIEW_STATUSES", "initialize_database",
    "save_lecture", "get_lectures", "get_segments", "get_review_segments",
    "get_audio_slice_path", "update_segment_review", "save_segment_evidence",
    "get_segment_evidence", "get_conflict_segments",
]
