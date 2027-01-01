
"""SQLite persistence for NEBULA records, evidence, deduplication and batches."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from src.audio.storage import (
    DEFAULT_DB_PATH,
    VALID_REVIEW_STATUSES,
    initialize_database as _initialize_database,
    save_lecture,
    get_lectures,
    get_segments,
    get_review_segments,
    get_audio_slice_path,
    update_segment_review,
)


BATCH_STATUSES = {"QUEUED", "DONE", "FAILED"}
RECORD_ROUTES = {"AUTO_ACCEPT", "HUMAN_REVIEW"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def initialize_database(db_path=DEFAULT_DB_PATH):
    """Initialize legacy tables and NEBULA processed-record/batch tables."""
    _initialize_database(db_path)

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path) as conn:
        # Preserve compatibility with the established audio storage layer.
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(audio_segments)")
        }

        for name, sql_type in (
            ("conflicts_json", "TEXT"),
            ("evidence_json", "TEXT"),
            ("pass_source", "TEXT"),
        ):
            if name not in columns:
                conn.execute(
                    f"ALTER TABLE audio_segments ADD COLUMN {name} {sql_type}"
                )

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS processed_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_hash TEXT NOT NULL UNIQUE,
                input_path TEXT NOT NULL,
                lecture_id TEXT,
                status TEXT NOT NULL,
                route TEXT NOT NULL
                    CHECK(route IN ('AUTO_ACCEPT', 'HUMAN_REVIEW')),
                review_status TEXT NOT NULL,
                template_id TEXT,
                template_version TEXT,
                fields_json TEXT NOT NULL,
                confidence REAL,
                confidence_json TEXT NOT NULL,
                route_reasons_json TEXT NOT NULL DEFAULT '[]',
                failed_rules_json TEXT NOT NULL,
                conflicts_json TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                record_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_processed_route
            ON processed_records(route);

            CREATE TABLE IF NOT EXISTS batch_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL UNIQUE,
                batch_status TEXT NOT NULL
                    CHECK(batch_status IN ('QUEUED', 'DONE', 'FAILED')),
                failure_reason TEXT,
                input_hash TEXT,
                processed_record_id INTEGER,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(processed_record_id)
                    REFERENCES processed_records(id)
            );
            """
        )

        # Safe migration for databases created before route_reasons_json.
        record_columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(processed_records)")
        }

        if "route_reasons_json" not in record_columns:
            conn.execute(
                """
                ALTER TABLE processed_records
                ADD COLUMN route_reasons_json TEXT NOT NULL DEFAULT '[]'
                """
            )

        conn.commit()

    return path


def _template_parts(template: Optional[str]):
    """Split audio_lecture_v1 into ('audio_lecture', '1')."""
    if not template:
        return None, None

    match = re.match(r"^(.*)_v(\d+)$", template)
    if match:
        return match.group(1), match.group(2)

    return template, None


def hash_input_file(input_path: str | Path) -> str:
    """Return SHA-256 of file contents, independent of filename."""
    path = Path(input_path)
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_processed_record(
    input_path: str | Path,
    record: dict,
    db_path=DEFAULT_DB_PATH,
) -> dict:
    """Persist one complete process_record() result.

    Returns:
        {
            "inserted": bool,
            "record_id": int,
            "input_hash": str
        }
    """
    if not isinstance(record, dict):
        raise TypeError("record must be a dictionary")

    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    initialize_database(db_path)

    input_hash = hash_input_file(path)
    route = record.get("route", "HUMAN_REVIEW")

    if route not in RECORD_ROUTES:
        raise ValueError(f"Invalid route: {route}")

    template_id, template_version = _template_parts(
        record.get("template")
    )

    segments = record.get("segments") or []

    confidence_values = [
        float(segment["confidence_score"])
        for segment in segments
        if isinstance(segment, dict)
        and isinstance(segment.get("confidence_score"), (int, float))
    ]

    confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values
        else None
    )

    route_reasons = list(record.get("route_reasons") or [])

    failed_rules = list(route_reasons)

    for segment in segments:
        if isinstance(segment, dict) and segment.get("flag_reason"):
            failed_rules.append(segment["flag_reason"])

    fields = record.get("extracted_information") or {}
    conflicts = record.get("conflicts") or []

    evidence = {
        "acoustic_stats": record.get("acoustic_stats"),
        "segments": [
            {
                "start": segment.get("start"),
                "end": segment.get("end"),
                "confidence_score": segment.get("confidence_score"),
                "confidence_breakdown": segment.get("confidence_breakdown"),
                "acoustic_stats": segment.get("acoustic_stats"),
                "avg_logprob": segment.get("avg_logprob"),
                "no_speech_prob": segment.get("no_speech_prob"),
                "compression_ratio": segment.get("compression_ratio"),
                "null_reason": segment.get("null_reason"),
                "flag_reason": segment.get("flag_reason"),
            }
            for segment in segments
            if isinstance(segment, dict)
        ],
    }

    review_status = (
        "PENDING" if route == "HUMAN_REVIEW" else "ACCEPTED"
    )

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO processed_records (
                input_hash,
                input_path,
                lecture_id,
                status,
                route,
                review_status,
                template_id,
                template_version,
                fields_json,
                confidence,
                confidence_json,
                route_reasons_json,
                failed_rules_json,
                conflicts_json,
                evidence_json,
                record_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                input_hash,
                str(path),
                record.get("lecture_id"),
                record.get("status", "success"),
                route,
                review_status,
                template_id,
                template_version,
                _json(fields),
                confidence,
                _json(confidence_values),
                _json(route_reasons),
                _json(failed_rules),
                _json(conflicts),
                _json(evidence),
                _json(record),
            ),
        )

        inserted = cursor.rowcount == 1

        row = conn.execute(
            """
            SELECT id
            FROM processed_records
            WHERE input_hash = ?
            """,
            (input_hash,),
        ).fetchone()

        return {
            "inserted": inserted,
            "record_id": row[0],
            "input_hash": input_hash,
        }


def get_processed_record(
    record_id: int,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve one persisted record with JSON fields decoded."""
    initialize_database(db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        row = conn.execute(
            "SELECT * FROM processed_records WHERE id = ?",
            (int(record_id),),
        ).fetchone()

    if row is None:
        return None

    result = dict(row)

    json_fields = {
        "fields_json": "fields",
        "confidence_json": "segment_confidences",
        "route_reasons_json": "route_reasons",
        "failed_rules_json": "failed_rules",
        "conflicts_json": "conflicts",
        "evidence_json": "evidence",
        "record_json": "record",
    }

    for column, output_key in json_fields.items():
        raw_value = result.pop(column)
        result[output_key] = json.loads(raw_value or "{}")

    return result


def queue_batch_files(file_paths, db_path=DEFAULT_DB_PATH):
    """Register files as QUEUED without resetting existing states."""
    initialize_database(db_path)

    paths = [str(Path(path)) for path in file_paths]

    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO batch_files (
                file_path,
                batch_status
            )
            VALUES (?, 'QUEUED')
            """,
            [(path,) for path in paths],
        )


def get_batch_files(
    db_path=DEFAULT_DB_PATH,
    status: Optional[str] = None,
):
    """List batch files, optionally filtered by batch status."""
    if status is not None and status not in BATCH_STATUSES:
        raise ValueError(f"Invalid batch status: {status}")

    initialize_database(db_path)

    query = "SELECT * FROM batch_files"
    params = ()

    if status is not None:
        query += " WHERE batch_status = ?"
        params = (status,)

    query += " ORDER BY id"

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    return [dict(row) for row in rows]


def update_batch_file(
    file_path: str | Path,
    status: str,
    failure_reason: Optional[str] = None,
    input_hash: Optional[str] = None,
    processed_record_id: Optional[int] = None,
    db_path=DEFAULT_DB_PATH,
):
    """Update one batch file's state and processing result."""
    if status not in BATCH_STATUSES:
        raise ValueError(f"Invalid batch status: {status}")

    initialize_database(db_path)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE batch_files
            SET batch_status = ?,
                failure_reason = ?,
                input_hash = ?,
                processed_record_id = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE file_path = ?
            """,
            (
                status,
                failure_reason,
                input_hash,
                processed_record_id,
                str(Path(file_path)),
            ),
        )

        if cursor.rowcount != 1:
            raise ValueError(
                f"Batch file not registered: {file_path}"
            )


def retry_failed_batch_files(
    file_paths=None,
    db_path=DEFAULT_DB_PATH,
):
    """Move FAILED files back to QUEUED.

    If file_paths is supplied, only matching files are retried.
    Returns the number of files reset.
    """
    initialize_database(db_path)

    with sqlite3.connect(db_path) as conn:
        if file_paths is None:
            cursor = conn.execute(
                """
                UPDATE batch_files
                SET batch_status = 'QUEUED',
                    failure_reason = NULL,
                    input_hash = NULL,
                    processed_record_id = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE batch_status = 'FAILED'
                """
            )
        else:
            paths = [str(Path(path)) for path in file_paths]

            if not paths:
                return 0

            placeholders = ",".join("?" for _ in paths)

            cursor = conn.execute(
                f"""
                UPDATE batch_files
                SET batch_status = 'QUEUED',
                    failure_reason = NULL,
                    input_hash = NULL,
                    processed_record_id = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE batch_status = 'FAILED'
                  AND file_path IN ({placeholders})
                """,
                paths,
            )

        return cursor.rowcount


def save_segment_evidence(
    segment_id: int,
    *,
    conflicts=None,
    evidence=None,
    pass_source=None,
    db_path=DEFAULT_DB_PATH,
):
    """Save evidence associated with an existing audio segment."""
    if pass_source not in (None, "raw", "preprocessed"):
        raise ValueError(
            "pass_source must be raw, preprocessed, or None"
        )

    initialize_database(db_path)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE audio_segments
            SET conflicts_json = ?,
                evidence_json = ?,
                pass_source = ?
            WHERE id = ?
            """,
            (
                _json(conflicts or []),
                _json(evidence or {}),
                pass_source,
                int(segment_id),
            ),
        )

        if cursor.rowcount != 1:
            raise ValueError(f"Unknown segment id: {segment_id}")


def get_segment_evidence(
    segment_id: int,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve evidence associated with an audio segment."""
    initialize_database(db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        row = conn.execute(
            """
            SELECT conflicts_json, evidence_json, pass_source
            FROM audio_segments
            WHERE id = ?
            """,
            (int(segment_id),),
        ).fetchone()

    if row is None:
        return None

    return {
        "conflicts": json.loads(row["conflicts_json"] or "[]"),
        "evidence": json.loads(row["evidence_json"] or "{}"),
        "pass_source": row["pass_source"],
    }


def get_conflict_segments(
    lecture_id: str,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve audio segments with recorded conflicts."""
    initialize_database(db_path)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT *
            FROM audio_segments
            WHERE lecture_id = ?
              AND conflicts_json IS NOT NULL
              AND conflicts_json NOT IN ('[]', '')
            ORDER BY start
            """,
            (lecture_id,),
        ).fetchall()

    result = []

    for row in rows:
        item = dict(row)
        item["conflicts"] = json.loads(
            item.pop("conflicts_json") or "[]"
        )
        item["evidence"] = json.loads(
            item.pop("evidence_json") or "{}"
        )
        result.append(item)

    return result


__all__ = [
    "DEFAULT_DB_PATH",
    "VALID_REVIEW_STATUSES",
    "BATCH_STATUSES",
    "initialize_database",
    "save_lecture",
    "get_lectures",
    "get_segments",
    "get_review_segments",
    "get_audio_slice_path",
    "update_segment_review",
    "save_segment_evidence",
    "get_segment_evidence",
    "get_conflict_segments",
    "hash_input_file",
    "save_processed_record",
    "get_processed_record",
    "queue_batch_files",
    "get_batch_files",
    "update_batch_file",
    "retry_failed_batch_files",
]
