
import json
import sqlite3
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


DEFAULT_DB_PATH = Path("data") / "nebula.db"

VALID_REVIEW_STATUSES = {
    "pending",
    "needs_review",
    "accepted",
    "verified",
}


def _connect(db_path: Union[str, Path]) -> sqlite3.Connection:
    """Create a database connection with foreign-key support."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> None:
    """Create tables and safely migrate existing databases."""
    with _connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS lectures (
                lecture_id TEXT PRIMARY KEY,
                audio_file TEXT NOT NULL,
                preprocessed INTEGER NOT NULL DEFAULT 0,
                detected_language TEXT,
                language_probability REAL,
                status TEXT NOT NULL,
                error TEXT,

                model_name TEXT,
                device TEXT,
                compute_type TEXT,
                beam_size INTEGER,
                vad_filter INTEGER,
                language_mode TEXT,
                duration_sec REAL
            );

            CREATE TABLE IF NOT EXISTS audio_segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lecture_id TEXT NOT NULL,
                segment_index INTEGER NOT NULL,

                start REAL NOT NULL,
                end REAL NOT NULL,
                text TEXT,
                audio_slice_path TEXT,

                rms_volume REAL,
                estimated_snr_db REAL,
                clipping_ratio REAL,
                quality_score REAL,

                zcr REAL,
                speech_rate_wps REAL,

                avg_logprob REAL,
                no_speech_prob REAL,
                compression_ratio REAL,

                status TEXT NOT NULL DEFAULT 'pending',
                flag_reason TEXT,
                terminology_suggestions TEXT NOT NULL DEFAULT '[]',
                language TEXT,
                is_code_switched INTEGER,

                FOREIGN KEY (lecture_id)
                    REFERENCES lectures (lecture_id)
                    ON DELETE CASCADE,

                UNIQUE (lecture_id, segment_index)
            );

            CREATE INDEX IF NOT EXISTS idx_segments_lecture
            ON audio_segments (lecture_id, segment_index);
            """
        )

        # Migrate older databases where text was NOT NULL.
        table_info = connection.execute(
            "PRAGMA table_info(audio_segments)"
        ).fetchall()

        text_col = next(
            (row for row in table_info if row["name"] == "text"),
            None,
        )

        if text_col is not None and text_col["notnull"] == 1:
            ddl_row = connection.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE type='table' AND name='audio_segments'"
            ).fetchone()

            if ddl_row is not None and ddl_row["sql"]:
                old_sql = ddl_row["sql"]

                renamed_sql = re.sub(
                    r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"'\[]?audio_segments[\"'\]]?",
                    "CREATE TABLE audio_segments_new",
                    old_sql,
                    count=1,
                    flags=re.IGNORECASE,
                )

                new_sql = re.sub(
                    r"(\btext\s+TEXT)\s+NOT\s+NULL\b",
                    r"\1",
                    renamed_sql,
                    count=1,
                    flags=re.IGNORECASE,
                )

                if renamed_sql != old_sql and new_sql != renamed_sql:
                    col_names = [row["name"] for row in table_info]
                    quoted_cols = ", ".join(f'"{c}"' for c in col_names)

                    connection.execute(
                        "DROP TABLE IF EXISTS audio_segments_new"
                    )
                    connection.execute(new_sql)

                    connection.execute(
                        f"INSERT INTO audio_segments_new ({quoted_cols}) "
                        f"SELECT {quoted_cols} FROM audio_segments"
                    )

                    connection.execute("DROP TABLE audio_segments")

                    connection.execute(
                        "ALTER TABLE audio_segments_new "
                        "RENAME TO audio_segments"
                    )

                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS idx_segments_lecture "
                        "ON audio_segments (lecture_id, segment_index)"
                    )

        # Safely add missing columns to older databases.
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(audio_segments)"
            ).fetchall()
        }

        if "terminology_suggestions" not in columns:
            connection.execute(
                """
                ALTER TABLE audio_segments
                ADD COLUMN terminology_suggestions TEXT NOT NULL DEFAULT '[]'
                """
            )

        if "audio_slice_path" not in columns:
            connection.execute(
                """
                ALTER TABLE audio_segments
                ADD COLUMN audio_slice_path TEXT
                """
            )


def save_lecture(
    result: Any,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> None:
    """
    Save lecture metadata and all its segments.

    Re-saving a lecture replaces its previous segment records.
    Audio slice files themselves are not deleted or modified.
    """
    metadata = result.model_metadata

    with _connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO lectures (
                lecture_id, audio_file, preprocessed,
                detected_language, language_probability,
                status, error,
                model_name, device, compute_type,
                beam_size, vad_filter, language_mode, duration_sec
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lecture_id) DO UPDATE SET
                audio_file = excluded.audio_file,
                preprocessed = excluded.preprocessed,
                detected_language = excluded.detected_language,
                language_probability = excluded.language_probability,
                status = excluded.status,
                error = excluded.error,
                model_name = excluded.model_name,
                device = excluded.device,
                compute_type = excluded.compute_type,
                beam_size = excluded.beam_size,
                vad_filter = excluded.vad_filter,
                language_mode = excluded.language_mode,
                duration_sec = excluded.duration_sec
            """,
            (
                result.lecture_id,
                str(result.audio_file),
                int(bool(result.preprocessed)),
                result.detected_language,
                result.language_probability,
                result.status,
                result.error,
                metadata.model_name if metadata else None,
                metadata.device if metadata else None,
                metadata.compute_type if metadata else None,
                metadata.beam_size if metadata else None,
                int(metadata.vad_filter) if metadata else None,
                metadata.language_mode if metadata else None,
                metadata.duration_sec if metadata else None,
            ),
        )

        connection.execute(
            "DELETE FROM audio_segments WHERE lecture_id = ?",
            (result.lecture_id,),
        )

        segment_rows = []

        for index, segment in enumerate(result.segments):
            stats = segment.acoustic_stats
            suggestions = getattr(
                segment, "terminology_suggestions", []
            ) or []

            segment_rows.append(
                (
                    result.lecture_id,
                    index,
                    segment.start,
                    segment.end,
                    segment.text,
                    str(segment.audio_slice_path)
                    if segment.audio_slice_path
                    else None,
                    stats.rms_volume if stats else None,
                    stats.estimated_snr_db if stats else None,
                    stats.clipping_ratio if stats else None,
                    stats.quality_score if stats else None,
                    segment.zcr,
                    segment.speech_rate_wps,
                    segment.avg_logprob,
                    segment.no_speech_prob,
                    segment.compression_ratio,
                    segment.status,
                    segment.flag_reason,
                    json.dumps(suggestions, ensure_ascii=False),
                    segment.language,
                    (
                        int(segment.is_code_switched)
                        if segment.is_code_switched is not None
                        else None
                    ),
                )
            )

        if segment_rows:
            connection.executemany(
                """
                INSERT INTO audio_segments (
                    lecture_id, segment_index,
                    start, end, text, audio_slice_path,
                    rms_volume, estimated_snr_db,
                    clipping_ratio, quality_score,
                    zcr, speech_rate_wps,
                    avg_logprob, no_speech_prob, compression_ratio,
                    status, flag_reason, terminology_suggestions,
                    language, is_code_switched
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                segment_rows,
            )


def _deserialize_segment_row(row: sqlite3.Row) -> Dict[str, Any]:
    """Convert a database row into a dictionary with parsed suggestions."""
    item = dict(row)

    try:
        item["terminology_suggestions"] = json.loads(
            item.get("terminology_suggestions") or "[]"
        )
    except (json.JSONDecodeError, TypeError):
        item["terminology_suggestions"] = []

    return item


def get_lectures(
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return all stored lectures for the review interface."""
    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM lectures
            ORDER BY lecture_id
            """
        ).fetchall()

    return [dict(row) for row in rows]


def get_segments(
    lecture_id: str,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Retrieve a lecture's segments in chronological order."""
    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM audio_segments
            WHERE lecture_id = ?
            ORDER BY segment_index
            """,
            (lecture_id,),
        ).fetchall()

    return [_deserialize_segment_row(row) for row in rows]


def get_review_segments(
    lecture_id: Optional[str] = None,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """Retrieve flagged segments, optionally filtered by lecture."""
    query = """
        SELECT
            audio_segments.*,
            lectures.audio_file,
            lectures.detected_language
        FROM audio_segments
        JOIN lectures
            ON audio_segments.lecture_id = lectures.lecture_id
        WHERE audio_segments.status = 'needs_review'
    """

    params = ()

    if lecture_id is not None:
        query += " AND audio_segments.lecture_id = ?"
        params = (lecture_id,)

    query += """
        ORDER BY audio_segments.lecture_id,
                 audio_segments.segment_index
    """

    with _connect(db_path) as connection:
        rows = connection.execute(query, params).fetchall()

    return [_deserialize_segment_row(row) for row in rows]


def get_audio_slice_path(
    lecture_id: str,
    segment_index: int,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> Optional[str]:
    """Retrieve the saved WAV path for one segment."""
    with _connect(db_path) as connection:
        row = connection.execute(
            """
            SELECT audio_slice_path
            FROM audio_segments
            WHERE lecture_id = ? AND segment_index = ?
            """,
            (lecture_id, segment_index),
        ).fetchone()

    return row["audio_slice_path"] if row else None


def update_segment_review(
    lecture_id: str,
    segment_index: int,
    corrected_text: str,
    status: str = "verified",
    flag_reason: Optional[str] = None,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> None:
    """
    Save a reviewer's corrected transcript and decision.

    Approved/verified segments have their old flag reason cleared.
    """
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid status '{status}'. "
            f"Allowed values: {sorted(VALID_REVIEW_STATUSES)}"
        )

    corrected_text = corrected_text.strip()

    if not corrected_text:
        raise ValueError("Corrected transcript cannot be empty.")

    with _connect(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE audio_segments
            SET
                text = ?,
                status = ?,
                flag_reason = ?
            WHERE lecture_id = ?
              AND segment_index = ?
            """,
            (
                corrected_text,
                status,
                None if status in {"accepted", "verified"} else flag_reason,
                lecture_id,
                segment_index,
            ),
        )

        if cursor.rowcount == 0:
            raise ValueError(
                f"Segment {segment_index} not found "
                f"for lecture '{lecture_id}'."
            )
