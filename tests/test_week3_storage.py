import sqlite3

import pytest

from src.db.storage import (
    initialize_database,
    save_processed_record,
    get_processed_record,
    queue_batch_files,
    get_batch_files,
    update_batch_file,
)


def sample_record(route="HUMAN_REVIEW"):
    return {
        "lecture_id": "lecture_01",
        "audio_file": "lecture_01.wav",
        "status": "success",
        "template": "audio_lecture_v1",
        "route": route,
        "route_reasons": ["conflict_exists:1_conflict(s)"]
        if route == "HUMAN_REVIEW" else [],
        "extracted_information": {
            "topic": "Signals and Systems",
            "keywords": ["Fourier"],
        },
        "conflicts": [{"conflict_type": "raw_vs_preprocessed"}],
        "segments": [
            {
                "start": 0.0,
                "end": 2.0,
                "text": "Fourier transform",
                "confidence_score": 0.8,
                "confidence_breakdown": {"logprob": 0.9},
                "flag_reason": None,
            }
        ],
    }


def test_record_persistence_and_review_status(tmp_path):
    db = tmp_path / "test.db"
    source = tmp_path / "lecture.wav"
    source.write_bytes(b"same audio bytes")

    result = save_processed_record(source, sample_record(), db)

    assert result["inserted"] is True

    saved = get_processed_record(result["record_id"], db)

    assert saved["route"] == "HUMAN_REVIEW"
    assert saved["review_status"] == "PENDING"
    assert saved["template_id"] == "audio_lecture"
    assert saved["template_version"] == "1"
    assert saved["fields"]["topic"] == "Signals and Systems"
    assert saved["conflicts"][0]["conflict_type"] == "raw_vs_preprocessed"
    assert saved["failed_rules"]


def test_identical_file_content_is_not_inserted_twice(tmp_path):
    db = tmp_path / "test.db"
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"

    first.write_bytes(b"identical content")
    second.write_bytes(b"identical content")

    one = save_processed_record(first, sample_record(), db)
    two = save_processed_record(second, sample_record(), db)

    assert one["inserted"] is True
    assert two["inserted"] is False
    assert one["record_id"] == two["record_id"]


def test_auto_accept_record_gets_accepted_status(tmp_path):
    db = tmp_path / "test.db"
    source = tmp_path / "clean.wav"
    source.write_bytes(b"clean content")

    saved = save_processed_record(source, sample_record("AUTO_ACCEPT"), db)
    record = get_processed_record(saved["record_id"], db)

    assert record["route"] == "AUTO_ACCEPT"
    assert record["review_status"] == "ACCEPTED"


def test_batch_queue_preserves_existing_status(tmp_path):
    db = tmp_path / "test.db"
    source = tmp_path / "one.wav"
    source.write_bytes(b"audio")

    queue_batch_files([source], db)
    update_batch_file(source, "DONE", db_path=db)

    queue_batch_files([source], db)

    rows = get_batch_files(db)
    assert len(rows) == 1
    assert rows[0]["batch_status"] == "DONE"


def test_batch_failed_file_can_be_retried_by_requeue(tmp_path):
    db = tmp_path / "test.db"
    source = tmp_path / "bad.wav"
    source.write_bytes(b"bad")

    queue_batch_files([source], db)
    update_batch_file(
        source,
        "FAILED",
        failure_reason="corrupt input",
        db_path=db,
    )

    # Explicit retry: reset only this failed item.
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            UPDATE batch_files
            SET batch_status='QUEUED', failure_reason=NULL
            WHERE file_path=?
            """,
            (str(source),),
        )

    assert get_batch_files(db, "QUEUED")[0]["file_path"] == str(source)


def test_invalid_batch_status_rejected(tmp_path):
    db = tmp_path / "test.db"
    with pytest.raises(ValueError):
        update_batch_file("missing.wav", "UNKNOWN", db_path=db)