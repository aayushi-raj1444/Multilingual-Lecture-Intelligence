import json
import sqlite3
import pytest
from src.db.storage import initialize_database, save_segment_evidence, get_segment_evidence

def test_week3_evidence_migration_and_roundtrip(tmp_path):
    db = tmp_path / "nebula.sqlite"
    initialize_database(db)
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO lectures (lecture_id, audio_file, preprocessed, status) VALUES ('L1', 'L1.wav', 0, 'pending')"
        )
        conn.execute(
            "INSERT INTO audio_segments (lecture_id, segment_index, start, end, text) VALUES ('L1', 0, 1.0, 2.0, 'raw text')"
        )
        segment_id = conn.execute(
            "SELECT id FROM audio_segments WHERE lecture_id='L1'"
        ).fetchone()[0]
    conflicts = [{"type": "transcript_mismatch", "raw": "A", "preprocessed": "B"}]
    evidence = {"raw_confidence": 0.72, "preprocessed_confidence": 0.61}
    save_segment_evidence(segment_id, conflicts=conflicts, evidence=evidence,
                          pass_source="raw", db_path=db)
    saved = get_segment_evidence(segment_id, db_path=db)
    assert saved == {"conflicts": conflicts, "evidence": evidence, "pass_source": "raw"}

def test_unknown_segment_is_rejected(tmp_path):
    db = tmp_path / "nebula.sqlite"
    initialize_database(db)
    try:
        save_segment_evidence(999, db_path=db)
    except ValueError as exc:
        assert "Unknown segment" in str(exc)
    else:
        raise AssertionError("Expected unknown segment to fail")
import pytest

def test_database_initialization_is_idempotent(tmp_path):
    db = tmp_path / "idempotent.sqlite"

    initialize_database(db)
    initialize_database(db)

    with sqlite3.connect(db) as conn:
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(audio_segments)")
        }

    assert {"conflicts_json", "evidence_json", "pass_source"} <= columns


def test_invalid_pass_source_is_rejected(tmp_path):
    db = tmp_path / "invalid_source.sqlite"

    with pytest.raises(ValueError, match="pass_source"):
        save_segment_evidence(1, pass_source="unknown", db_path=db)


def test_unicode_evidence_roundtrip(tmp_path):
    db = tmp_path / "unicode_evidence.sqlite"
    initialize_database(db)

    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO lectures "
            "(lecture_id, audio_file, preprocessed, status) "
            "VALUES ('L2', 'L2.wav', 0, 'pending')"
        )
        conn.execute(
            "INSERT INTO audio_segments "
            "(lecture_id, segment_index, start, end, text) "
            "VALUES ('L2', 0, 0.0, 2.0, 'Hindi lecture')"
        )
        segment_id = conn.execute(
            "SELECT id FROM audio_segments WHERE lecture_id='L2'"
        ).fetchone()[0]

    conflicts = [{"type": "language", "text": "\u0928\u092e\u0938\u094d\u0924\u0947"}]
    evidence = {"note": "\u0939\u093f\u0928\u094d\u0926\u0940", "confidence": 0.95}

    save_segment_evidence(
        segment_id,
        conflicts=conflicts,
        evidence=evidence,
        pass_source="preprocessed",
        db_path=db,
    )

    saved = get_segment_evidence(segment_id, db_path=db)

    assert saved["conflicts"] == conflicts
    assert saved["evidence"] == evidence
    assert saved["pass_source"] == "preprocessed"


def test_get_conflict_segments_returns_only_conflicted_rows(tmp_path):
    from src.db.storage import get_conflict_segments

    db = tmp_path / "conflicts.sqlite"
    initialize_database(db)

    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO lectures "
            "(lecture_id, audio_file, preprocessed, status) "
            "VALUES ('L3', 'L3.wav', 0, 'pending')"
        )
        conn.execute(
            "INSERT INTO audio_segments "
            "(lecture_id, segment_index, start, end, text) "
            "VALUES ('L3', 0, 0.0, 2.0, 'conflicted')"
        )
        conn.execute(
            "INSERT INTO audio_segments "
            "(lecture_id, segment_index, start, end, text) "
            "VALUES ('L3', 1, 2.0, 4.0, 'normal')"
        )
        ids = [
            row[0] for row in conn.execute(
                "SELECT id FROM audio_segments WHERE lecture_id='L3' ORDER BY segment_index"
            )
        ]

    save_segment_evidence(
        ids[0],
        conflicts=[{"type": "transcript_mismatch"}],
        evidence={"confidence": 0.7},
        db_path=db,
    )

    results = get_conflict_segments("L3", db_path=db)

    assert len(results) == 1
    assert results[0]["id"] == ids[0]
    assert results[0]["conflicts"] == [{"type": "transcript_mismatch"}]
    assert results[0]["evidence"] == {"confidence": 0.7}


def test_corrupted_database_is_rejected_without_overwriting(tmp_path):
    db = tmp_path / "corrupted.sqlite"
    corrupted_content = b"This is not a valid SQLite database"
    db.write_bytes(corrupted_content)

    with pytest.raises(sqlite3.DatabaseError):
        initialize_database(db)

    assert db.read_bytes() == corrupted_content


def test_missing_segment_evidence_returns_none(tmp_path):
    db = tmp_path / "missing_segment.sqlite"
    initialize_database(db)

    assert get_segment_evidence(999, db_path=db) is None


def test_malformed_evidence_json_raises_clear_error(tmp_path):
    db = tmp_path / "malformed.sqlite"
    initialize_database(db)

    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO lectures "
            "(lecture_id, audio_file, preprocessed, status) "
            "VALUES ('L4', 'L4.wav', 0, 'pending')"
        )
        conn.execute(
            "INSERT INTO audio_segments "
            "(lecture_id, segment_index, start, end, text, evidence_json) "
            "VALUES ('L4', 0, 0.0, 2.0, 'test', '{invalid json')"
        )
        segment_id = conn.execute(
            "SELECT id FROM audio_segments WHERE lecture_id='L4'"
        ).fetchone()[0]

    with pytest.raises(json.JSONDecodeError):
        get_segment_evidence(segment_id, db_path=db)
