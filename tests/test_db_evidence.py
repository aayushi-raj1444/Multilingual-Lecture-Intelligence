import sqlite3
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
