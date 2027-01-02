import sys

import batch
from src.db.storage import get_batch_files


def test_corrupted_file_does_not_stop_batch(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    first = input_dir / "01_valid.txt"
    corrupted = input_dir / "02_corrupted.txt"
    last = input_dir / "03_valid.txt"

    first.write_text("First valid lecture", encoding="utf-8")
    corrupted.write_bytes(b"\xff\xfe\xfa")
    last.write_text("Last valid lecture", encoding="utf-8")

    db = tmp_path / "batch.db"

    def fake_process_record(input_path, **kwargs):
        try:
            input_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return {
                "lecture_id": input_path.stem,
                "audio_file": input_path.name,
                "status": "error",
                "error": "Invalid UTF-8 input",
            }

        return {
            "lecture_id": input_path.stem,
            "audio_file": input_path.name,
            "status": "success",
            "template": "audio_lecture_v1",
            "route": "AUTO_ACCEPT",
            "route_reasons": [],
            "extracted_information": {
                "topic": "Test lecture",
                "keywords": [],
            },
            "conflicts": [],
            "segments": [],
        }

    monkeypatch.setattr(batch, "process_record", fake_process_record)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch.py",
            str(input_dir),
            "--db", str(db),
            "--output-dir", str(tmp_path / "outputs"),
            "--workers", "1",
            "--no-nlp",
        ],
    )

    batch.main()

    rows = get_batch_files(db)
    statuses = {
        row["file_path"]: row["batch_status"]
        for row in rows
    }

    assert statuses[str(first)] == "DONE"
    assert statuses[str(corrupted)] == "FAILED"
    assert statuses[str(last)] == "DONE"
    assert len(rows) == 3
def test_restart_processes_only_queued_files(tmp_path, monkeypatch):
    import sys
    from src.db.storage import (
        queue_batch_files,
        update_batch_file,
    )

    input_dir = tmp_path / "input"
    input_dir.mkdir()

    done_file = input_dir / "already_done.txt"
    queued_file = input_dir / "still_queued.txt"

    done_file.write_text("Already processed", encoding="utf-8")
    queued_file.write_text("Needs processing", encoding="utf-8")

    db = tmp_path / "batch.db"

    queue_batch_files([done_file, queued_file], db)
    update_batch_file(done_file, "DONE", db_path=db)

    processed = []

    def fake_process_record(input_path, **kwargs):
        processed.append(input_path.name)
        return {
            "lecture_id": input_path.stem,
            "audio_file": input_path.name,
            "status": "success",
            "template": "audio_lecture_v1",
            "route": "AUTO_ACCEPT",
            "route_reasons": [],
            "extracted_information": {
                "topic": "Test lecture",
                "keywords": [],
            },
            "conflicts": [],
            "segments": [],
        }

    monkeypatch.setattr(batch, "process_record", fake_process_record)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch.py",
            str(input_dir),
            "--db", str(db),
            "--output-dir", str(tmp_path / "outputs"),
            "--workers", "1",
            "--no-nlp",
        ],
    )

    batch.main()

    assert processed == ["still_queued.txt"]

    statuses = {
        row["file_path"]: row["batch_status"]
        for row in get_batch_files(db)
    }
    assert statuses[str(done_file)] == "DONE"
    assert statuses[str(queued_file)] == "DONE"

def test_same_file_submitted_twice_creates_one_record(tmp_path):
    from src.db.storage import (
        queue_batch_files,
        get_batch_files,
        save_processed_record,
    )

    db = tmp_path / "batch.db"
    source = tmp_path / "lecture.txt"
    source.write_text("A test lecture", encoding="utf-8")

    # Submitting the same path twice must create one queue entry.
    queue_batch_files([source, source], db)

    rows = get_batch_files(db)
    assert len(rows) == 1
    assert rows[0]["batch_status"] == "QUEUED"

    record = {
        "lecture_id": "lecture",
        "audio_file": "lecture.txt",
        "status": "success",
        "template": "audio_lecture_v1",
        "route": "AUTO_ACCEPT",
        "route_reasons": [],
        "extracted_information": {
            "topic": "Test lecture",
            "keywords": [],
        },
        "conflicts": [],
        "segments": [],
    }

    first = save_processed_record(source, record, db)
    second = save_processed_record(source, record, db)

    assert first["inserted"] is True
    assert second["inserted"] is False
    assert first["record_id"] == second["record_id"]
