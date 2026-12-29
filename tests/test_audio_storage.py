import sqlite3
import pytest

from src.audio.storage import (
    initialize_database,
    save_lecture,
    get_segments,
    get_audio_slice_path,
)
from src.schema import (
    AcousticStats,
    LectureOutput,
    ModelMetadata,
    Segment,
)


def make_lecture():
    return LectureOutput(
        lecture_id="lecture_01",
        audio_file="data/raw/en/lecture_01.wav",
        preprocessed=True,
        detected_language="en",
        language_probability=0.98,
        model_metadata=ModelMetadata(
            model_name="small",
            device="cpu",
            compute_type="int8",
            beam_size=5,
            vad_filter=True,
            language_mode="auto",
            duration_sec=120.0,
        ),
        segments=[
            Segment(
                start=0.5,
                end=4.2,
                text="Medical engineering lecture.",
                acoustic_stats=AcousticStats(
                    rms_volume=0.12,
                    estimated_snr_db=18.5,
                    clipping_ratio=0.001,
                    quality_score=0.85,
                ),
                audio_slice_path="temp/audio_slices/lecture_01/segment_000.wav",
                zcr=0.04,
                speech_rate_wps=2.7,
                avg_logprob=-0.2,
                no_speech_prob=0.01,
                compression_ratio=1.1,
                status="accepted",
                language="en",
                is_code_switched=False,
            ),
            Segment(
                start=5.0,
                end=8.0,
                text="Second segment.",
            ),
        ],
    )


def test_initialize_database_creates_tables(tmp_path):
    db_path = tmp_path / "test.db"

    initialize_database(db_path)

    with sqlite3.connect(db_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

    assert "lectures" in tables
    assert "audio_segments" in tables


def test_save_and_retrieve_lecture_segments(tmp_path):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)

    lecture = make_lecture()
    save_lecture(lecture, db_path)

    segments = get_segments("lecture_01", db_path)

    assert len(segments) == 2
    assert segments[0]["text"] == "Medical engineering lecture."
    assert segments[0]["status"] == "accepted"
    assert segments[0]["quality_score"] == 0.85
    assert segments[1]["audio_slice_path"] is None


def test_retrieve_audio_slice_path(tmp_path):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)

    save_lecture(make_lecture(), db_path)

    path = get_audio_slice_path("lecture_01", 0, db_path)

    assert path == (
        "temp/audio_slices/lecture_01/segment_000.wav"
    )


def test_missing_audio_slice_returns_none(tmp_path):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)

    save_lecture(make_lecture(), db_path)

    assert get_audio_slice_path("lecture_01", 1, db_path) is None
    assert get_audio_slice_path("unknown", 0, db_path) is None


def test_saving_again_replaces_old_segments(tmp_path):
    db_path = tmp_path / "test.db"
    initialize_database(db_path)

    lecture = make_lecture()
    save_lecture(lecture, db_path)

    lecture.segments = [
        Segment(
            start=10.0,
            end=12.0,
            text="Updated segment.",
        )
    ]
    save_lecture(lecture, db_path)

    segments = get_segments("lecture_01", db_path)

    assert len(segments) == 1
    assert segments[0]["text"] == "Updated segment."
    assert segments[0]["segment_index"] == 0

def test_save_lecture_with_empty_segments(tmp_path):
    db_path = tmp_path / "empty.db"
    initialize_database(db_path)
    lecture = make_lecture()
    lecture.segments = []

    save_lecture(lecture, db_path)

    assert get_segments("lecture_01", db_path) == []


def test_save_and_retrieve_large_segment_collection(tmp_path):
    db_path = tmp_path / "large.db"
    initialize_database(db_path)
    lecture = make_lecture()

    lecture.segments = [
        Segment(
            start=float(i * 2),
            end=float(i * 2 + 1),
            text=f"Lecture segment number {i}",
        )
        for i in range(250)
    ]

    save_lecture(lecture, db_path)
    segments = get_segments("lecture_01", db_path)

    assert len(segments) == 250
    assert segments[0]["text"] == "Lecture segment number 0"
    assert segments[249]["text"] == "Lecture segment number 249"


def test_storage_preserves_unicode_transcript(tmp_path):
    db_path = tmp_path / "unicode.db"
    initialize_database(db_path)
    lecture = make_lecture()
    lecture.segments = [
        Segment(
            start=0.0,
            end=3.0,
            text="\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e \u2014 \u0928\u092e\u0942\u0928\u093e \u0935\u094d\u092f\u093e\u0916\u094d\u092f\u093e\u0928",
            language="hi",
        )
    ]

    save_lecture(lecture, db_path)
    segments = get_segments("lecture_01", db_path)

    assert segments[0]["text"] == "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e \u2014 \u0928\u092e\u0942\u0928\u093e \u0935\u094d\u092f\u093e\u0916\u094d\u092f\u093e\u0928"


def test_update_segment_rejects_invalid_review_status(tmp_path):
    from src.audio.storage import update_segment_review

    db_path = tmp_path / "invalid_status.db"
    initialize_database(db_path)
    save_lecture(make_lecture(), db_path)

    with pytest.raises(ValueError, match="Invalid status"):
        update_segment_review(
            "lecture_01",
            0,
            "Corrected transcript",
            status="invalid_status",
            db_path=db_path,
        )


def test_update_segment_rejects_missing_segment(tmp_path):
    from src.audio.storage import update_segment_review

    db_path = tmp_path / "missing_segment.db"
    initialize_database(db_path)
    save_lecture(make_lecture(), db_path)

    with pytest.raises(ValueError, match="not found"):
        update_segment_review(
            "lecture_01",
            999,
            "Corrected transcript",
            status="verified",
            db_path=db_path,
        )
