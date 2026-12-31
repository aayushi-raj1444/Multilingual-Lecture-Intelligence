import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

import pipeline
from src.eval.evaluate import evaluate, extract_hypothesis, normalize_text
from src.schema import (
    AcousticStats,
    LectureOutput,
    ModelMetadata,
    Segment,
)


# ---------------------------------------------------------------------------
# Helper: Lightweight fake Whisper model so tests run fast without 500MB weights
# ---------------------------------------------------------------------------
class FakeWhisperModel:
    def __init__(self, text: str = "fourier transform in frequency domain", lang: str = "en"):
        self.text = text
        self.lang = lang

    def transcribe(self, waveform, language=None, beam_size=5, vad_filter=True):
        seg = SimpleNamespace(
            start=0.0,
            end=2.5,
            text=f" {self.text} ",
            avg_logprob=-0.25,
            no_speech_prob=0.02,
            compression_ratio=1.15,
        )
        info = SimpleNamespace(
            language=self.lang,
            language_probability=0.985,
            duration=2.5,
        )
        return iter([seg]), info


# ===========================================================================
# 1. SCHEMA TESTS (src/schema.py)
# ===========================================================================
def test_schema_valid_lecture_output_roundtrip():
    """Valid LectureOutput with nested models serializes and parses cleanly."""
    output = LectureOutput(
        lecture_id="S01",
        audio_file="S01.wav",
        preprocessed=True,
        detected_language="en",
        language_probability=0.99,
        model_metadata=ModelMetadata(
            model_name="small",
            device="cpu",
            compute_type="int8",
            beam_size=5,
            vad_filter=True,
            duration_sec=12.4,
        ),
        acoustic_stats=AcousticStats(
            rms_volume=0.08,
            estimated_snr_db=18.5,
            clipping_ratio=0.0,
        ),
        segments=[
            Segment(
                start=0.0,
                end=3.2,
                text="signals and systems",
                avg_logprob=-0.2,
                no_speech_prob=0.01,
                compression_ratio=1.1,
            )
        ],
    )

    json_str = output.model_dump_json()
    reloaded = LectureOutput.model_validate_json(json_str)

    assert reloaded.lecture_id == "S01"
    assert reloaded.detected_language == "en"
    assert reloaded.status == "success"
    assert reloaded.segments[0].status == "pending"
    assert reloaded.extracted_information.keywords == []
    assert reloaded.acoustic_stats.estimated_snr_db == 18.5


def test_schema_error_output_is_valid():
    """Error fallback JSON passes Pydantic validation without requiring segments."""
    err = LectureOutput(
        lecture_id="bad_clip",
        audio_file="bad_clip.wav",
        status="error",
        error="Corrupted header",
    )
    assert err.status == "error"
    assert err.error == "Corrupted header"
    assert err.segments == []
    assert err.detected_language is None


def test_schema_rejects_invalid_probability_and_timestamps():
    """Pydantic rejects out-of-range probabilities, negative timestamps, and bad statuses."""
    with pytest.raises(ValidationError):
        LectureOutput(
            lecture_id="S02",
            audio_file="S02.wav",
            language_probability=1.5,  # Must be <= 1.0
        )

    with pytest.raises(ValidationError):
        Segment(start=-0.5, end=2.0, text="negative start time")

    with pytest.raises(ValidationError):
        LectureOutput(
            lecture_id="S03",
            audio_file="S03.wav",
            status="crashed",  # Only 'success' or 'error' allowed
        )


# ===========================================================================
# 2. EVALUATOR TESTS (src/eval/evaluate.py)
# ===========================================================================
def test_normalize_text_preserves_multilingual_scripts():
    """Normalization lowercases English, strips punctuation, and keeps Hindi/Gujarati."""
    assert normalize_text("  Hello,  WORLD!! ") == "hello world"
    assert normalize_text("सिग्नल और मॉड्यूलेशन!") == "सिग्नल और मॉड्यूलेशन"
    assert normalize_text("નમસ્તે, ગુજરાતી!") == "નમસ્તે ગુજરાતી"


def test_extract_hypothesis_handles_success_error_and_bad_json(tmp_path: Path):
    """extract_hypothesis joins segments on success and returns None on errors."""
    ok_file = tmp_path / "ok.json"
    ok_file.write_text(
        json.dumps({
            "status": "success",
            "segments": [{"text": "hello world"}, {"text": "test clip"}],
        }),
        encoding="utf-8",
    )
    text, note = extract_hypothesis(ok_file)
    assert text == "hello world test clip"
    assert note == "ok"

    err_file = tmp_path / "err.json"
    err_file.write_text(
        json.dumps({"status": "error", "error": "FFmpeg failed", "segments": []}),
        encoding="utf-8",
    )
    text, note = extract_hypothesis(err_file)
    assert text is None
    assert "status=error" in note

    broken_file = tmp_path / "broken.json"
    broken_file.write_text("{not valid json", encoding="utf-8")
    text, note = extract_hypothesis(broken_file)
    assert text is None
    assert "invalid_json" in note


def test_evaluate_penalizes_missing_failed_and_corrupted_as_100_percent(tmp_path: Path):
    """evaluate() computes exact WER/CER and scores missing/failed/broken outputs as 1.0."""
    labels_dir = tmp_path / "labels"
    pred_dir = tmp_path / "preds"
    labels_dir.mkdir()
    pred_dir.mkdir()
    csv_out = tmp_path / "eval_test.csv"

    samples = [
        ("clip_perfect", "en", "clean", "linear time invariant system"),
        ("clip_partial", "hi", "clean", "सिग्नल और बैंडविड्थ"),
        ("clip_missing", "en", "noisy", "frequency domain analysis"),
        ("clip_error", "en", "noisy", "sampling theorem"),
        ("clip_broken", "en", "clean", "impulse response"),
    ]
    for cid, lang, noise, ref in samples:
        (labels_dir / f"{cid}.json").write_text(
            json.dumps({
                "lecture_id": cid,
                "audio_file": f"{cid}.wav",
                "language": lang,
                "noise_level": noise,
                "reference_text": ref,
                "expected_keywords": [],
            }),
            encoding="utf-8",
        )

    # 1) Perfect match -> WER 0.0, CER 0.0
    (pred_dir / "clip_perfect.json").write_text(
        json.dumps({
            "lecture_id": "clip_perfect",
            "status": "success",
            "segments": [{"text": "Linear time invariant system."}],
        }),
        encoding="utf-8",
    )

    # 2) Partial Hindi mismatch -> 0 < WER < 1
    (pred_dir / "clip_partial.json").write_text(
        json.dumps({
            "lecture_id": "clip_partial",
            "status": "success",
            "segments": [{"text": "सिग्नल और मॉड्यूलेशन"}],
        }),
        encoding="utf-8",
    )

    # 3) clip_missing -> intentionally not created in pred_dir

    # 4) Failed pipeline output (status="error") -> penalized as 1.0
    (pred_dir / "clip_error.json").write_text(
        json.dumps({
            "lecture_id": "clip_error",
            "status": "error",
            "error": "0-byte file",
            "segments": [],
        }),
        encoding="utf-8",
    )

    # 5) Corrupted JSON file -> penalized as 1.0
    (pred_dir / "clip_broken.json").write_text("{corrupt", encoding="utf-8")

    evaluate(labels_dir=labels_dir, pred_dir=pred_dir, csv_out=csv_out)
    assert csv_out.exists()

    with csv_out.open("r", encoding="utf-8") as f:
        rows = {row["lecture_id"]: row for row in csv.DictReader(f)}

    assert len(rows) == 5
    assert float(rows["clip_perfect"]["wer"]) == 0.0
    assert float(rows["clip_perfect"]["cer"]) == 0.0
    assert rows["clip_perfect"]["status"] == "ok"

    assert 0.0 < float(rows["clip_partial"]["wer"]) < 1.0
    assert rows["clip_partial"]["status"] == "ok"

    assert float(rows["clip_missing"]["wer"]) == 1.0
    assert float(rows["clip_missing"]["cer"]) == 1.0
    assert rows["clip_missing"]["status"] == "missing_prediction"

    assert float(rows["clip_error"]["wer"]) == 1.0
    assert float(rows["clip_error"]["cer"]) == 1.0
    assert rows["clip_error"]["status"] == "status=error"

    assert float(rows["clip_broken"]["wer"]) == 1.0
    assert float(rows["clip_broken"]["cer"]) == 1.0
    assert rows["clip_broken"]["status"].startswith("invalid_json")


# ===========================================================================
# 3. PIPELINE GRACEFUL FALLBACK & HAPPY-PATH TESTS (pipeline.py)
# ===========================================================================
def test_pipeline_missing_file_writes_error_json(tmp_path: Path):
    """Missing input file returns status='error' and writes valid JSON without crashing."""
    missing = tmp_path / "ghost.wav"
    out_path = tmp_path / "out" / "ghost.json"

    result = pipeline.process_file(
        audio_path=missing,
        model=FakeWhisperModel(),
        output_path=out_path,
        lecture_id="ghost",
        use_preprocess=False,
    )

    assert result.status == "error"
    assert "not found" in (result.error or "").lower()
    assert out_path.exists()
    reloaded = LectureOutput.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.status == "error"


def test_pipeline_empty_zero_byte_file_writes_error_json(tmp_path: Path):
    """0-byte audio file returns status='error' JSON instead of crashing."""
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    out_path = tmp_path / "out" / "empty.json"

    result = pipeline.process_file(
        audio_path=empty_wav,
        model=FakeWhisperModel(),
        output_path=out_path,
        lecture_id="empty",
        use_preprocess=False,
    )

    assert result.status == "error"
    assert "empty" in (result.error or "").lower()
    reloaded = LectureOutput.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.status == "error"

def test_pipeline_unsupported_extension_writes_error_json(tmp_path: Path):
    """Unsupported file extension (.xyz) returns status='error' JSON instead of crashing."""
    bad_file = tmp_path / "notes.xyz"
    bad_file.write_text("not a supported file", encoding="utf-8")
    out_path = tmp_path / "out" / "notes.json"

    result = pipeline.process_file(
        audio_path=bad_file,
        model=FakeWhisperModel(),
        output_path=out_path,
        lecture_id="notes",
        use_preprocess=False,
    )

    assert result.status == "error"
    assert "unsupported" in (result.error or "").lower()
    reloaded = LectureOutput.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.status == "error"


def test_pipeline_corrupted_audio_bytes_writes_error_json(tmp_path: Path):
    """Garbage bytes with a .wav extension fail FFmpeg decoding gracefully."""
    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"NOT_A_REAL_RIFF_WAVE_HEADER_1234567890")
    out_path = tmp_path / "out" / "corrupt.json"

    result = pipeline.process_file(
        audio_path=corrupt_wav,
        model=FakeWhisperModel(),
        output_path=out_path,
        lecture_id="corrupt",
        use_preprocess=False,
    )

    assert result.status == "error"
    assert result.error is not None
    reloaded = LectureOutput.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.status == "error"


def test_pipeline_preprocess_crash_writes_error_json(tmp_path: Path, monkeypatch):
    """If preprocessing raises an exception, pipeline writes fallback error JSON."""
    dummy_wav = tmp_path / "lecture.wav"
    dummy_wav.write_bytes(b"RIFF....WAVE")
    out_path = tmp_path / "out" / "lecture.json"

    def boom(audio_path, temp_dir):
        raise RuntimeError("Simulated DSP crash")

    monkeypatch.setattr(pipeline, "run_preprocess", boom)

    result = pipeline.process_file(
        audio_path=dummy_wav,
        model=FakeWhisperModel(),
        output_path=out_path,
        lecture_id="lecture",
        use_preprocess=True,
    )

    assert result.status == "error"
    assert result.preprocessed is True
    assert "Simulated DSP crash" in (result.error or "")
    reloaded = LectureOutput.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.status == "error"


def test_pipeline_success_path_with_mocked_audio_and_model(tmp_path: Path, monkeypatch):
    """Valid flow produces schema-validated success JSON with segments and acoustic_stats."""
    dummy_wav = tmp_path / "clean_01.wav"
    dummy_wav.write_bytes(b"RIFF....WAVE")
    out_path = tmp_path / "out" / "clean_01.json"

    t = np.linspace(0.0, 1.0, 16000, endpoint=False, dtype=np.float32)
    fake_waveform = (0.07 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    fake_stats = AcousticStats(rms_volume=0.05, estimated_snr_db=20.0, clipping_ratio=0.0)

    monkeypatch.setattr(
        pipeline,
        "run_preprocess",
        lambda audio_path, temp_dir: (fake_waveform, fake_stats),
    )

    result = pipeline.process_file(
        audio_path=dummy_wav,
        model=FakeWhisperModel(text="carrier modulation", lang="en"),
        output_path=out_path,
        lecture_id="clean_01",
        use_preprocess=True,
    )

    assert result.status == "success"
    assert result.preprocessed is True
    assert result.detected_language == "en"
    assert result.acoustic_stats.estimated_snr_db == 20.0
    assert len(result.segments) == 1
    assert result.segments[0].text == "carrier modulation"

    reloaded = LectureOutput.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.status == "success"
def test_pipeline_skips_acoustic_processing_for_out_of_range_segment(
    tmp_path: Path, monkeypatch
):
    """Segments beyond recording duration retain None acoustic fields."""
    dummy_wav = tmp_path / "sample_4.mp3"
    dummy_wav.write_bytes(b"dummy audio")

    fake_waveform = np.zeros(16000 * 10, dtype=np.float32)
    fake_file_stats = AcousticStats(
        rms_volume=0.05,
        estimated_snr_db=20.0,
        clipping_ratio=0.0,
    )
    fake_segment_stats = AcousticStats(
        rms_volume=0.04,
        estimated_snr_db=18.0,
        clipping_ratio=0.0,
    )

    fake_result = LectureOutput(
        lecture_id="sample_4",
        audio_file=str(dummy_wav),
        detected_language="hi",
        language_probability=0.98,
        model_metadata=ModelMetadata(
            model_name="small",
            device="cpu",
            compute_type="int8",
            beam_size=5,
            vad_filter=True,
            duration_sec=10.0,
        ),
        segments=[
            Segment(start=1.0, end=3.0, text="valid segment"),
            Segment(start=11.0, end=13.0, text="out of range segment"),
        ],
    )

    feature_calls = []
    slice_calls = []

    monkeypatch.setattr(
        pipeline,
        "run_preprocess",
        lambda audio_path, temp_dir: (fake_waveform, fake_file_stats),
    )
    monkeypatch.setattr(
        pipeline,
        "transcribe_audio",
        lambda **kwargs: fake_result,
    )

    def fake_extract_features(*args, **kwargs):
        feature_calls.append(True)
        return {
            "acoustic_stats": fake_segment_stats,
            "zcr": 0.12,
            "speech_rate_wps": 2.5,
        }

    def fake_save_slice(*args, **kwargs):
        slice_calls.append(True)
        return "fake_slice.wav"

    monkeypatch.setattr(
        pipeline, "extract_segment_features", fake_extract_features
    )
    monkeypatch.setattr(
        pipeline, "save_audio_slice", fake_save_slice
    )

    result = pipeline.process_file(
        audio_path=dummy_wav,
        model=None,
        output_path=tmp_path / "out" / "sample_4.json",
        lecture_id="sample_4",
        use_preprocess=True,
        use_nlp=False,
    )

    assert result.status == "success"

    valid, out_of_range = result.segments

    # Valid segment receives acoustic features and a slice path.
    assert valid.acoustic_stats is not None
    assert valid.zcr == 0.12
    assert valid.speech_rate_wps == 2.5
    assert valid.audio_slice_path == "fake_slice.wav"

    # Out-of-range segment retains its original ASR data,
    # but receives no misleading acoustic metrics.
    assert out_of_range.text == "out of range segment"
    assert out_of_range.start == 11.0
    assert out_of_range.end == 13.0
    assert out_of_range.acoustic_stats is None
    assert out_of_range.zcr is None
    assert out_of_range.speech_rate_wps is None
    assert out_of_range.audio_slice_path is None

    # Only the valid segment was processed.
    assert len(feature_calls) == 1
    assert len(slice_calls) == 1