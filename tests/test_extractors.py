import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pipeline
from src.asr.transcribe import transcribe_audio, transcribe_stream
from src.extractors.audio import AudioExtractor
from src.extractors.base import BaseExtractor, ExtractorRegistry
from src.extractors.text import TextExtractor
from src.schema import AcousticStats, LectureOutput, Segment


class FakeWhisperModel:
    """Lightweight stand-in for faster_whisper.WhisperModel."""

    def __init__(self, segments_spec=None, lang="en", prob=0.98, duration=4.0):
        self.segments_spec = segments_spec or [
            (0.0, 2.0, "First segment about Fourier transform."),
            (2.0, 4.0, "Second segment about signal noise."),
        ]
        self.lang = lang
        self.prob = prob
        self.duration = duration

    def transcribe(self, audio, **kwargs):
        info = SimpleNamespace(
            language=self.lang,
            language_probability=self.prob,
            duration=self.duration,
        )

        def _gen():
            for start, end, text in self.segments_spec:
                yield SimpleNamespace(
                    start=start,
                    end=end,
                    text=text,
                    avg_logprob=-0.2,
                    no_speech_prob=0.05,
                    compression_ratio=1.1,
                )

        return _gen(), info


# 1. BaseExtractor & ExtractorRegistry
def test_base_extractor_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseExtractor()


def test_extractor_registry_routing_and_unsupported():
    registry = ExtractorRegistry()
    audio_ext = AudioExtractor()
    text_ext = TextExtractor()
    registry.register(audio_ext)
    registry.register(text_ext)

    assert ".wav" in registry.supported_extensions
    assert ".txt" in registry.supported_extensions
    assert ".md" in registry.supported_extensions

    # Case-insensitive extension checks
    assert registry.is_supported(Path("LECTURE.WAV")) is True
    assert registry.is_supported(Path("NOTES.MD")) is True
    assert registry.is_supported(Path("slides.xyz")) is False

    assert registry.get_extractor(Path("clip.MP3")) is audio_ext
    assert registry.get_extractor(Path("notes.TXT")) is text_ext

    with pytest.raises(ValueError, match="Unsupported file extension"):
        registry.get_extractor(Path("unknown.xyz"))


# 2. TextExtractor
def test_text_extractor_splits_txt_and_md_paragraphs(tmp_path: Path):
    extractor = TextExtractor()

    txt_file = tmp_path / "lecture_notes.txt"
    txt_file.write_text(
        "Intro to Signals and Systems.\n\nFourier transform maps time to frequency.\n\nEnd of notes.",
        encoding="utf-8",
    )
    res_txt = extractor.extract(txt_file)
    assert isinstance(res_txt, LectureOutput)
    assert res_txt.status == "success"
    assert len(res_txt.segments) == 3
    assert res_txt.segments[1].text == "Fourier transform maps time to frequency."

    md_file = tmp_path / "summary.md"
    md_file.write_text("# Heading\n\nBody paragraph here.", encoding="utf-8")
    res_md = extractor.extract(md_file)
    assert res_md.status == "success"
    assert len(res_md.segments) == 2


def test_text_extractor_handles_missing_and_empty_files(tmp_path: Path):
    extractor = TextExtractor()

    missing_res = extractor.extract(tmp_path / "missing.txt")
    assert missing_res.status == "error"
    assert "not found" in (missing_res.error or "").lower()

    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n\n  ", encoding="utf-8")
    empty_res = extractor.extract(empty_file)
    assert empty_res.status == "error"
    assert "empty" in (empty_res.error or "").lower()


# 3. AudioExtractor
def test_audio_extractor_success_and_error_handling(tmp_path: Path):
    extractor = AudioExtractor()

    # Missing file -> valid status="error" LectureOutput
    missing_res = extractor.extract(tmp_path / "missing.wav", model=FakeWhisperModel())
    assert missing_res.status == "error"
    assert missing_res.segments == []

    # Valid flow with mocked preprocess, features, and slicer
    wav_file = tmp_path / "demo.wav"
    wav_file.write_bytes(b"RIFF....WAVE")
    fake_audio = np.zeros(16000 * 4, dtype=np.float32)
    fake_stats = AcousticStats(rms_volume=0.05, estimated_snr_db=22.0, clipping_ratio=0.0)

    res = extractor.extract(
        wav_file,
        model=FakeWhisperModel(),
        preprocess=True,
        run_nlp=False,
        slice_dir=tmp_path / "slices",
        preprocess_fn=lambda p, tmp: (fake_audio, fake_stats),
        extract_features_fn=lambda **kw: {
            "acoustic_stats": fake_stats,
            "zcr": 0.1,
            "speech_rate_wps": 2.0,
        },
        save_slice_fn=lambda **kw: str(tmp_path / f"seg_{kw['segment_index']}.wav"),
    )
    assert res.status == "success"
    assert res.detected_language == "en"
    assert len(res.segments) == 2
    assert res.acoustic_stats is not None
    assert res.segments[0].zcr == 0.1
    assert res.segments[1].audio_slice_path.endswith("seg_2.wav")


# 4. Streaming Partial Results (transcribe_stream vs transcribe_audio)
def test_transcribe_stream_matches_transcribe_audio(tmp_path: Path):
    dummy_wav = tmp_path / "stream_test.wav"
    dummy_wav.write_bytes(b"RIFF....WAVE")
    fake_audio = np.zeros(16000 * 4, dtype=np.float32)
    model = FakeWhisperModel()

    events = list(
        transcribe_stream(
            audio_path=dummy_wav,
            model=model,
            audio_array=fake_audio,
            lecture_id="stream_test",
        )
    )

    event_types = [e["type"] for e in events]
    assert event_types == ["metadata", "segment", "segment", "result"]
    assert events[0]["detected_language"] == "en"
    assert events[0]["duration_sec"] == 4.0

    streamed_output = events[-1]["output"]
    batch_output = transcribe_audio(
        audio_path=dummy_wav,
        model=model,
        audio_array=fake_audio,
        lecture_id="stream_test",
    )

    assert streamed_output.status == "success"
    assert [s.text for s in streamed_output.segments] == [s.text for s in batch_output.segments]
    assert [s.start for s in streamed_output.segments] == [s.start for s in batch_output.segments]
    assert [s.end for s in streamed_output.segments] == [s.end for s in batch_output.segments]


# 5. Concurrency: Segment Ordering, Error Isolation & Locked Model Inference
def test_audio_extractor_threadpool_preserves_order_and_isolates_errors(tmp_path: Path):
    extractor = AudioExtractor()
    wav_file = tmp_path / "order_test.wav"
    wav_file.write_bytes(b"RIFF....WAVE")
    fake_audio = np.zeros(16000 * 6, dtype=np.float32)
    fake_stats = AcousticStats(rms_volume=0.05, estimated_snr_db=20.0, clipping_ratio=0.0)

    model = FakeWhisperModel(
        segments_spec=[
            (0.0, 2.0, "seg_0"),
            (2.0, 4.0, "seg_1_fail"),
            (4.0, 6.0, "seg_2_fast"),
        ],
        duration=6.0,
    )

    def out_of_order_features(audio, start, end, text, sample_rate):
        if text == "seg_0":
            time.sleep(0.08)  # Finishes last on purpose
            return {"acoustic_stats": fake_stats, "zcr": 0.11, "speech_rate_wps": 1.1}
        if text == "seg_1_fail":
            raise RuntimeError("Simulated single-segment DSP failure")
        return {"acoustic_stats": fake_stats, "zcr": 0.33, "speech_rate_wps": 3.3}

    res = extractor.extract(
        wav_file,
        model=model,
        preprocess=True,
        run_nlp=False,
        segment_workers=3,
        slice_dir=None,
        preprocess_fn=lambda p, tmp: (fake_audio, fake_stats),
        extract_features_fn=out_of_order_features,
    )

    assert res.status == "success"
    assert [s.text for s in res.segments] == ["seg_0", "seg_1_fail", "seg_2_fast"]
    assert res.segments[0].zcr == 0.11
    assert res.segments[1].zcr is None  # Failed segment isolated without crashing lecture
    assert res.segments[2].zcr == 0.33


def test_batch_workers_serialize_whisper_behind_model_lock(tmp_path: Path, monkeypatch):
    wav1 = tmp_path / "clip1.wav"
    wav2 = tmp_path / "clip2.wav"
    wav1.write_bytes(b"RIFF....WAVE")
    wav2.write_bytes(b"RIFF....WAVE")
    out_dir = tmp_path / "out"

    fake_audio = np.zeros(16000 * 2, dtype=np.float32)
    fake_stats = AcousticStats(rms_volume=0.05, estimated_snr_db=20.0, clipping_ratio=0.0)

    active = 0
    max_concurrent = 0
    counter_lock = threading.Lock()

    def locked_transcribe(**kwargs):
        nonlocal active, max_concurrent
        with counter_lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
        time.sleep(0.05)
        with counter_lock:
            active -= 1
        return LectureOutput(
            lecture_id=kwargs["lecture_id"],
            audio_file=kwargs["audio_path"].name,
            preprocessed=True,
            detected_language="en",
            language_probability=0.99,
            segments=[Segment(start=0.0, end=2.0, text="Concurrent test segment.")],
            status="success",
        )

    monkeypatch.setattr(pipeline, "validate_audio_input", lambda _: None)
    monkeypatch.setattr(pipeline, "run_preprocess", lambda p, tmp: (fake_audio, fake_stats))
    monkeypatch.setattr(pipeline, "transcribe_audio", locked_transcribe)
    monkeypatch.setattr(pipeline, "save_audio_slice", lambda **kw: None)

    shared_lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futs = [
            executor.submit(
                pipeline.process_file,
                audio_path=p,
                model=object(),
                output_path=out_dir / f"{p.stem}.json",
                lecture_id=p.stem,
                use_preprocess=True,
                use_nlp=False,
                model_lock=shared_lock,
            )
            for p in (wav1, wav2)
        ]
        results = [f.result() for f in futs]

    assert all(r.status == "success" for r in results)
    assert max_concurrent == 1  # Whisper inference never overlapped across worker threads
    assert (out_dir / "clip1.json").is_file()
    assert (out_dir / "clip2.json").is_file()