import subprocess
import sys
from pathlib import Path

import numpy as np

import pipeline
from src.reliability.check import (
    DEFAULT_THRESHOLDS,
    evaluate_segment,
    validate_segment_schema_and_types,
)
from src.reliability.confidence import compute_segment_confidence
from src.reliability.conflicts import (
    compute_pass_agreement_map,
    detect_glossary_conflicts,
    detect_pass_conflicts,
)
from src.schema import AcousticStats, ConflictRecord, LectureOutput, Segment


def test_pass_conflict_preserves_both_values_and_evidence():
    raw = {
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "The cutoff frequency is 500 Hz."},
            {"start": 5.0, "end": 8.0, "text": "Dropped raw phrase."},
        ]
    }
    prep = {
        "segments": [
            {"start": 0.0, "end": 4.0, "text": "The cutoff frequency is 50 Hz."},
            {"start": 9.0, "end": 11.0, "text": "Added cleaned words."},
        ]
    }

    conflicts = detect_pass_conflicts(raw, prep)
    assert len(conflicts) == 2

    for record in conflicts:
        ConflictRecord.model_validate(record)

    num_diff = conflicts[0]
    assert num_diff["severity"] == "high"
    assert num_diff["left_value"] == "500"
    assert num_diff["right_value"] == "50"
    assert num_diff["start"] == 0.0 and num_diff["end"] == 4.0
    assert "500 Hz" in num_diff["source_text"] and "50 Hz" in num_diff["source_text"]

    # Identical normalized strings emit zero conflicts
    assert (
        detect_pass_conflicts(
            {"segments": [{"start": 0.0, "end": 2.0, "text": "Hello, world!"}]},
            {"segments": [{"start": 0.0, "end": 2.0, "text": "hello world"}]},
        )
        == []
    )

    # Boundary splits & VAD timestamp shifts do not cause false conflicts
    split_raw = {
        "segments": [
            {"start": 0.0, "end": 5.0, "text": "such that you can follow this more easily."}
        ]
    }
    split_prep = {
        "segments": [
            {"start": 0.5, "end": 2.5, "text": "such that you"},
            {"start": 2.5, "end": 4.8, "text": "can follow this more easily."},
        ]
    }
    assert detect_pass_conflicts(split_raw, split_prep) == []
    assert compute_pass_agreement_map(split_raw, split_prep) == {0: 1.0, 1: 1.0}

    agreement = compute_pass_agreement_map(raw, prep)
    assert 0.0 < agreement[0] < 1.0
    assert agreement[1] == 0.0


def test_glossary_conflict_match_vs_suspected_error():
    segments = [
        {"start": 2.0, "end": 6.0, "text": "We analyze the frequency dome response."}
    ]

    both_present = detect_glossary_conflicts(
        segments,
        {
            "glossary_matches": ["frequency domain"],
            "suspected_term_errors": [
                {
                    "raw": "frequency dome",
                    "suggested_term": "frequency domain",
                    "score": 92.0,
                }
            ],
        },
    )
    assert len(both_present) == 1
    assert both_present[0]["conflict_type"] == "glossary_match_vs_suspected_error"
    assert both_present[0]["severity"] == "high"
    assert both_present[0]["start"] == 2.0 and both_present[0]["end"] == 6.0
    assert both_present[0]["source_text"] == segments[0]["text"]
    ConflictRecord.model_validate(both_present[0])

    suspected_only = detect_glossary_conflicts(
        segments,
        {
            "glossary_matches": [],
            "suspected_term_errors": [
                {
                    "raw": "frequency dome",
                    "suggested_term": "frequency domain",
                    "score": 92.0,
                }
            ],
        },
    )
    assert len(suspected_only) == 1
    assert suspected_only[0]["conflict_type"] == "suspected_term_vs_glossary"
    assert suspected_only[0]["severity"] == "medium"


def test_schema_and_type_rules_reject_invalid_metrics():
    bad_seg = {
        "start": -1.0,
        "end": -2.0,
        "text": None,
        "null_reason": "   ",
        "avg_logprob": 0.2,
        "no_speech_prob": 1.5,
        "compression_ratio": -0.5,
        "confidence_score": 1.2,
        "acoustic_stats": {
            "rms_volume": -0.1,
            "zcr": float("nan"),
            "speech_rate_wps": -2.0,
            "clipping_ratio": 1.3,
            "estimated_snr_db": float("inf"),
        },
    }
    errs = validate_segment_schema_and_types(bad_seg)
    for token in (
        "negative_timestamp",
        "invalid_time_range",
        "null_text_missing_reason",
        "invalid_rms_volume",
        "invalid_zcr",
        "invalid_speech_rate_wps",
        "out_of_range_clipping_ratio",
        "non_finite_snr_db",
        "out_of_range_no_speech_prob",
        "out_of_range_confidence_score",
        "invalid_compression_ratio",
        "invalid_avg_logprob",
    ):
        assert any(token in e for e in errs), f"Missing expected error: {token} in {errs}"

    # Boolean timestamps must be rejected
    assert any(
        "non_numeric_timestamps" in e
        for e in validate_segment_schema_and_types(
            {"start": True, "end": 2.0, "text": "ok"}
        )
    )

    # Negative finite estimated_snr_db (dB) is physically valid
    valid_seg = {
        "start": 0.0,
        "end": 2.0,
        "text": "Valid lecture sentence.",
        "acoustic_stats": {
            "rms_volume": 0.05,
            "zcr": 0.04,
            "speech_rate_wps": 2.1,
            "clipping_ratio": 0.0,
            "estimated_snr_db": -3.5,
        },
    }
    assert validate_segment_schema_and_types(valid_seg) == []


def test_check_module_independent_of_extractor():
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; "
        "import src.reliability.check as c; "
        "assert 'src.nlp.extract' not in sys.modules; "
        "from src.schema import LectureOutput, Segment; "
        "lo = LectureOutput(lecture_id='t', audio_file='t.wav', preprocessed=True, "
        "detected_language='en', status='success', segments=["
        "Segment(start=0.0, end=2.0, text='Fourier transform lecture.', "
        "avg_logprob=-0.2, no_speech_prob=0.05, compression_ratio=1.1)]); "
        "out = c.evaluate_lecture_output(lo); "
        "assert 'src.nlp.extract' not in sys.modules; "
        "assert out.segments[0].confidence_score is not None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_logical_domain_rules_loops_drift_and_ece_terms():
    loop_reasons, _ = evaluate_segment(
        {"start": 0.0, "end": 2.0, "text": "ok ok ok ok ok"},
        None,
        "en",
        [],
        DEFAULT_THRESHOLDS,
    )
    assert "repetition_loop_artifact" in loop_reasons

    script_reasons, _ = evaluate_segment(
        {"start": 0.0, "end": 2.0, "text": "hello 你好 world"},
        None,
        "en",
        [],
        DEFAULT_THRESHOLDS,
    )
    assert "foreign_script_hallucination" in script_reasons

    drift_reasons, _ = evaluate_segment(
        {
            "start": 0.0,
            "end": 3.0,
            "text": "today we are talking about signals and systems",
        },
        None,
        "hi",
        [],
        DEFAULT_THRESHOLDS,
    )
    assert any("script_or_translation_drift" in r for r in drift_reasons)

    ece_seg = {
        "start": 0.0,
        "end": 3.0,
        "text": "We analyze the signal in the frequency dome.",
        "avg_logprob": -0.1,
        "no_speech_prob": 0.01,
        "compression_ratio": 1.1,
        "acoustic_stats": {
            "estimated_snr_db": 20.0,
            "rms_volume": 0.06,
            "clipping_ratio": 0.0,
        },
    }
    suspected = [
        {"raw": "frequency dome", "suggested_term": "frequency domain", "score": 92.0}
    ]
    conf = compute_segment_confidence(
        avg_logprob=ece_seg["avg_logprob"],
        no_speech_prob=ece_seg["no_speech_prob"],
        acoustic_stats=ece_seg["acoustic_stats"],
        matched_terms=0,
        suspected_errors=0,
        pass_agreement=0.95,
    )
    _, suggestions = evaluate_segment(ece_seg, None, "en", suspected, DEFAULT_THRESHOLDS)
    assert conf["confidence_band"] == "high"
    assert len(suggestions) == 1
    assert suggestions[0]["suggested_term"] == "frequency domain"


def test_pipeline_no_nlp_error_safety_and_conflict_wiring(tmp_path, monkeypatch):
    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF....WAVE")
    out_dir = tmp_path / "out"

    t = np.linspace(0.0, 2.0, 32000, endpoint=False, dtype=np.float32)
    fake_audio = (0.07 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    fake_stats = AcousticStats(
        rms_volume=0.05,
        estimated_snr_db=18.0,
        clipping_ratio=0.0,
    )

    monkeypatch.setattr(pipeline, "validate_audio_input", lambda _: None)
    monkeypatch.setattr(
        pipeline, "run_preprocess", lambda *a, **kw: (fake_audio, fake_stats)
    )
    monkeypatch.setattr(pipeline, "save_audio_slice", lambda *a, **kw: None)
    monkeypatch.setattr(
        pipeline,
        "transcribe_audio",
        lambda **kwargs: LectureOutput(
            lecture_id="sample",
            audio_file="sample.wav",
            preprocessed=True,
            detected_language="en",
            language_probability=0.99,
            segments=[
                Segment(
                    start=0.0,
                    end=2.0,
                    text="The cutoff frequency is 50 Hz.",
                    avg_logprob=-0.2,
                    no_speech_prob=0.05,
                    compression_ratio=1.1,
                )
            ],
            status="success",
        ),
    )

    # 1. --no-nlp skips NLP extraction/tagging while keeping confidence & conflicts active
    raw_override = {
        "status": "success",
        "segments": [
            {"start": 0.0, "end": 2.0, "text": "The cutoff frequency is 500 Hz."}
        ],
    }
    res = pipeline.process_file(
        audio_path=wav,
        model=object(),
        output_path=out_dir / "nonlp.json",
        lecture_id="sample",
        use_preprocess=True,
        use_nlp=False,
        raw_output=raw_override,
    )
    assert res.status == "success"
    assert res.extracted_information.keywords == []
    assert res.extracted_information.glossary_matches == []
    assert res.segments[0].language is None
    assert res.segments[0].text == "The cutoff frequency is 50 Hz."
    assert res.segments[0].confidence_score is not None
    assert len(res.conflicts) == 1
    assert res.conflicts[0].left_value == "500"
    assert res.conflicts[0].right_value == "50"
    assert res.review_required is True

    # 2. Exceptions inside reliability/conflicts keep ASR status="success"
    def boom(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "evaluate_lecture_output", boom)
    monkeypatch.setattr(pipeline, "detect_all_conflicts", boom)
    safe_res = pipeline.process_file(
        audio_path=wav,
        model=object(),
        output_path=out_dir / "safe.json",
        lecture_id="sample",
        use_preprocess=True,
        use_nlp=False,
    )
    assert safe_res.status == "success"
    assert (out_dir / "safe.json").exists()

    # 3. Bad input still emits valid status="error" JSON without crashing
    monkeypatch.undo()
    bad_file = tmp_path / "bad.xyz"
    bad_file.write_text("not supported", encoding="utf-8")
    err_res = pipeline.process_file(
        audio_path=bad_file,
        model=object(),
        output_path=out_dir / "bad.json",
        lecture_id="bad",
        use_preprocess=False,
    )
    assert err_res.status == "error"

    assert err_res.segments == []
    assert err_res.conflicts == []
    saved = LectureOutput.model_validate_json(
        (out_dir / "bad.json").read_text(encoding="utf-8")
    )
    assert saved.status == "error"