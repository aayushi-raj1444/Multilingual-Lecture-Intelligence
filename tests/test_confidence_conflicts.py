from src.reliability.check import (
    DEFAULT_THRESHOLDS,
    evaluate_lecture_output,
    evaluate_segment,
)
from src.reliability.confidence import (
    compute_segment_confidence,
    enforce_null_if_unreadable,
)
from src.reliability.conflicts import detect_pass_conflicts
from src.schema import (
    AcousticStats,
    ConflictRecord,
    ExtractedInformation,
    LectureOutput,
    Segment,
)


def test_a_high_confidence_wrong_output_still_fails_validation():
    """(a) Spotless acoustic/ASR confidence on 'frequency dome' must still fail validation."""
    seg_dict = {
        "start": 0.0,
        "end": 4.0,
        "text": "We analyze the signal in the frequency dome.",
        "avg_logprob": -0.12,
        "no_speech_prob": 0.02,
        "compression_ratio": 1.15,
        "acoustic_stats": {
            "estimated_snr_db": 22.0,
            "rms_volume": 0.08,
            "clipping_ratio": 0.0,
        },
    }
    suspected = [
        {"raw": "frequency dome", "suggested_term": "frequency domain", "score": 92.0}
    ]

    conf = compute_segment_confidence(
        avg_logprob=seg_dict["avg_logprob"],
        no_speech_prob=seg_dict["no_speech_prob"],
        acoustic_stats=seg_dict["acoustic_stats"],
        matched_terms=0,
        suspected_errors=0,
        pass_agreement=0.95,
    )
    reasons, suggestions = evaluate_segment(
        seg_dict, None, "en", suspected, DEFAULT_THRESHOLDS
    )

    assert conf["confidence_score"] >= 0.75
    assert conf["confidence_band"] == "high"
    assert len(suggestions) == 1
    assert suggestions[0]["suggested_term"] == "frequency domain"

    # End-to-end via LectureOutput: segment must be routed to needs_review
    lecture = LectureOutput(
        lecture_id="test_high_conf_wrong",
        audio_file="test.wav",
        preprocessed=True,
        detected_language="en",
        status="success",
        segments=[
            Segment(
                start=0.0,
                end=4.0,
                text=seg_dict["text"],
                avg_logprob=-0.12,
                no_speech_prob=0.02,
                compression_ratio=1.15,
                acoustic_stats=AcousticStats(
                    estimated_snr_db=22.0, rms_volume=0.08, clipping_ratio=0.0
                ),
            )
        ],
        extracted_information=ExtractedInformation(suspected_term_errors=suspected),
    )
    checked = evaluate_lecture_output(lecture)
    assert checked.segments[0].status == "needs_review"
    assert checked.review_required is True


def test_b_noisy_or_clipped_audio_lowers_confidence():
    """(b) Poor SNR, low RMS, or heavy clipping must measurably reduce confidence."""
    clean_conf = compute_segment_confidence(
        avg_logprob=-0.25,
        no_speech_prob=0.05,
        acoustic_stats={
            "estimated_snr_db": 20.0,
            "rms_volume": 0.07,
            "clipping_ratio": 0.0,
        },
        matched_terms=1,
        suspected_errors=0,
        pass_agreement=0.95,
    )
    noisy_clipped_conf = compute_segment_confidence(
        avg_logprob=-0.25,
        no_speech_prob=0.05,
        acoustic_stats={
            "estimated_snr_db": 2.0,
            "rms_volume": 0.004,
            "clipping_ratio": 0.25,
        },
        matched_terms=1,
        suspected_errors=0,
        pass_agreement=0.95,
    )

    assert noisy_clipped_conf["confidence_score"] < clean_conf["confidence_score"]
    assert (
        noisy_clipped_conf["components"]["input_quality"]
        < clean_conf["components"]["input_quality"]
    )


def test_c_blank_or_unreadable_returns_null_and_reason():
    """(c) Empty, silent, or unreadable segments must return text=None + explicit reason."""
    blank_res = enforce_null_if_unreadable(
        text="   ", no_speech_prob=0.1, avg_logprob=-0.3, rms_volume=0.05
    )
    assert blank_res["text"] is None
    assert blank_res["null_reason"] is not None and blank_res["null_reason"].strip()

    silent_res = enforce_null_if_unreadable(
        text="hallucinated words", no_speech_prob=0.95, avg_logprob=-0.4, rms_volume=0.0002
    )
    assert silent_res["text"] is None
    assert silent_res["null_reason"] is not None and silent_res["null_reason"].strip()

    unreadable_res = enforce_null_if_unreadable(
        text="garbled output", no_speech_prob=0.2, avg_logprob=-2.5, rms_volume=0.04
    )
    assert unreadable_res["text"] is None
    assert unreadable_res["null_reason"] is not None


def test_d_two_pass_disagreement_preserves_both_values():
    """(d) Raw vs. preprocessed disagreement must keep both values, explanation, and evidence."""
    raw = {
        "segments": [
            {"start": 10.0, "end": 14.5, "text": "The cutoff frequency is 500 Hz."}
        ]
    }
    prep = {
        "segments": [
            {"start": 10.0, "end": 14.5, "text": "The cutoff frequency is 50 Hz."}
        ]
    }

    conflicts = detect_pass_conflicts(raw, prep)
    assert len(conflicts) == 1

    c = conflicts[0]
    ConflictRecord.model_validate(c)
    assert c["left_source"] == "raw"
    assert c["right_source"] == "preprocessed"
    assert c["left_value"] == "500"
    assert c["right_value"] == "50"
    assert c["explanation"]
    assert c["start"] == 10.0 and c["end"] == 14.5
    assert "500 Hz" in (c["source_text"] or "")
    assert "50 Hz" in (c["source_text"] or "")


def test_confidence_threshold_routes_segments_to_review(monkeypatch):
    """Confidence below 0.82 requires review; 0.82 does not."""
    import src.reliability.check as reliability_check

    def make_lecture():
        return LectureOutput(
            lecture_id="confidence_threshold_test",
            audio_file="test.wav",
            preprocessed=True,
            detected_language="en",
            status="success",
            segments=[
                Segment(
                    start=0.0,
                    end=2.0,
                    text="The signal frequency is important.",
                    avg_logprob=-0.2,
                    no_speech_prob=0.05,
                    compression_ratio=1.2,
                )
            ],
        )

    def fake_confidence(score):
        return lambda **kwargs: {
            "confidence_score": score,
            "components": {},
        }

    monkeypatch.setattr(
        reliability_check, "compute_segment_confidence", fake_confidence(0.81)
    )
    low = reliability_check.evaluate_lecture_output(make_lecture())
    assert low.segments[0].status == "needs_review"
    assert low.review_required is True
    assert "Low confidence" in low.segments[0].flag_reason

    monkeypatch.setattr(
        reliability_check, "compute_segment_confidence", fake_confidence(0.82)
    )
    boundary = reliability_check.evaluate_lecture_output(make_lecture())
    assert boundary.segments[0].status == "accepted"
    assert boundary.review_required is False
