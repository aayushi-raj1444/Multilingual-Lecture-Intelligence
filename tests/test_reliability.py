from pathlib import Path

from src.reliability.check import (
    DEFAULT_THRESHOLDS,
    evaluate_against_csv,
    evaluate_segment,
    run_two_pass_check,
)
from src.reliability.confidence import (
    WEIGHTS,
    compute_segment_confidence,
    enforce_null_if_unreadable,
)
from src.schema import Segment


def test_clean_english_segment_accepted():
    seg = {
        "text": "Welcome to signals and systems.",
        "avg_logprob": -0.2,
        "no_speech_prob": 0.1,
        "compression_ratio": 1.5,
        "acoustic_stats": {
            "estimated_snr_db": 10.5,
            "rms_volume": 0.05,
            "clipping_ratio": 0.0,
        },
    }
    reasons, suggestions = evaluate_segment(
        seg, None, "en", [], DEFAULT_THRESHOLDS
    )
    assert reasons == []
    assert suggestions == []


def test_acoustic_thresholds_segment_and_clip_fallback():
    bad_seg = {
        "text": "Clean text here.",
        "acoustic_stats": {
            "estimated_snr_db": 6.5,
            "rms_volume": 0.005,
            "clipping_ratio": 0.02,
        },
    }
    reasons, _ = evaluate_segment(
        bad_seg, None, "en", [], DEFAULT_THRESHOLDS
    )
    assert any(r.startswith("low_snr ") for r in reasons)
    assert any(r.startswith("low_rms ") for r in reasons)
    assert any(r.startswith("clipping ") for r in reasons)

    clip_ac = {
        "estimated_snr_db": 6.0,
        "rms_volume": 0.005,
        "clipping_ratio": 0.02,
    }
    fb_reasons, _ = evaluate_segment(
        {"text": "Clean text here."},
        clip_ac,
        "en",
        [],
        DEFAULT_THRESHOLDS,
    )
    assert any(r.startswith("clip_low_snr ") for r in fb_reasons)
    assert any(r.startswith("clip_low_rms ") for r in fb_reasons)
    assert any(r.startswith("clip_clipping ") for r in fb_reasons)

    ok_snr = {
        "text": "Clean text here.",
        "acoustic_stats": {"estimated_snr_db": 7.5},
    }
    ok_snr_reasons, _ = evaluate_segment(
        ok_snr, None, "en", [], DEFAULT_THRESHOLDS
    )
    assert ok_snr_reasons == []


def test_script_aware_compression_ratio():
    hi_ok = {
        "text": "करता है एक ट्रास्मिटर्स रेसीवर पे उस पे क्या क्या इंपाक्ट होता है",
        "compression_ratio": 2.22,
    }
    reasons, _ = evaluate_segment(
        hi_ok, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert reasons == []

    hi_bad = {"text": "आज हम सीखेंगे", "compression_ratio": 2.55}
    hi_reasons, _ = evaluate_segment(
        hi_bad, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert any("high_compression_ratio" in r for r in hi_reasons)

    en_bad = {
        "text": "Today we study linear systems.",
        "compression_ratio": 2.10,
    }
    en_reasons, _ = evaluate_segment(
        en_bad, None, "en", [], DEFAULT_THRESHOLDS
    )
    assert any("high_compression_ratio" in r for r in en_reasons)


def test_model_uncertainty_logprob_and_no_speech():
    seg = {
        "text": "Some segment text.",
        "avg_logprob": -1.2,
        "no_speech_prob": 0.75,
    }
    reasons, _ = evaluate_segment(
        seg, None, "en", [], DEFAULT_THRESHOLDS
    )
    assert any("low_avg_logprob" in r for r in reasons)
    assert any("high_no_speech_prob" in r for r in reasons)


def test_foreign_script_and_loop_artifacts():
    bn_loop = {"text": "ব৷ ব৷ব৷র৷র৷র৷র৷র৷র৷."}
    reasons, _ = evaluate_segment(
        bn_loop, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert "foreign_script_hallucination" in reasons
    assert "repetition_loop_artifact" in reasons

    danda_loop = {"text": "।।।।।।"}
    reasons, _ = evaluate_segment(
        danda_loop, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert "repetition_loop_artifact" in reasons

    repl_char = {"text": "hello \ufffd world"}
    reasons, _ = evaluate_segment(
        repl_char, None, "en", [], DEFAULT_THRESHOLDS
    )
    assert "foreign_script_hallucination" in reasons


def test_hindi_script_or_translation_drift():
    drifted = {
        "text": "then what impact do we have on that we basically take out the rate"
    }
    reasons, _ = evaluate_segment(
        drifted, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert any("script_or_translation_drift" in r for r in reasons)

    short_en = {"text": "AWGN channel"}
    reasons, _ = evaluate_segment(
        short_en, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert not any("script_or_translation_drift" in r for r in reasons)


def test_hindi_triple_cluster_only_flags_low_logprob():
    hi_high_lp = {
        "text": "अंट्र्फरेंस की बात करें",
        "avg_logprob": -0.2,
    }
    reasons, _ = evaluate_segment(
        hi_high_lp, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert not any("garbled_indic_cluster" in r for r in reasons)

    hi_low_lp = {
        "text": "अंट्र्फरेंस की बात करें",
        "avg_logprob": -0.8,
    }
    reasons, _ = evaluate_segment(
        hi_low_lp, None, "hi", [], DEFAULT_THRESHOLDS
    )
    assert "garbled_indic_cluster" in reasons


def test_suspected_term_error_boundaries():
    hi_seg = {"text": "पहले एक चानल।"}
    hi_err = [
        {"raw": "चानल", "suggested_term": "channel", "score": 100.0}
    ]
    _, hi_suggestions = evaluate_segment(
        hi_seg, None, "hi",