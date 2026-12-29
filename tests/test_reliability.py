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
        hi_seg, None, "hi", hi_err, DEFAULT_THRESHOLDS
    )
    assert len(hi_suggestions) == 1
    assert hi_suggestions[0]["raw"] == "चानल"
    assert hi_suggestions[0]["suggested_term"] == "channel"
    assert hi_suggestions[0]["score"] == 100.0

    en_seg = {"text": "We study frequency dome today."}
    en_err = [
        {
            "raw": "frequency dome",
            "suggested_term": "frequency domain",
            "score": 86.7,
        }
    ]
    _, en_suggestions = evaluate_segment(
        en_seg, None, "en", en_err, DEFAULT_THRESHOLDS
    )
    assert len(en_suggestions) == 1
    assert en_suggestions[0]["raw"] == "frequency dome"
    assert en_suggestions[0]["suggested_term"] == "frequency domain"
    assert en_suggestions[0]["score"] == 86.7

    sub_seg = {"text": "Look at domes."}
    sub_err = [
        {"raw": "dome", "suggested_term": "domain", "score": 85.0}
    ]
    _, sub_suggestions = evaluate_segment(
        sub_seg, None, "en", sub_err, DEFAULT_THRESHOLDS
    )
    assert sub_suggestions == []


def test_run_two_pass_skips_tiny_segment():
    res = run_two_pass_check(
        model=None,
        audio_path=Path("missing.wav"),
        seg={"start": 1.0, "end": 1.2, "text": "x"},
        detected_language="hi",
        min_sim=65.0,
    )
    assert res == (None, None, None)


def test_evaluate_against_csv_metrics(tmp_path: Path, capsys):
    csv_path = tmp_path / "eval.csv"
    csv_path.write_text(
        "lecture_id,wer\n"
        "c1,0.30\n"
        "c2,0.05\n"
        "c3,0.25\n"
        "c4,0.02\n",
        encoding="utf-8",
    )
    summaries = [
        {"lecture_id": "c1", "review_required": True},
        {"lecture_id": "c2", "review_required": True},
        {"lecture_id": "c3", "review_required": False},
        {"lecture_id": "c4", "review_required": False},
    ]
    evaluate_against_csv(summaries, csv_path, wer_bad_thresh=0.15)
    out = capsys.readouterr().out
    assert "TP=1 | FP=1 | FN=1 | TN=1" in out
    assert "Precision=0.50 | Recall=0.50 | F1=0.50" in out


def test_confidence_formula_bounds_and_breakdown():
    res = compute_segment_confidence(
        avg_logprob=-0.25,
        no_speech_prob=0.05,
        acoustic_stats={"estimated_snr_db": 18.0, "rms_volume": 0.06, "clipping_ratio": 0.0},
        matched_terms=2,
        suspected_errors=0,
        pass_agreement=0.92,
    )
    assert 0.0 <= res["confidence_score"] <= 1.0
    assert res["confidence_band"] == "high"
    assert set(res["components"].keys()) == set(WEIGHTS.keys())
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6


def test_null_enforced_on_empty_silent_and_unreadable_segments():
    empty = enforce_null_if_unreadable(text="   ")
    assert empty["text"] is None
    assert empty["null_reason"] == "empty_transcript"

    silent = enforce_null_if_unreadable(text="hallucinated words", rms_volume=0.0002)
    assert silent["text"] is None
    assert "silent_segment" in silent["null_reason"]

    no_speech = enforce_null_if_unreadable(text="Thank you.", no_speech_prob=0.95)
    assert no_speech["text"] is None
    assert "high_no_speech_prob" in no_speech["null_reason"]

    garbled = enforce_null_if_unreadable(text="asdf??", avg_logprob=-2.4)
    assert garbled["text"] is None
    assert "unreadable_asr_output" in garbled["null_reason"]

    clean = enforce_null_if_unreadable(
        text="Fourier transform maps time to frequency.",
        no_speech_prob=0.05,
        avg_logprob=-0.2,
        rms_volume=0.05,
    )
    assert clean["text"] == "Fourier transform maps time to frequency."
    assert clean["null_reason"] is None


def test_high_confidence_wrong_output_still_fails_validation():
    seg = {
        "start": 0.0,
        "end": 4.0,
        "text": "We analyze the signal in the frequency dome.",
        "avg_logprob": -0.15,
        "no_speech_prob": 0.02,
        "compression_ratio": 1.2,
        "acoustic_stats": {"estimated_snr_db": 20.0, "rms_volume": 0.07, "clipping_ratio": 0.0},
    }
    suspected = [{"raw": "frequency dome", "suggested_term": "frequency domain", "score": 92.0}]

    conf = compute_segment_confidence(
        avg_logprob=seg["avg_logprob"],
        no_speech_prob=seg["no_speech_prob"],
        acoustic_stats=seg["acoustic_stats"],
        matched_terms=0,
        suspected_errors=0,  # even if acoustic/ASR signals look spotless
        pass_agreement=0.95,
    )
    _, suggestions = evaluate_segment(seg, None, "en", suspected, DEFAULT_THRESHOLDS)

    assert conf["confidence_band"] == "high"
    assert len(suggestions) == 1
    assert suggestions[0]["suggested_term"] == "frequency domain"


def test_schema_accepts_null_text_segment():
    seg = Segment(
        start=1.0,
        end=2.5,
        text=None,
        null_reason="silent_segment (rms_volume=0.00010 < 0.001)",
        status="needs_review",
        flag_reason="silent_segment (rms_volume=0.00010 < 0.001)",
        confidence_score=0.18,
        confidence_breakdown={"logprob": 0.5, "speech_presence": 0.1},
    )
    assert seg.text is None
    assert seg.null_reason is not None

def test_high_no_speech_prob_rescues_loud_confident_trailing_speech():
    res = enforce_null_if_unreadable(
        text="On the other hand, the nuclear imaging.",
        no_speech_prob=0.98,
        avg_logprob=-0.42,
        rms_volume=0.107,
    )
    assert res["text"] == "On the other hand, the nuclear imaging."
    assert res["null_reason"] is None