"""Explainable per-segment confidence scoring and unreadable-segment null enforcement.

Confidence is intentionally reported separately from rule-based validation
(src/reliability/check.py): a segment can have high confidence and still fail
validation (e.g., a fluent ASR mishearing like "frequency dome").
"""

from __future__ import annotations

from typing import Any, Dict, Optional

WEIGHTS: Dict[str, float] = {
    "logprob": 0.30,
    "speech_presence": 0.20,
    "input_quality": 0.20,
    "glossary_match": 0.15,
    "pass_agreement": 0.15,
}


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def score_logprob(avg_logprob: Optional[float]) -> float:
    """Map Whisper avg_logprob from [-1.5, -0.1] -> [0.0, 1.0]."""
    if avg_logprob is None:
        return 0.5
    return _clamp((avg_logprob - (-1.5)) / (-0.1 - (-1.5)))


def score_speech_presence(no_speech_prob: Optional[float]) -> float:
    """Invert Whisper no_speech_prob so higher means more likely real speech."""
    if no_speech_prob is None:
        return 0.5
    return _clamp(1.0 - no_speech_prob)


def score_input_quality(acoustic_stats: Optional[Any]) -> float:
    """Match preprocessing acoustic quality scoring, normalized to [0, 1]."""
    import math

    if acoustic_stats is None:
        return 0.5

    get = (
        acoustic_stats.get
        if isinstance(acoustic_stats, dict)
        else lambda k, d=None: getattr(acoustic_stats, k, d)
    )

    def valid_number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    snr = valid_number(get("estimated_snr_db"))
    rms = valid_number(get("rms_volume"))
    clipping = valid_number(get("clipping_ratio"))

    scores = []

    if snr is not None:
        scores.append(_clamp(snr / 30.0))

    if rms is not None:
        if rms <= 0.005 or rms >= 0.8:
            rms_score = 0.0
        elif rms < 0.05:
            rms_score = (rms - 0.005) / 0.045
        elif rms <= 0.20:
            rms_score = 1.0
        else:
            rms_score = (0.8 - rms) / 0.6
        scores.append(_clamp(rms_score))

    if clipping is not None:
        scores.append(_clamp(1.0 - clipping / 0.01))

    if rms is not None and rms <= 0.005:
        return 0.0

    if not scores:
        return 0.5

    # Match preprocessing weights: SNR 50%, RMS 25%, clipping 25%.
    # When SNR is unavailable, average the available RMS/clipping scores.
    if snr is None:
        return round(sum(scores) / len(scores), 4)

    snr_score = scores[0]
    rms_score = scores[1] if rms is not None else None
    clipping_score = (
        scores[-1] if clipping is not None else None
    )

    if rms_score is None or clipping_score is None:
        available = [snr_score]
        if rms_score is not None:
            available.append(rms_score)
        if clipping_score is not None:
            available.append(clipping_score)
        return round(sum(available) / len(available), 4)

    return round(
        0.50 * snr_score
        + 0.25 * rms_score
        + 0.25 * clipping_score,
        4,
    )
def score_glossary_match(
    matched_terms: int = 0,
    suspected_errors: int = 0,
) -> float:
    """Reward clean domain matches and penalize suspected corrupted ECE terms."""
    if suspected_errors > 0:
        return _clamp(0.4 - 0.15 * (suspected_errors - 1))
    if matched_terms > 0:
        return 1.0
    return 0.75  # Neutral baseline when segment has no domain terms


def compute_segment_confidence(
    avg_logprob: Optional[float] = None,
    no_speech_prob: Optional[float] = None,
    acoustic_stats: Optional[Any] = None,
    matched_terms: int = 0,
    suspected_errors: int = 0,
    pass_agreement: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute a documented, explainable per-segment confidence score in [0.0, 1.0].

    Returns:
        {
            "confidence_score": float,
            "confidence_band": "high" | "medium" | "low",
            "components": {...},
            "weights": WEIGHTS,
        }
    """
    components = {
        "logprob": round(score_logprob(avg_logprob), 4),
        "speech_presence": round(score_speech_presence(no_speech_prob), 4),
        "input_quality": round(score_input_quality(acoustic_stats), 4),
        "glossary_match": round(
            score_glossary_match(matched_terms, suspected_errors), 4
        ),
        "pass_agreement": round(
            _clamp(pass_agreement) if pass_agreement is not None else 0.5, 4
        ),
    }

    score = sum(components[k] * WEIGHTS[k] for k in WEIGHTS)
    score = round(_clamp(score), 4)

    if score >= 0.75:
        band = "high"
    elif score >= 0.45:
        band = "medium"
    else:
        band = "low"

    return {
        "confidence_score": score,
        "confidence_band": band,
        "components": components,
        "weights": WEIGHTS,
    }


def enforce_null_if_unreadable(
    text: Optional[str],
    no_speech_prob: Optional[float] = None,
    avg_logprob: Optional[float] = None,
    rms_volume: Optional[float] = None,
    no_speech_threshold: float = 0.85,
    min_rms_threshold: float = 0.001,
    min_logprob_threshold: float = -2.0,
    rescue_min_rms: float = 0.015,
    rescue_min_logprob: float = -0.7,
) -> Dict[str, Optional[str]]:
    """Enforce text=None + explicit reason on empty, silent, or unreadable segments.

    Prevents the pipeline from inventing or passing through hallucinated text
    when the underlying audio segment contains no reliable speech.
    """
    cleaned = (text or "").strip()

    if not cleaned:
        return {"text": None, "null_reason": "empty_transcript"}

    if rms_volume is not None and rms_volume < min_rms_threshold:
        return {
            "text": None,
            "null_reason": f"silent_segment (rms_volume={rms_volume:.5f} < {min_rms_threshold})",
        }

    if no_speech_prob is not None and no_speech_prob >= no_speech_threshold:
        strong_speech = (
            rms_volume is not None
            and rms_volume >= rescue_min_rms
            and avg_logprob is not None
            and avg_logprob >= rescue_min_logprob
        )
        if not strong_speech:
            return {
                "text": None,
                "null_reason": f"high_no_speech_prob ({no_speech_prob:.2f} >= {no_speech_threshold})",
            }
        
        if not strong_speech:
            return {
                "text": None,
                "null_reason": f"high_no_speech_prob ({no_speech_prob:.2f} >= {no_speech_threshold})",
            }

    if avg_logprob is not None and avg_logprob < min_logprob_threshold:
        return {
            "text": None,
            "null_reason": f"unreadable_asr_output (avg_logprob={avg_logprob:.2f} < {min_logprob_threshold})",
        }

    return {"text": cleaned, "null_reason": None}