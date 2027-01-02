import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from rapidfuzz import fuzz

from src.reliability.confidence import (
    compute_segment_confidence,
    enforce_null_if_unreadable,
)
from src.schema import ExtractedInformation, LectureOutput

# Starting heuristic thresholds (calibrate on 30+ labelled clips in Week 4)
DEFAULT_THRESHOLDS = {
    "min_snr_db": 7.0,
    "min_rms": 0.01,
    "max_clipping_ratio": 0.01,
    "min_avg_logprob": -1.0,
    "max_no_speech_prob": 0.6,
    "max_compression_ratio_en": 1.9,
    "max_compression_ratio_hi": 2.4,
    "two_pass_min_sim": 65.0,
}

# Three stacked consonants linked by virama/halant
_TRIPLE_CLUSTER_RE = re.compile(r"[\u0900-\u097F]\u094d[\u0900-\u097F]\u094d")

# Unexpected foreign scripts: Hebrew, Arabic/Urdu, Bengali, Thai, CJK, Hangul, replacement char
_GARBAGE_SCRIPT_RE = re.compile(
    r"[\u0590-\u06FF\u0980-\u09FF\u0E00-\u0E7F\u3040-\u9FFF\uAC00-\uD7AF\uFFFD]"
)

# Punctuation/matra floods and repeated character/token loops
_LOOP_ARTIFACT_RE = re.compile(
    r"(?:[।.ँ]{4,}|([^\s\d])(?:\s*\1){4,}|([^\s\d]{2,4})(?:\s*\2){3,})"
)

_ALPHA_RE = re.compile(r"[A-Za-z\u0900-\u0963\u0966-\u097F]")
_DEVA_ALPHA_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]")

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".mpeg", ".ogg", ".flac"}


def _is_finite_num(val) -> bool:
    """Return True for finite int/float/NumPy scalars (excluding bool, NaN, inf)."""
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, TypeError, ValueError):
        return False


def _slice_audio_ffmpeg(
    audio_path: Path,
    start: float,
    end: float,
    sr: int = 16000,
) -> np.ndarray:
    duration = max(0.0, end - start)
    cmd = [
        "ffmpeg", "-nostdin", "-threads", "0",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(audio_path),
        "-f", "f32le", "-ac", "1", "-acodec", "pcm_f32le", "-ar", str(sr),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _index_audio_files(dirs: List[Path]) -> Dict[str, Path]:
    idx: Dict[str, Path] = {}
    for d in dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                idx.setdefault(p.name, p)
    return idx


def _norm_for_span_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip()


def validate_segment_schema_and_types(
    seg: dict,
    clip_acoustic: Optional[dict] = None,
    require_timestamps: bool = True,
) -> List[str]:
    """Schema, type, timestamp, and numeric bounds checks (independent of NLP extractor)."""
    errors: List[str] = []

    has_any_ts = "start" in seg or "end" in seg
    if require_timestamps or has_any_ts:
        start, end = seg.get("start"), seg.get("end")
        if not _is_finite_num(start) or not _is_finite_num(end):
            errors.append("schema_error:non_numeric_timestamps")
        else:
            start_f, end_f = float(start), float(end)
            if start_f < 0.0 or end_f < 0.0:
                errors.append(
                    f"schema_error:negative_timestamp (start={start_f}, end={end_f})"
                )
            if end_f <= start_f:
                errors.append(
                    f"schema_error:invalid_time_range (end={end_f} <= start={start_f})"
                )

    text = seg.get("text")
    if text is not None and not isinstance(text, str):
        errors.append("schema_error:invalid_text_type")
    if text is None:
        null_reason = seg.get("null_reason")
        if not (isinstance(null_reason, str) and null_reason.strip()):
            errors.append("schema_error:null_text_missing_reason")

    seg_ac = seg.get("acoustic_stats")
    if seg_ac is not None and not isinstance(seg_ac, dict):
        errors.append("schema_error:invalid_acoustic_stats_type")

    ac = (
        seg_ac
        if isinstance(seg_ac, dict)
        else (clip_acoustic if isinstance(clip_acoustic, dict) else {})
    )

    for key in ("rms_volume", "zcr", "speech_rate_wps"):
        val = ac.get(key) if ac.get(key) is not None else seg.get(key)
        if val is not None and (not _is_finite_num(val) or float(val) < 0.0):
            errors.append(f"schema_error:invalid_{key} ({val})")

    clip_val = (
        ac.get("clipping_ratio")
        if ac.get("clipping_ratio") is not None
        else seg.get("clipping_ratio")
    )
    if clip_val is not None and (
        not _is_finite_num(clip_val) or not (0.0 <= float(clip_val) <= 1.0)
    ):
        errors.append(f"schema_error:out_of_range_clipping_ratio ({clip_val})")

    # estimated_snr_db is logarithmic (dB), so negative finite values are physically valid
    snr = (
        ac.get("estimated_snr_db")
        if ac.get("estimated_snr_db") is not None
        else seg.get("estimated_snr_db")
    )
    if snr is not None and not _is_finite_num(snr):
        errors.append(f"schema_error:non_finite_snr_db ({snr})")

    for key in ("no_speech_prob", "confidence_score"):
        val = seg.get(key)
        if val is not None and (
            not _is_finite_num(val) or not (0.0 <= float(val) <= 1.0)
        ):
            errors.append(f"schema_error:out_of_range_{key} ({val})")

    cr = seg.get("compression_ratio")
    if cr is not None and (not _is_finite_num(cr) or float(cr) < 0.0):
        errors.append(f"schema_error:invalid_compression_ratio ({cr})")

    lp = seg.get("avg_logprob")
    if lp is not None and (not _is_finite_num(lp) or float(lp) > 0.0):
        errors.append(f"schema_error:invalid_avg_logprob ({lp})")

    return errors


def evaluate_segment(
    seg: dict,
    clip_acoustic: Optional[dict],
    detected_language: Optional[str],
    suspected_errors: List[dict],
    thresholds: Dict[str, float],
) -> Tuple[List[str], List[dict]]:
    """Return schema/reliability reasons and separate terminology suggestions."""

    # Signal 0: Schema, Type & Numeric Bounds Validation
    # require_timestamps=False keeps timestamp-less unit test fixtures working,
    # while still validating start/end whenever either key is present.
    reasons: List[str] = validate_segment_schema_and_types(
        seg=seg,
        clip_acoustic=clip_acoustic,
        require_timestamps=False,
    )
    terminology_suggestions: List[dict] = []

    raw_text = seg.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else ""

    # Signal 1: Acoustic Health
    seg_ac = seg.get("acoustic_stats")
    ac = seg_ac if isinstance(seg_ac, dict) else clip_acoustic
    prefix = "" if isinstance(seg_ac, dict) else "clip_"

    if isinstance(ac, dict):
        snr = ac.get("estimated_snr_db")
        rms = ac.get("rms_volume")
        clip = ac.get("clipping_ratio")

        if _is_finite_num(snr) and float(snr) < thresholds["min_snr_db"]:
            reasons.append(
                f"{prefix}low_snr ({float(snr):.1f} dB < {thresholds['min_snr_db']:.1f})"
            )
        if (
            _is_finite_num(rms)
            and 0.0 <= float(rms) < thresholds["min_rms"]
        ):
            reasons.append(
                f"{prefix}low_rms ({float(rms):.4f} < {thresholds['min_rms']:.4f})"
            )
        if (
            _is_finite_num(clip)
            and thresholds["max_clipping_ratio"] < float(clip) <= 1.0
        ):
            reasons.append(
                f"{prefix}clipping ({float(clip):.3f} > {thresholds['max_clipping_ratio']:.3f})"
            )

    # Signal 2: Model Uncertainty & Observed Hallucination Detectors
    avg_lp = seg.get("avg_logprob")
    nsp = seg.get("no_speech_prob")
    cr = seg.get("compression_ratio")

    max_cr = (
        thresholds["max_compression_ratio_hi"]
        if detected_language == "hi"
        else thresholds["max_compression_ratio_en"]
    )

    if (
        _is_finite_num(avg_lp)
        and float(avg_lp) <= 0.0
        and float(avg_lp) < thresholds["min_avg_logprob"]
    ):
        reasons.append(
            f"low_avg_logprob ({float(avg_lp):.2f} < {thresholds['min_avg_logprob']:.2f})"
        )
    if (
        _is_finite_num(nsp)
        and thresholds["max_no_speech_prob"] < float(nsp) <= 1.0
    ):
        reasons.append(
            f"high_no_speech_prob ({float(nsp):.2f} > {thresholds['max_no_speech_prob']:.2f})"
        )
    if _is_finite_num(cr) and float(cr) > max_cr:
        reasons.append(f"high_compression_ratio ({float(cr):.2f} > {max_cr:.2f})")

    if text:
        if _GARBAGE_SCRIPT_RE.search(text):
            reasons.append("foreign_script_hallucination")
        if _LOOP_ARTIFACT_RE.search(text):
            reasons.append("repetition_loop_artifact")

        if detected_language == "hi":
            if _TRIPLE_CLUSTER_RE.search(text) and (
                not _is_finite_num(avg_lp) or float(avg_lp) < -0.55
            ):
                reasons.append("garbled_indic_cluster")

            alpha_chars = _ALPHA_RE.findall(text)
            deva_chars = _DEVA_ALPHA_RE.findall(text)

            if len(text.split()) >= 5 and len(alpha_chars) >= 15:
                deva_ratio = len(deva_chars) / len(alpha_chars)
                if deva_ratio < 0.15:
                    reasons.append(
                        f"script_or_translation_drift (deva={deva_ratio:.0%})"
                    )

    # Signal 3: Domain Vocabulary Validation
    # Suggestions are stored separately from acoustic/model/schema reliability reasons.
    if text:
        text_norm = _norm_for_span_match(text)
        for err in suspected_errors or []:
            if not isinstance(err, dict):
                continue
            raw = str(err.get("raw", "")).strip()
            suggested = str(err.get("suggested_term", "")).strip()
            raw_score = err.get("score", 0.0)
            score = float(raw_score) if _is_finite_num(raw_score) else 0.0

            if not raw:
                continue

            raw_norm = _norm_for_span_match(raw)
            if not raw_norm:
                continue

            pat = re.compile(
                rf"(?<![\w\u0900-\u0963\u0966-\u097F])"
                rf"{re.escape(raw_norm)}"
                rf"(?![\w\u0900-\u0963\u0966-\u097F])"
            )

            if pat.search(text_norm):
                terminology_suggestions.append({
                    "raw": raw,
                    "suggested_term": suggested,
                    "score": score,
                    "match_type": err.get("match_type"),
                    "category": err.get("category"),
                })

    return reasons, terminology_suggestions


def run_two_pass_check(
    model,
    audio_path: Path,
    seg: dict,
    detected_language: Optional[str],
    min_sim: float,
) -> Tuple[Optional[str], Optional[float], Optional[str]]:
    """Re-decode a [start, end] slice with contrasting beam/temp settings and no prompt."""

    start = float(seg.get("start", 0.0))
    end = float(seg.get("end", 0.0))

    if end - start < 0.3:
        return None, None, None

    audio = _slice_audio_ffmpeg(audio_path, start, end)
    if audio.size == 0:
        return None, None, None

    segs, _ = model.transcribe(
        audio,
        task="transcribe",
        language=detected_language if detected_language in {"en", "hi", "gu"} else None,
        vad_filter=False,
        beam_size=1,
        temperature=0.0,
        initial_prompt=None,
        condition_on_previous_text=False,
    )

    pass2_text = " ".join(s.text.strip() for s in segs).strip()
    pass1_text = str(seg.get("text") or "").strip()
    sim = float(fuzz.ratio(pass1_text.lower(), pass2_text.lower()))

    reason = (
        f"model_disagreement (sim={sim:.1f}% < {min_sim:.0f}%)"
        if sim < min_sim
        else None
    )

    return pass2_text, round(sim, 2), reason


def evaluate_against_csv(
    results: List[dict],
    eval_csv: Path,
    wer_bad_thresh: float = 0.15,
) -> None:
    """Clip-level Precision/Recall sanity check vs. actual WER CSV."""

    if not eval_csv.exists():
        print(f"Eval CSV not found (skipping calibration): {eval_csv}")
        return

    raw_rows: List[Tuple[str, float]] = []
    wer_is_pct = False

    with eval_csv.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            low = {k.strip().lower(): v for k, v in row.items() if k}
            lid = (low.get("lecture_id") or low.get("id") or "").strip()
            wer_key = next(
                (k for k in ("wer", "wer_pct", "wer (%)") if k in low),
                None,
            )

            if not lid or wer_key is None or not low.get(wer_key):
                continue

            try:
                val = float(low[wer_key])
            except ValueError:
                continue

            if "pct" in wer_key or "%" in wer_key or val > 5.0:
                wer_is_pct = True

            raw_rows.append((lid, val))

    wer_by_id = {
        lid: (val / 100.0 if wer_is_pct else val)
        for lid, val in raw_rows
    }

    tp = fp = fn = tn = 0

    for item in results:
        lid = item["lecture_id"]
        if lid not in wer_by_id:
            continue

        actual_bad = wer_by_id[lid] >= wer_bad_thresh
        pred_flag = bool(item["review_required"])

        if pred_flag and actual_bad:
            tp += 1
        elif pred_flag and not actual_bad:
            fp += 1
        elif not pred_flag and actual_bad:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    print(
        f"\n=== Clip-Level Flag Calibration (bad WER >= {wer_bad_thresh*100:.0f}%) ===\n"
        f"TP={tp} | FP={fp} | FN={fn} | TN={tn}\n"
        f"Precision={precision:.2f} | Recall={recall:.2f} | F1={f1:.2f}"
    )


def evaluate_lecture_output(
    result: LectureOutput,
    glossary_path: Optional[Path] = None,
    thresholds: Optional[Dict[str, float]] = None,
    run_nlp: bool = False,
    pass_agreement_map: Optional[Dict[int, float]] = None,
) -> LectureOutput:
    """Validate segments and compute confidence scores independently of the NLP extractor.

    Pass run_nlp=True only if the caller explicitly wants a lazy import of src.nlp.extract.
    """

    if result.status != "success":
        return result

    if not result.segments:
        result.review_required = False
        return result

    active_thresholds = dict(thresholds or DEFAULT_THRESHOLDS)

    if run_nlp:
        from src.nlp.extract import extract_lecture_info, load_glossary

        segment_texts = [segment.text for segment in result.segments if segment.text]
        full_text = " ".join(segment_texts)
        glossary = (
            load_glossary(glossary_path)
            if glossary_path is not None
            else load_glossary()
        )
        extracted = extract_lecture_info(
            full_text=full_text,
            segments=segment_texts,
            glossary=glossary,
        )
        result.extracted_information = ExtractedInformation.model_validate(
            extracted
        )

    suspected_errors = (
        result.extracted_information.suspected_term_errors
        if result.extracted_information is not None
        else []
    )
    glossary_matches = (
        result.extracted_information.glossary_matches
        if result.extracted_information is not None
        else []
    )

    clip_acoustic = (
        result.acoustic_stats.model_dump()
        if result.acoustic_stats is not None
        else None
    )

    for seg_idx, segment in enumerate(result.segments):
        seg_dict = segment.model_dump()
        seg_ac = seg_dict.get("acoustic_stats")
        ac = seg_ac if isinstance(seg_ac, dict) else clip_acoustic
        rms_val = ac.get("rms_volume") if isinstance(ac, dict) else None
        pass_agreement = (
            pass_agreement_map.get(seg_idx) if pass_agreement_map else None
        )

        # 1. Enforce null + explicit reason on empty/silent/unreadable segments
        raw_text = seg_dict.get("text")
        if raw_text is None or isinstance(raw_text, str):
            null_res = enforce_null_if_unreadable(
                text=raw_text,
                no_speech_prob=seg_dict.get("no_speech_prob"),
                avg_logprob=seg_dict.get("avg_logprob"),
                rms_volume=rms_val,
            )
            if null_res["null_reason"] is not None:
                segment.text = None
                segment.null_reason = null_res["null_reason"]
                segment.terminology_suggestions = []
                segment.status = "needs_review"

                schema_errors = validate_segment_schema_and_types(
                    segment.model_dump(),
                    clip_acoustic=clip_acoustic,
                    require_timestamps=True,
                )
                segment.flag_reason = "; ".join(
                    schema_errors + [null_res["null_reason"]]
                )

                conf = compute_segment_confidence(
                    avg_logprob=segment.avg_logprob,
                    no_speech_prob=segment.no_speech_prob,
                    acoustic_stats=ac,
                    matched_terms=0,
                    suspected_errors=0,
                    pass_agreement=pass_agreement,
                )
                segment.confidence_score = conf["confidence_score"]
                segment.confidence_breakdown = conf["components"]
                continue

        segment.null_reason = None
        reasons, term_suggestions = evaluate_segment(
            seg=segment.model_dump(),
            clip_acoustic=clip_acoustic,
            detected_language=result.detected_language,
            suspected_errors=suspected_errors,
            thresholds=active_thresholds,
        )
        segment.terminology_suggestions = term_suggestions

        # 2. Compute explainable per-segment confidence (separate from validation)
        text_norm = (
            _norm_for_span_match(segment.text)
            if isinstance(segment.text, str)
            else ""
        )
        seg_matched_count = sum(
            1
            for term in glossary_matches
            if isinstance(term, str)
            and _norm_for_span_match(term)
            and _norm_for_span_match(term) in text_norm
        )
        conf = compute_segment_confidence(
            avg_logprob=segment.avg_logprob,
            no_speech_prob=segment.no_speech_prob,
            acoustic_stats=ac,
            matched_terms=seg_matched_count,
            suspected_errors=len(term_suggestions),
            pass_agreement=pass_agreement,
        )
        segment.confidence_score = conf["confidence_score"]
        segment.confidence_breakdown = conf["components"]

        if segment.confidence_score is not None and segment.confidence_score < 0.82:
            reasons.append(f"Low confidence ({segment.confidence_score:.3f} < 0.82)")

        if reasons or term_suggestions:
            segment.status = "needs_review"
        else:
            segment.status = "accepted"

        segment.flag_reason = "; ".join(reasons) if reasons else None

    result.review_required = any(
        segment.status == "needs_review"
        for segment in result.segments
    )

    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run NEBULA Layer 3 Reliability Engine."
    )
    parser.add_argument("--input", type=Path, default=Path("outputs/preprocessed"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/checked"))
    parser.add_argument(
        "--review-queue",
        type=Path,
        default=Path("outputs/review_queue.json"),
    )
    parser.add_argument("--glossary", type=Path, default=Path("data/glossary.json"))
    parser.add_argument(
        "--auto-extract",
        action="store_true",
        help="Lazy-import src.nlp.extract to populate extracted_information when empty.",
    )
    parser.add_argument(
        "--eval-csv",
        type=Path,
        default=None,
        help="Optional matching WER CSV for clip-level calibration.",
    )
    parser.add_argument(
        "--two-pass",
        action="store_true",
        help="Re-decode flagged/hi slices.",
    )
    parser.add_argument("--two-pass-model", type=str, default="small")
    parser.add_argument(
        "--audio-dirs",
        nargs="*",
        type=Path,
        default=[Path("data/raw"), Path("data/noisy")],
    )
    parser.add_argument(
        "--min-snr",
        type=float,
        default=DEFAULT_THRESHOLDS["min_snr_db"],
    )
    parser.add_argument(
        "--min-logprob",
        type=float,
        default=DEFAULT_THRESHOLDS["min_avg_logprob"],
    )
    parser.add_argument(
        "--max-comp-en",
        type=float,
        default=DEFAULT_THRESHOLDS["max_compression_ratio_en"],
    )
    parser.add_argument(
        "--max-comp-hi",
        type=float,
        default=DEFAULT_THRESHOLDS["max_compression_ratio_hi"],
    )

    args = parser.parse_args()

    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds["min_snr_db"] = args.min_snr
    thresholds["min_avg_logprob"] = args.min_logprob
    thresholds["max_compression_ratio_en"] = args.max_comp_en
    thresholds["max_compression_ratio_hi"] = args.max_comp_hi

    paths = (
        [args.input]
        if args.input.is_file()
        else sorted(args.input.rglob("*.json"))
    )

    if not paths:
        print(f"No JSON files found under {args.input}")
        return

    loaded: List[Tuple[Path, dict, dict]] = []

    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if data.get("status") != "success":
            continue

        lid = str(data.get("lecture_id") or path.stem)
        seg_texts = [
            str(s.get("text") or "").strip()
            for s in data.get("segments", [])
            if str(s.get("text") or "").strip()
        ]

        loaded.append(
            (
                path,
                data,
                {
                    "lecture_id": lid,
                    "segments": seg_texts,
                    "full_text": " ".join(seg_texts),
                },
            )
        )

    if not loaded:
        print(
            f"No valid status='success' transcript JSON files found in: {args.input}"
        )
        return

    # Lazy-import NLP extractor only when explicitly requested via --auto-extract
    extract_lecture_info = None
    glossary = None
    kw_map: Dict[str, List[str]] = {}

    if args.auto_extract:
        from src.nlp.extract import (
            extract_keywords_corpus,
            extract_lecture_info as _extract_lecture_info,
            load_glossary,
        )

        extract_lecture_info = _extract_lecture_info
        glossary = load_glossary(args.glossary)
        kw_map = extract_keywords_corpus(
            [rec for _, _, rec in loaded],
            top_k=10,
            mode="auto",
        )

    audio_index = _index_audio_files(args.audio_dirs) if args.two_pass else {}
    pass2_model = None

    if args.two_pass:
        from faster_whisper import WhisperModel

        print(
            f"Loading two-pass model='{args.two_pass_model}' (cpu, int8)..."
        )
        pass2_model = WhisperModel(
            args.two_pass_model,
            device="cpu",
            compute_type="int8",
        )

    review_queue: List[dict] = []
    summaries: List[dict] = []
    total_segs = total_flagged = 0

    for path, data, rec in loaded:
        lid = str(rec["lecture_id"])
        lang = data.get("detected_language")
        segments = data.get("segments", [])

        ext = data.get("extracted_information") or {}

        if (
            args.auto_extract
            and extract_lecture_info is not None
            and not ext.get("keywords")
            and not ext.get("glossary_matches")
            and not ext.get("suspected_term_errors")
        ):
            ext = extract_lecture_info(
                full_text=str(rec["full_text"]),
                segments=rec["segments"],
                glossary=glossary,
                corpus_keywords=kw_map.get(lid, []),
            )
            data["extracted_information"] = ext

        suspected = ext.get("suspected_term_errors", [])
        glossary_matches = ext.get("glossary_matches", [])
        clip_ac = data.get("acoustic_stats")
        audio_path = audio_index.get(
            Path(str(data.get("audio_file", ""))).name
        )

        flagged_in_file = 0

        for seg_idx, seg in enumerate(segments):
            total_segs += 1
            seg_ac = seg.get("acoustic_stats")
            ac = seg_ac if isinstance(seg_ac, dict) else clip_ac
            ac_dict = ac if isinstance(ac, dict) else None
            rms_val = ac_dict.get("rms_volume") if ac_dict else None

            # 1. Enforce null + explicit reason on empty/silent/unreadable segments
            raw_text = seg.get("text")
            if raw_text is None or isinstance(raw_text, str):
                null_res = enforce_null_if_unreadable(
                    text=raw_text,
                    no_speech_prob=seg.get("no_speech_prob"),
                    avg_logprob=seg.get("avg_logprob"),
                    rms_volume=rms_val,
                )
                if null_res["null_reason"] is not None:
                    seg["text"] = None
                    seg["null_reason"] = null_res["null_reason"]
                    seg["status"] = "needs_review"
                    seg["terminology_suggestions"] = []

                    schema_errors = validate_segment_schema_and_types(
                        seg=seg,
                        clip_acoustic=clip_ac,
                        require_timestamps=True,
                    )
                    seg["flag_reason"] = "; ".join(
                        schema_errors + [null_res["null_reason"]]
                    )

                    conf = compute_segment_confidence(
                        avg_logprob=seg.get("avg_logprob"),
                        no_speech_prob=seg.get("no_speech_prob"),
                        acoustic_stats=ac_dict,
                        matched_terms=0,
                        suspected_errors=0,
                        pass_agreement=None,
                    )
                    seg["confidence_score"] = conf["confidence_score"]
                    seg["confidence_breakdown"] = conf["components"]

                    flagged_in_file += 1
                    total_flagged += 1
                    review_queue.append({
                        "lecture_id": lid,
                        "audio_file": data.get("audio_file"),
                        "detected_language": lang,
                        "segment_index": seg_idx,
                        "start": seg.get("start"),
                        "end": seg.get("end"),
                        "text": None,
                        "null_reason": seg["null_reason"],
                        "confidence_score": seg["confidence_score"],
                        "flag_reason": seg["flag_reason"],
                        "terminology_suggestions": [],
                    })
                    continue

            seg["null_reason"] = None
            reasons, term_suggestions = evaluate_segment(
                seg,
                clip_ac,
                lang,
                suspected,
                thresholds,
            )
            seg["terminology_suggestions"] = term_suggestions

            pass2_info = {}
            p2_sim: Optional[float] = None
            should_recheck = (
                pass2_model is not None
                and audio_path is not None
                and (bool(reasons) or bool(term_suggestions) or lang == "hi")
            )

            if should_recheck:
                p2_text, p2_sim, p2_reason = run_two_pass_check(
                    pass2_model,
                    audio_path,
                    seg,
                    lang,
                    thresholds["two_pass_min_sim"],
                )

                if p2_text is not None:
                    pass2_info = {
                        "pass2_text": p2_text,
                        "pass2_similarity": p2_sim,
                    }

                if p2_reason:
                    reasons.append(p2_reason)

            # 2. Compute explainable per-segment confidence (separate from validation)
            text_norm = (
                _norm_for_span_match(seg["text"])
                if isinstance(seg.get("text"), str)
                else ""
            )
            seg_matched_count = sum(
                1
                for term in glossary_matches
                if isinstance(term, str)
                and _norm_for_span_match(term)
                and _norm_for_span_match(term) in text_norm
            )
            conf = compute_segment_confidence(
                avg_logprob=seg.get("avg_logprob"),
                no_speech_prob=seg.get("no_speech_prob"),
                acoustic_stats=ac_dict,
                matched_terms=seg_matched_count,
                suspected_errors=len(term_suggestions),
                pass_agreement=(p2_sim / 100.0) if p2_sim is not None else None,
            )
            seg["confidence_score"] = conf["confidence_score"]
            seg["confidence_breakdown"] = conf["components"]

            if seg["confidence_score"] is not None and seg["confidence_score"] < 0.82:
                reasons.append(f"Low confidence ({seg['confidence_score']:.3f} < 0.82)")

            if reasons or term_suggestions:
                seg["status"] = "needs_review"
                seg["flag_reason"] = "; ".join(reasons) if reasons else None

                flagged_in_file += 1
                total_flagged += 1
                review_queue.append(
                    {
                        "lecture_id": lid,
                        "audio_file": data.get("audio_file"),
                        "detected_language": lang,
                        "segment_index": seg_idx,
                        "start": seg.get("start"),
                        "end": seg.get("end"),
                        "text": seg.get("text"),
                        "null_reason": None,
                        "confidence_score": seg["confidence_score"],
                        "flag_reason": seg["flag_reason"],
                        "terminology_suggestions": term_suggestions,
                        **pass2_info,
                    }
                )
            else:
                seg["status"] = "accepted"
                seg["flag_reason"] = None

        data["review_required"] = flagged_in_file > 0
        validated = LectureOutput.model_validate(data)

        rel_path = (
            path.relative_to(args.input)
            if args.input.is_dir()
            else Path(path.name)
        )

        out_path = args.out_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            validated.model_dump_json(indent=2),
            encoding="utf-8",
        )

        summaries.append(
            {
                "lecture_id": lid,
                "language": lang,
                "segments": len(segments),
                "flagged": flagged_in_file,
                "review_required": validated.review_required,
            }
        )

        print(
            f"[{lid}] lang={lang} | flagged={flagged_in_file}/{len(segments)} "
            f"| review_required={validated.review_required}"
        )

    args.review_queue.parent.mkdir(parents=True, exist_ok=True)
    args.review_queue.write_text(
        json.dumps(review_queue, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"\nTotal: {total_flagged}/{total_segs} segments routed to needs_review "
        f"| review queue -> {args.review_queue}"
    )

    if args.eval_csv is not None:
        evaluate_against_csv(summaries, args.eval_csv)


if __name__ == "__main__":
    main()