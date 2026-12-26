import re
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz


_WS_PUNCT_RE = re.compile(r"[^\w\u0900-\u097F\s]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _norm(text: Optional[str]) -> str:
    if not text:
        return ""
    cleaned = _WS_PUNCT_RE.sub(" ", text.lower().replace("-", " "))
    return re.sub(r"\s+", " ", cleaned).strip()


def _explain_text_diff(
    raw_text: Optional[str],
    prep_text: Optional[str],
    sim: float,
) -> Tuple[str, str]:
    if raw_text and not prep_text:
        return (
            "high",
            "Raw pass transcribed speech that is missing in the preprocessed pass.",
        )
    if prep_text and not raw_text:
        return (
            "high",
            "Preprocessed pass transcribed speech that is missing in the raw pass.",
        )
    raw_nums = _NUM_RE.findall(raw_text or "")
    prep_nums = _NUM_RE.findall(prep_text or "")
    if raw_nums != prep_nums:
        return (
            "high",
            f"Raw and preprocessed passes disagree on numbers ({raw_nums} vs. {prep_nums}; similarity {sim:.1f}%).",
        )
    severity = "high" if sim < 65.0 else "medium"
    return (
        severity,
        f"Raw and preprocessed transcripts disagree in wording (similarity {sim:.1f}%).",
    )


def _flatten_words(segments: List[dict]) -> List[Tuple[str, int, dict]]:
    """Return [(normalized_word, seg_idx, seg_dict), ...] keeping segment evidence."""
    words: List[Tuple[str, int, dict]] = []
    for idx, seg in enumerate(segments):
        text = seg.get("text")
        if not text:
            continue
        for tok in _norm(text).split():
            words.append((tok, idx, seg))
    return words


def detect_pass_conflicts(
    raw_output: dict,
    prep_output: dict,
    min_similarity: float = 85.0,
) -> List[dict]:
    """Compare raw vs. preprocessed passes via word-level alignment (immune to VAD shifts)."""
    raw_words = _flatten_words(raw_output.get("segments") or [])
    prep_words = _flatten_words(prep_output.get("segments") or [])
    if not raw_words and not prep_words:
        return []

    raw_toks = [w[0] for w in raw_words]
    prep_toks = [w[0] for w in prep_words]
    matcher = SequenceMatcher(None, raw_toks, prep_toks, autojunk=False)
    conflicts: List[dict] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        left_slice = raw_words[i1:i2]
        right_slice = prep_words[j1:j2]
        left_val = " ".join(w[0] for w in left_slice) or None
        right_val = " ".join(w[0] for w in right_slice) or None

        sim = (
            float(fuzz.ratio(left_val, right_val))
            if (left_val and right_val)
            else 0.0
        )
        same_numbers = _NUM_RE.findall(left_val or "") == _NUM_RE.findall(
            right_val or ""
        )
        if tag == "replace" and sim >= min_similarity and same_numbers:
            continue

        severity, explanation = _explain_text_diff(left_val, right_val, sim)
        anchor = right_slice if right_slice else left_slice
        seg_idx = right_slice[0][1] if right_slice else None
        start = anchor[0][2].get("start") if anchor else None
        end = anchor[-1][2].get("end") if anchor else None

        raw_src = " ".join(
            dict.fromkeys(
                str(w[2].get("text") or "").strip()
                for w in left_slice
                if w[2].get("text")
            )
        )
        prep_src = " ".join(
            dict.fromkeys(
                str(w[2].get("text") or "").strip()
                for w in right_slice
                if w[2].get("text")
            )
        )
        evidence_parts = []
        if raw_src:
            evidence_parts.append(f"raw: {raw_src!r}")
        if prep_src:
            evidence_parts.append(f"preprocessed: {prep_src!r}")

        conflicts.append({
            "conflict_type": "raw_vs_preprocessed",
            "severity": severity,
            "left_source": "raw",
            "left_value": left_val,
            "right_source": "preprocessed",
            "right_value": right_val,
            "explanation": explanation,
            "source_text": " | ".join(evidence_parts) if evidence_parts else None,
            "segment_index": seg_idx,
            "start": float(start) if start is not None else None,
            "end": float(end) if end is not None else None,
            "similarity": round(sim, 2),
        })

    return conflicts


def _find_evidence_segment(segments: List[dict], phrase: str) -> Tuple[Optional[int], dict]:
    target = _norm(phrase)
    if not target:
        return None, {}
    for idx, seg in enumerate(segments):
        if target in _norm(seg.get("text")):
            return idx, seg
    return None, {}


def detect_glossary_conflicts(
    segments: List[dict],
    extracted_info: Optional[dict],
) -> List[dict]:
    """Compare glossary_matches vs. suspected_term_errors with segment evidence."""
    if not extracted_info:
        return []
    matches = extracted_info.get("glossary_matches") or []
    suspected = extracted_info.get("suspected_term_errors") or []
    match_set = {_norm(m) for m in matches if m}
    conflicts: List[dict] = []

    for item in suspected:
        if not isinstance(item, dict):
            continue
        raw_phrase = item.get("raw") or item.get("phrase") or item.get("source_text")
        suggested = item.get("suggested_term") or item.get("term") or item.get("matched_term")
        score = item.get("score")
        if not raw_phrase or not suggested:
            continue

        seg_idx, seg = _find_evidence_segment(segments, str(raw_phrase))
        both_present = _norm(suggested) in match_set

        if both_present:
            ctype = "glossary_match_vs_suspected_error"
            severity = "high"
            explanation = (
                f"'{suggested}' appears in glossary_matches while suspected corrupted phrase "
                f"'{raw_phrase}' also maps to it (score {score})."
            )
        else:
            ctype = "suspected_term_vs_glossary"
            severity = "medium"
            explanation = (
                f"Transcribed phrase '{raw_phrase}' conflicts with canonical glossary term "
                f"'{suggested}' (score {score})."
            )

        conflicts.append({
            "conflict_type": ctype,
            "severity": severity,
            "left_source": "glossary_matches" if both_present else "glossary",
            "left_value": str(suggested),
            "right_source": "suspected_term_errors",
            "right_value": str(raw_phrase),
            "explanation": explanation,
            "source_text": seg.get("text") if seg else str(raw_phrase),
            "segment_index": seg_idx,
            "start": seg.get("start") if seg else None,
            "end": seg.get("end") if seg else None,
            "similarity": float(score) if score is not None else None,
        })

    return conflicts


def detect_all_conflicts(
    primary_output: dict,
    raw_output: Optional[dict] = None,
    min_similarity: float = 85.0,
) -> List[dict]:
    """Run all conflict detectors; pass raw_output when both passes are available."""
    conflicts: List[dict] = []
    if raw_output is not None:
        conflicts.extend(
            detect_pass_conflicts(
                raw_output,
                primary_output,
                min_similarity=min_similarity,
            )
        )
    conflicts.extend(
        detect_glossary_conflicts(
            primary_output.get("segments") or [],
            primary_output.get("extracted_information"),
        )
    )
    return conflicts


def compute_pass_agreement_map(
    raw_output: Optional[dict],
    prep_output: dict,
) -> Dict[int, float]:
    """Return {prep_segment_index: matched_word_ratio_0_to_1} immune to VAD shifts."""
    if not raw_output:
        return {}

    prep_segs = prep_output.get("segments") or []
    raw_words = _flatten_words(raw_output.get("segments") or [])
    prep_words = _flatten_words(prep_segs)

    raw_toks = [w[0] for w in raw_words]
    prep_toks = [w[0] for w in prep_words]
    matcher = SequenceMatcher(None, raw_toks, prep_toks, autojunk=False)

    matched_by_seg: Dict[int, int] = {}
    total_by_seg: Dict[int, int] = {}
    for _, seg_idx, _ in prep_words:
        total_by_seg[seg_idx] = total_by_seg.get(seg_idx, 0) + 1

    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            _, seg_idx, _ = prep_words[block.b + offset]
            matched_by_seg[seg_idx] = matched_by_seg.get(seg_idx, 0) + 1

    agreement: Dict[int, float] = {}
    for idx, seg in enumerate(prep_segs):
        total = total_by_seg.get(idx, 0)
        if total == 0:
            agreement[idx] = 0.0 if seg.get("text") is None else 1.0
        else:
            agreement[idx] = round(matched_by_seg.get(idx, 0) / total, 4)
    return agreement