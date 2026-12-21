import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

# Keep Latin letters/digits, hyphens inside technical terms, Devanagari (excluding danda ।/॥), and Gujarati
_NON_TOKEN_RE = re.compile(r"[^\w\s\u0900-\u0963\u0966-\u097F\u0A80-\u0AFF-]")

# Light bilingual stopword set used to prune filler n-grams without breaking phrases like "signal to noise"
STOPWORDS = {
    # English
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "as", "into", "about",
    "this", "that", "these", "those", "it", "its", "we", "you", "they", "he", "she",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "should",
    "so", "also", "very", "just", "here", "there", "now", "like", "not", "no", "all",
    "what", "which", "who", "how", "why", "one", "two", "using", "used", "use", "get",
    "going", "call", "called", "mean", "means", "okay", "ok", "right", "let", "lets",
    # Hindi (Devanagari)
    "है", "हैं", "था", "थे", "थी", "हो", "होता", "होती", "होते", "हुआ", "हुई", "हुए",
    "का", "की", "के", "को", "में", "से", "पर", "ने", "तक", "लिए", "साथ",
    "और", "या", "तो", "भी", "ही", "कि", "जो", "जब", "तब", "अगर", "लेकिन",
    "यह", "वह", "इस", "उस", "ये", "वे", "हम", "आप", "एक", "दो", "अब", "यहाँ", "वहाँ",
    "कर", "करते", "करता", "करती", "किया", "रहा", "रहे", "रही", "गया", "गई", "गए",
    "नहीं", "क्या", "क्यों", "कैसे", "जैसे", "मतलब", "वाला", "वाली", "वाले",
}


def unicode_tokenize(text: str) -> List[str]:
    """Whitespace/Unicode tokenizer preserving Devanagari and Gujarati combining marks."""
    if not text:
        return []
    cleaned = _NON_TOKEN_RE.sub(" ", text.lower()).replace("_", " ")
    tokens: List[str] = []
    for raw in cleaned.split():
        tok = raw.strip("-")
        if len(tok) >= 2:
            tokens.append(tok)
    return tokens


def _is_valid_ngram(term: str) -> bool:
    """Drop empty, pure-number, and stopword-bounded n-grams."""
    parts = term.split()
    if not parts:
        return False
    if parts[0] in STOPWORDS or parts[-1] in STOPWORDS:
        return False
    if all(part.isdigit() for part in parts):
        return False
    return True


def _build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=unicode_tokenize,
        token_pattern=None,
        lowercase=False,  # unicode_tokenize already handles lowercasing safely
        ngram_range=(1, 3),
        min_df=1,
        max_df=1.0,
        sublinear_tf=True,
    )


def _rank_row(row, feature_names, top_k: int) -> List[Dict[str, object]]:
    pairs = sorted(zip(row.indices, row.data), key=lambda x: x[1], reverse=True)
    results: List[Dict[str, object]] = []
    for col_idx, score in pairs:
        term = str(feature_names[col_idx])
        if _is_valid_ngram(term):
            results.append({"term": term, "score": round(float(score), 4)})
            if len(results) >= top_k:
                break
    return results


def extract_keywords_from_segments(
    segments: Sequence[str], top_k: int = 10
) -> List[Dict[str, object]]:
    """Fit TF-IDF across one lecture's timestamped segments so IDF stays informative."""
    non_empty = [s.strip() for s in segments if s and unicode_tokenize(s)]
    if not non_empty:
        return []

    vec = _build_vectorizer()
    try:
        matrix = vec.fit_transform(non_empty)
    except ValueError:
        return []

    feature_names = vec.get_feature_names_out()
    best_scores: Dict[str, float] = {}

    for row_idx in range(matrix.shape[0]):
        row = matrix.getrow(row_idx)
        for col_idx, score in zip(row.indices, row.data):
            term = str(feature_names[col_idx])
            if _is_valid_ngram(term):
                val = float(score)
                if val > best_scores.get(term, 0.0):
                    best_scores[term] = val

    ranked = sorted(best_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{"term": term, "score": round(score, 4)} for term, score in ranked]


def extract_keywords_corpus(
    records: Sequence[Dict[str, object]],
    top_k: int = 10,
    mode: str = "auto",
) -> Dict[str, List[Dict[str, object]]]:
    """Extract top-k TF-IDF keywords for a collection of lecture transcript records.

    mode="corpus" fits one vectorizer across all lectures.
    mode="segment" fits separately across each lecture's segments.
    mode="auto" uses corpus mode when >= 2 valid lectures are given, else segment mode.
    """
    output: Dict[str, List[Dict[str, object]]] = {}
    valid_records: List[Dict[str, object]] = []

    for rec in records:
        lecture_id = str(rec["lecture_id"])
        full_text = str(rec.get("full_text", ""))
        if not unicode_tokenize(full_text):
            output[lecture_id] = []
        else:
            valid_records.append(rec)

    if not valid_records:
        return output

    use_corpus = mode == "corpus" or (mode == "auto" and len(valid_records) >= 2)

    if not use_corpus:
        for rec in valid_records:
            segs = rec.get("segments") or [rec.get("full_text", "")]
            output[str(rec["lecture_id"])] = extract_keywords_from_segments(segs, top_k=top_k)
        return output

    vec = _build_vectorizer()
    try:
        matrix = vec.fit_transform([str(r["full_text"]) for r in valid_records])
    except ValueError:
        for rec in valid_records:
            output[str(rec["lecture_id"])] = []
        return output

    feature_names = vec.get_feature_names_out()
    for row_idx, rec in enumerate(valid_records):
        output[str(rec["lecture_id"])] = _rank_row(matrix.getrow(row_idx), feature_names, top_k)

    return output


def load_transcript_record(json_path: Path) -> Optional[Dict[str, object]]:
    """Read a LectureOutput-style JSON file; return None on error/unreadable status."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if data.get("status") != "success":
        return None

    segments = [
        str(seg.get("text", "")).strip()
        for seg in data.get("segments", [])
        if str(seg.get("text", "")).strip()
    ]
    return {
        "lecture_id": data.get("lecture_id") or json_path.stem,
        "language": data.get("detected_language") or "unknown",
        "segments": segments,
        "full_text": " ".join(segments),
        "path": str(json_path),
    }


def collect_records(input_path: Path) -> List[Dict[str, object]]:
    paths = [input_path] if input_path.is_file() else sorted(input_path.rglob("*.json"))
    records: List[Dict[str, object]] = []
    for path in paths:
        rec = load_transcript_record(path)
        if rec is not None:
            records.append(rec)
    return records


def main() -> None:
    # Avoid UnicodeEncodeError when printing Devanagari in Windows PowerShell
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Extract multilingual TF-IDF keywords (1-3 grams) from NEBULA transcript JSONs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/preprocessed"),
        help="Single transcript JSON or directory scanned recursively.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "corpus", "segment"),
        default="auto",
        help="IDF fitting strategy (auto: corpus if >=2 clips, else segment).",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional UTF-8 JSON file path to save extracted keyword previews.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input path not found: {args.input}")
        print("Tip: run pipeline.py first or pass --input outputs/baseline")
        return

    records = collect_records(args.input)
    if not records:
        print(f"No valid status='success' transcript JSON files found in: {args.input}")
        return

    results = extract_keywords_corpus(records, top_k=args.top_k, mode=args.mode)
    print(f"Loaded {len(records)} transcripts | mode={args.mode} | top_k={args.top_k}\n")

    for rec in records:
        lid = str(rec["lecture_id"])
        lang = str(rec["language"])
        n_seg = len(rec["segments"])
        kws = results.get(lid, [])
        preview = ", ".join(f"{item['term']} ({item['score']:.2f})" for item in kws)
        print(f"[{lid}] lang={lang} segs={n_seg} -> {preview}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved keyword preview -> {args.out}")


if __name__ == "__main__":
    main()