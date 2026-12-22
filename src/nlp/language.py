import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Exclude Devanagari danda (। / ॥, \u0964-\u0965) so punctuation doesn't skew script counts
_DEVA_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]")
_GUJA_RE = re.compile(r"[\u0A80-\u0AFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")

# Compact Romanized Hinglish stopwords (omitting English/ECE collisions like
# "the", "me", "to", "in", "is", "or", "main", "hum", "matlab", "par", "se")
HINGLISH_STOPWORDS = {
    "hai", "hain", "hota", "hoti", "hote", "hua", "hui", "hue", "hoga", "hogi", "honge",
    "kya", "kyun", "kyunki", "kaise", "kaisa", "kaisi", "nahi", "nahin",
    "mein", "bhi", "aur", "lekin", "agar", "jab", "tab", "phir", "fir",
    "abhi", "yahan", "wahan", "jahan", "pehle", "aage", "baad",
    "iska", "iski", "iske", "uska", "uski", "uske", "jiska", "jiski", "jiske",
    "aap", "apna", "apni", "apne", "karenge", "karna", "karte", "karta", "karti", "kiya",
    "dekhen", "dekhenge", "bolte", "wala", "wali", "wale",
    "sirf", "bahut", "kuch", "sabhi", "liye", "saath", "baare", "jaise", "jisse",
    "woh", "yeh", "haan", "achha", "accha", "samajh", "baat",
}

_LINGUA_CHECKED = False
_LINGUA_DETECTOR = None


def _get_lingua_detector():
    """Lazily build a lingua detector restricted to en, hi, and gu (None if unavailable)."""
    global _LINGUA_CHECKED, _LINGUA_DETECTOR
    if _LINGUA_CHECKED:
        return _LINGUA_DETECTOR
    _LINGUA_CHECKED = True
    try:
        from lingua import Language, LanguageDetectorBuilder

        _LINGUA_DETECTOR = LanguageDetectorBuilder.from_languages(
            Language.ENGLISH,
            Language.HINDI,
            Language.GUJARATI,
        ).build()
    except Exception:
        _LINGUA_DETECTOR = None
    return _LINGUA_DETECTOR


def _lingua_predict(text: str) -> Optional[str]:
    detector = _get_lingua_detector()
    if detector is None:
        return None
    try:
        lang = detector.detect_language_of(text)
    except Exception:
        return None
    if lang is None:
        return None
    code = lang.iso_code_639_1.name.lower()
    return code if code in {"en", "hi", "gu"} else None


def detect_script_counts(text: str) -> Dict[str, int]:
    return {
        "en": len(_LATIN_RE.findall(text)),
        "hi": len(_DEVA_RE.findall(text)),
        "gu": len(_GUJA_RE.findall(text)),
    }


def detect_segment_language(
    text: str,
    file_language: Optional[str] = None,
    use_lingua: bool = True,
    min_script_chars: int = 2,
) -> Dict[str, object]:
    """Tag one segment as en, hi, gu, mixed (e.g. hi-en), or fallback."""
    cleaned = (text or "").strip()
    counts = detect_script_counts(cleaned)
    total_alpha = sum(counts.values())

    if not cleaned or total_alpha == 0:
        return {
            "language": file_language or "unknown",
            "is_code_switched": False,
            "scripts": counts,
            "hinglish_hits": [],
            "method": "fallback",
        }

    words = [w.lower() for w in _LATIN_WORD_RE.findall(cleaned)]
    hinglish_hits = sorted({w for w in words if w in HINGLISH_STOPWORDS})

    active: List[Tuple[str, int]] = sorted(
        [(code, cnt) for code, cnt in counts.items() if cnt >= min_script_chars],
        key=lambda x: (-x[1], x[0]),
    )

    # 1. Mixed Unicode scripts in one segment (e.g., Devanagari + Latin ECE terms)
    if len(active) >= 2:
        return {
            "language": "-".join(code for code, _ in active),
            "is_code_switched": True,
            "scripts": counts,
            "hinglish_hits": hinglish_hits,
            "method": "unicode_script",
        }

    dominant = active[0][0] if active else max(counts, key=lambda k: counts[k])

    # 2. Pure Devanagari or Gujarati script
    if dominant in {"hi", "gu"}:
        return {
            "language": dominant,
            "is_code_switched": False,
            "scripts": counts,
            "hinglish_hits": hinglish_hits,
            "method": "unicode_script",
        }

    # 3. Latin-only: combine Hinglish stopwords with optional lingua detector
    lingua_lang = _lingua_predict(cleaned) if use_lingua else None

    if len(hinglish_hits) >= 2:
        return {
            "language": "hi-en",
            "is_code_switched": True,
            "scripts": counts,
            "hinglish_hits": hinglish_hits,
            "method": "hinglish_stopwords",
        }

    if len(hinglish_hits) == 1 and (lingua_lang == "hi" or len(words) <= 5):
        return {
            "language": "hi-en",
            "is_code_switched": True,
            "scripts": counts,
            "hinglish_hits": hinglish_hits,
            "method": "hinglish_plus_lingua" if lingua_lang == "hi" else "hinglish_stopwords",
        }

    if lingua_lang is not None:
        return {
            "language": lingua_lang,
            "is_code_switched": False,
            "scripts": counts,
            "hinglish_hits": hinglish_hits,
            "method": "lingua",
        }

    return {
        "language": "en",
        "is_code_switched": False,
        "scripts": counts,
        "hinglish_hits": hinglish_hits,
        "method": "unicode_script",
    }


def tag_segments(
    segments: Sequence[dict],
    file_language: Optional[str] = None,
    use_lingua: bool = True,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for idx, seg in enumerate(segments):
        tag = detect_segment_language(
            str(seg.get("text", "")),
            file_language=file_language,
            use_lingua=use_lingua,
        )
        results.append({
            "segment_index": idx,
            "start": seg.get("start"),
            "end": seg.get("end"),
            "file_language": file_language,
            "differs_from_file_language": (
                file_language is not None
                and tag["language"] != file_language
                and tag["language"] != "unknown"
            ),
            **tag,
            "text": seg.get("text", ""),
        })
    return results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Segment-level language & code-switching tagger (en / hi / gu)."
    )
    parser.add_argument("--input", type=Path, default=Path("outputs/medium/hi"))
    parser.add_argument("--no-lingua", action="store_true", help="Disable lingua detector.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input path not found: {args.input}")
        return

    use_lingua = not args.no_lingua
    if use_lingua:
        status = "enabled" if _get_lingua_detector() is not None else "unavailable (script fallback)"
        print(f"lingua-language-detector: {status}\n")

    paths = [args.input] if args.input.is_file() else sorted(args.input.rglob("*.json"))
    all_results: Dict[str, List[dict]] = {}

    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("status") != "success":
            continue
        lid = str(data.get("lecture_id") or path.stem)
        file_lang = data.get("detected_language")
        tagged = tag_segments(data.get("segments", []), file_language=file_lang, use_lingua=use_lingua)
        all_results[lid] = tagged

        mixed = [t for t in tagged if t["is_code_switched"] or t["differs_from_file_language"]]
        print(f"[{lid}] file_lang={file_lang} | segments={len(tagged)} | mixed/switched={len(mixed)}")
        for t in mixed:
            print(
                f"  seg {t['segment_index']} ({t['start']}-{t['end']}s): "
                f"lang={t['language']} cs={t['is_code_switched']} via={t['method']} | {t['text']}"
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved segment language tags -> {args.out}")


if __name__ == "__main__":
    main()