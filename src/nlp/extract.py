import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

# Keep Latin letters/digits, hyphens, Devanagari (excluding danda ।/॥), and Gujarati
_NON_TOKEN_RE = re.compile(r"[^\w\s\u0900-\u0963\u0966-\u097F\u0A80-\u0AFF-]")
_DEVA_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]")
_LATIN_WORD_RE = re.compile(r"^[a-z0-9-]+$")
_CLAUSE_SPLIT_RE = re.compile(r"[,.;:?!()\[\]\u0964\u0965]+")
_CONTRACTION_DROP_RE = re.compile(r"\b\w+n't\b", flags=re.IGNORECASE)
_CONTRACTION_SUFFIX_RE = re.compile(r"'(?:ve|re|ll|m|d|s)\b", flags=re.IGNORECASE)

# Acronyms that collide with common lowercase words (e.g., "am", "pm")
CASE_SENSITIVE_ACRONYMS = {"AM", "FM", "PM"}

# Common English words that sit very close to short ECE terms without being ASR errors
COMMON_NON_ERROR_WORDS: Set[str] = {
    "doing", "going", "being", "having", "making", "taking", "giving", "coming",
    "looking", "using", "multiple", "multiply", "multiplying", "multiplied",
    "single", "input", "output", "original", "normal",
}

_MORPH_SUFFIXES = ("", "s", "es", "ed", "er", "ers", "ing", "ly", "ive")

# Blocked only as standalone 1-grams (kept inside phrases like "non causal")
_STANDALONE_ONLY_STOPWORDS: Set[str] = {
    "non", "sub", "pre", "post", "semi", "multi", "per", "via", "etc",
}

_KEEP_SHORT_LATIN: Set[str] = {
    "am", "fm", "pm", "ct", "mr", "ai", "dc", "ac", "rf", "1d", "2d", "3d", "db", "hz",
}

STOPWORDS: Set[str] = {
    # English + split contraction fragments + lecture fillers
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "as", "into", "about",
    "this", "that", "these", "those", "it", "its", "we", "our", "us", "you", "your",
    "they", "their", "he", "she", "him", "her", "me", "my",
    "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "should",
    "may", "might", "must", "shall", "so", "also", "very", "just", "here", "there",
    "now", "like", "not", "no", "all", "any", "many", "much", "more", "most", "some",
    "such", "both", "same", "other", "another", "each", "every", "everything", "nothing",
    "what", "which", "who", "whom", "how", "why", "whether", "because", "again", "quite",
    "still", "well", "one", "two", "three", "first", "second", "next", "last",
    "using", "used", "use", "get", "got", "going", "go", "goes", "come", "comes",
    "call", "called", "mean", "means", "okay", "ok", "right", "let", "lets",
    "ve", "re", "ll", "doesn", "don", "didn", "isn", "aren", "wasn", "weren",
    "won", "wouldn", "couldn", "shouldn", "haven", "hasn", "hadn", "ain",
    "really", "today", "try", "hope", "video", "please", "different", "important",
    "nice", "easy", "simply", "see", "seen", "look", "looks", "thing", "things",
    "way", "kind", "sort", "little", "lot", "big", "small", "new", "good",
    "give", "take", "make", "know", "think", "want", "need", "example", "examples",
    "course", "version", "applying", "applies", "follows", "follow",
    # Additional English function words & lecture-talk fillers
    "them", "than", "whose", "itself", "ourselves", "themselves",
    "anything", "something", "someone", "everyone", "anyone", "somewhere",
    "already", "yet", "always", "never", "often", "sometimes",
    "usually", "actually", "basically", "essentially", "generally", "particularly",
    "especially", "mainly", "mostly", "probably", "maybe", "perhaps",
    "rather", "slightly", "almost", "nearly", "only", "even", "ever",
    "however", "therefore", "thus", "hence", "although", "though", "while",
    "since", "until", "unless", "before", "after", "during", "between", "through",
    "without", "within", "over", "under", "above", "below", "around", "across",
    "along", "behind", "beyond", "against", "among", "off", "out", "down", "up",
    "back", "away", "too", "either", "neither", "instead", "otherwise",
    "dealing", "deal", "deals", "allows", "allow", "allowed", "denoted", "denote",
    "determine", "determined", "change", "changes", "changed", "obey", "obeys",
    "superficial", "concept", "concepts", "issue", "issues", "future", "side",
    "sides", "half", "whole", "rest", "amount", "amounts", "multiple", "dependent",
    "observations", "observation", "processed", "talking", "talk", "welcome",
    "everybody", "episode", "continue", "particular", "short", "recap", "useful",
    "understand", "general", "remember", "appearance", "visualize", "lots",
    "pretty", "certain", "specific", "various", "several", "obviously", "clearly",
    "easily", "exploring", "introducing", "looking", "forward", "couple", "bunch",
    "stuff", "question", "questions", "answer", "answers", "reason", "reasons",
    "fact", "facts", "case", "cases", "part", "parts", "yeah", "yes", "um", "uh",
    "people", "person", "trying", "tried", "explain", "explained", "explaining",
    "saying", "said", "say", "tell", "telling", "show", "showing", "shown",
    # Hindi (Devanagari) + common ASR conversational fillers observed in lectures
    "है", "हैं", "था", "थे", "थी", "हो", "होता", "होती", "होते", "हुआ", "हुई", "हुए",
    "होगा", "होगी", "होंगे", "का", "की", "के", "को", "में", "मे", "मै", "मैं",
    "से", "पर", "पे", "ने", "तक", "लिए", "साथ", "बारे", "बारमें",
    "और", "या", "तो", "भी", "ही", "कि", "जो", "जब", "तब", "तुब", "फिर", "पिर", "तिर",
    "अगर", "लेकिन", "यह", "वह", "इस", "उस", "ये", "वे", "इसे", "उसे", "उससे",
    "उसका", "उसकी", "उसके", "इसकी", "इसके", "इसका", "जिस", "जिसे", "जिसका", "जिसकी", "जिसके",
    "हम", "आप", "अपने", "अपना", "अपनी", "एक", "इक", "ऐक", "दो", "अब", "अभी",
    "यहाँ", "यहा", "वहाँ", "वहा", "जहाँ", "जहा", "जहाँपर", "जहांपर",
    "आगे", "पहले", "पेहले", "सिर्फ", "कुछ", "बहुत", "सभी", "सारे", "कोई",
    "कर", "करते", "करता", "करती", "करेंगे", "करूंगे", "करूंगा", "दूंगा", "किया", "करे", "करें",
    "बात", "बोलते", "भोलते", "रहा", "रहे", "रही", "रहां", "गया", "गई", "गए",
    "जाता", "जाती", "जाते", "जाके", "जागे", "आता", "आती", "आते", "परता",
    "देख", "दिख", "देखें", "देखेंगे", "निकालेंगे", "सकता", "सकती", "सकते",
    "नहीं", "नहां", "क्या", "क्यों", "कैसे", "कैसी", "कैसा", "जैसे", "जिससे",
    "मतलब", "माध्यम", "माद्यम", "जानकारी", "वाला", "वाली", "वाले", "अप", "ता",
    # Additional Hindi conversational fillers observed in sample_1–sample_5
    "देंगे", "देगा", "अगते", "जानकरी", "हानकारी",
    "बेसिकली", "वेसीकलि", "जाखे", "असका", "सावी", "अरेहित",
}

_DEVA_PHONETIC_MAP: Dict[str, str] = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ए": "e", "ऐ": "e",
    "ऍ": "e", "ओ": "o", "औ": "o", "ऑ": "o",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "e", "ॅ": "e",
    "ो": "o", "ौ": "o", "ॉ": "o", "ृ": "ri",
    "ं": "n", "ँ": "n", "ः": "h", "्": "", "़": "",
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n",
    "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n",
    "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "s", "ष": "s", "स": "s", "ह": "h",
}

DEFAULT_GLOSSARY_PATH = Path("data/glossary.json")


def _collapse_stutters(tokens: Sequence[str]) -> List[str]:
    """Collapse consecutive duplicate ASR stutters (e.g. 'system system' -> 'system')."""
    out: List[str] = []
    for tok in tokens:
        if not out or out[-1] != tok:
            out.append(tok)
    return out


def unicode_tokenize(text: str) -> List[str]:
    """Whitespace/Unicode tokenizer keeping Devanagari/Gujarati matras intact."""
    if not text:
        return []
    t = text.replace("\u2019", "'").replace("\u2018", "'")
    t = _CONTRACTION_DROP_RE.sub(" ", t)
    t = _CONTRACTION_SUFFIX_RE.sub("", t)
    t = _NON_TOKEN_RE.sub(" ", t.lower()).replace("_", " ")
    tokens: List[str] = []
    for raw in t.split():
        tok = raw.strip("-")
        if len(tok) >= 2:
            tokens.append(tok)
    return _collapse_stutters(tokens)


def _clause_word_tokens(clause: str) -> List[str]:
    """Split a clause into original-case tokens (splitting hyphens) for exact span tracking."""
    t = clause.replace("\u2019", "'").replace("\u2018", "'")
    t = _CONTRACTION_DROP_RE.sub(" ", t)
    t = _CONTRACTION_SUFFIX_RE.sub("", t)
    t = t.replace("-", " ")
    t = _NON_TOKEN_RE.sub(" ", t).replace("_", " ")
    return [tok for tok in t.split() if tok]


def to_phonetic_skeleton(text: str) -> str:
    """Fold Devanagari or Latin tokens into a coarse ASCII consonant skeleton."""
    if not text:
        return ""
    s = "".join(_DEVA_PHONETIC_MAP.get(ch, ch) for ch in text.lower())
    s = re.sub(r"tion|sion", "sn", s)
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = (
        s.replace("ph", "f")
        .replace("sh", "s")
        .replace("ch", "c")
        .replace("ck", "k")
        .replace("qu", "kv")
        .replace("q", "k")
        .replace("w", "v")
        .replace("x", "ks")
    )
    s = re.sub(r"[^a-z]", "", s)
    s = re.sub(r"(.)\1+", r"\1", s)
    if not s:
        return ""
    return s[0] + re.sub(r"[aeiou]", "", s[1:])


def _is_valid_ngram(term: str) -> bool:
    parts = term.split()
    if not parts:
        return False
    if len(parts) == 1:
        tok = parts[0]
        if tok in STOPWORDS or tok in _STANDALONE_ONLY_STOPWORDS:
            return False
        if len(tok) <= 2 and _LATIN_WORD_RE.match(tok) and tok not in _KEEP_SHORT_LATIN:
            return False
    else:
        if parts[0] in STOPWORDS or parts[-1] in STOPWORDS:
            return False
        # Drop 2-grams containing any stopword, or 3-grams that are mostly stopwords
        sw_count = sum(1 for p in parts if p in STOPWORDS)
        if sw_count >= len(parts) - 1:
            return False
    if all(part.isdigit() for part in parts):
        return False
    return True


def _build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=unicode_tokenize,
        token_pattern=None,
        lowercase=False,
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
    output: Dict[str, List[Dict[str, object]]] = {}
    valid_records: List[Dict[str, object]] = []

    for rec in records:
        lid = str(rec["lecture_id"])
        full_text = str(rec.get("full_text", ""))
        if not unicode_tokenize(full_text):
            output[lid] = []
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


def load_glossary(glossary_path: Path = DEFAULT_GLOSSARY_PATH) -> Dict[str, object]:
    """Load categories + devanagari_aliases from data/glossary.json."""
    if not glossary_path.exists():
        return {"categories": {}, "term_to_category": {}, "devanagari_aliases": {}}
    raw = json.loads(glossary_path.read_text(encoding="utf-8"))
    categories: Dict[str, List[str]] = {}
    term_to_cat: Dict[str, str] = {}
    for key, val in raw.items():
        if key == "devanagari_aliases" or not isinstance(val, list):
            continue
        clean_terms = [str(t).strip() for t in val if str(t).strip()]
        categories[key] = clean_terms
        for term in clean_terms:
            term_to_cat[term.lower()] = key
    aliases = raw.get("devanagari_aliases", {})
    if not isinstance(aliases, dict):
        aliases = {}
    return {
        "categories": categories,
        "term_to_category": term_to_cat,
        "devanagari_aliases": aliases,
    }


def _norm_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip()


def _is_inflection(a: str, b: str) -> bool:
    """Match trivial plural/tense variants (e.g., filter / filters)."""
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= 4 and long_ in {short + "s", short + "es", short + "ed", short + "ing"}:
        return True
    return False


def _is_morph_variant(a: str, b: str) -> bool:
    """Skip single-word derivational variants (e.g., amplified/amplifier, digitally/digital)."""
    if _is_inflection(a, b):
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= 4 and long_ in {short + "ly", short + "al", short + "ity", short + "y"}:
        return True
    prefix_len = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        prefix_len += 1
    if prefix_len >= 6:
        rem_a, rem_b = a[prefix_len:], b[prefix_len:]
        if rem_a in _MORPH_SUFFIXES and rem_b in _MORPH_SUFFIXES:
            return True
        if a[prefix_len - 1] == "e" and {rem_a, rem_b}.issubset({"d", "r", "rs", "s"}):
            return True
    return False


def match_glossary(
    text: str,
    glossary: Dict[str, object],
    latin_single_thresh: float = 88.0,
    latin_multi_thresh: float = 86.5,
    skeleton_thresh: float = 76.0,
) -> Tuple[List[str], List[Dict[str, object]]]:
    """Return (clean_glossary_matches, suspected_term_errors) for a transcript."""
    if not text or not text.strip():
        return [], []

    term_to_cat: Dict[str, str] = glossary.get("term_to_category", {})
    categories: Dict[str, List[str]] = glossary.get("categories", {})
    aliases: Dict[str, List[str]] = glossary.get("devanagari_aliases", {})

    all_terms: List[str] = []
    seen_terms: Set[str] = set()
    for terms in categories.values():
        for t in terms:
            tl = t.lower()
            if tl not in seen_terms:
                seen_terms.add(tl)
                all_terms.append(t)

    # Precompute term metadata and single-word English phonetic skeletons
    norm_terms: List[Tuple[str, str, List[str], int]] = []
    single_term_skels: List[Tuple[str, str]] = []
    for term in all_terms:
        nt = _norm_phrase(term)
        nt_words = nt.split()
        wc = len(nt_words)
        norm_terms.append((term, nt, nt_words, wc))
        if wc == 1 and _LATIN_WORD_RE.match(term.lower()) and term not in CASE_SENSITIVE_ACRONYMS:
            sk = to_phonetic_skeleton(term)
            if len(sk) >= 3:
                single_term_skels.append((term, sk))

    exact_hits: Set[str] = set()
    matched_raw_spans: Set[str] = set()

    # 1. Clause-split exact Latin matches (with span coverage for Step 3)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    clause_records: List[Tuple[List[str], List[Tuple[int, int]]]] = []

    for clause in clauses:
        orig_tokens = _clause_word_tokens(clause)
        if not orig_tokens:
            continue
        low_tokens = [tok.lower() for tok in orig_tokens]
        n_tok = len(orig_tokens)
        covered_spans: List[Tuple[int, int]] = []

        for term, nt, nt_words, wc in norm_terms:
            if wc > n_tok:
                continue
            if term in CASE_SENSITIVE_ACRONYMS:
                for i in range(n_tok - wc + 1):
                    if orig_tokens[i : i + wc] == [term]:
                        exact_hits.add(term)
                        matched_raw_spans.add(term.lower())
                        covered_spans.append((i, i + wc))
                continue

            for i in range(n_tok - wc + 1):
                if low_tokens[i : i + wc - 1] == nt_words[:-1] and _is_inflection(
                    low_tokens[i + wc - 1], nt_words[-1]
                ):
                    exact_hits.add(term)
                    matched_raw_spans.add(nt)
                    covered_spans.append((i, i + wc))

        clause_records.append((low_tokens, covered_spans))

    # 2. Exact canonical Devanagari aliases (danda ।/॥ excluded from boundary class)
    alias_set: Set[str] = set()
    for canonical, deva_list in aliases.items():
        for d_term in deva_list:
            alias_set.add(d_term)
            pat = re.compile(
                rf"(?<![\w\u0900-\u0963\u0966-\u097F]){re.escape(d_term)}(?![\w\u0900-\u0963\u0966-\u097F])"
            )
            if pat.search(text):
                exact_hits.add(canonical)
                matched_raw_spans.add(d_term)

    suspected_map: Dict[Tuple[str, str], Dict[str, object]] = {}

    def record_suspect(raw: str, suggested: str, score: float, match_type: str) -> None:
        key = (raw.lower(), suggested.lower())
        prev = suspected_map.get(key)
        if prev is None or score > float(prev["score"]):
            suspected_map[key] = {
                "raw": raw,
                "suggested_term": suggested,
                "score": round(float(score), 2),
                "match_type": match_type,
                "category": term_to_cat.get(suggested.lower(), "unknown"),
            }

    # 3. Clause-scoped Latin fuzzy matching on uncovered 1..4-grams
    for low_tokens, covered_spans in clause_records:
        n_tok = len(low_tokens)
        covered_idx: Set[int] = {
            idx for s, e in covered_spans for idx in range(s, e)
        }
        seen_ngrams: Set[Tuple[str, int]] = set()

        for size in (1, 2, 3, 4):
            for i in range(n_tok - size + 1):
                end = i + size
                chunk = low_tokens[i:end]
                if any(len(c) < 2 for c in chunk):
                    continue
                if chunk[0] in STOPWORDS or chunk[-1] in STOPWORDS:
                    continue
                if chunk[0].isdigit() or chunk[-1].isdigit():
                    continue
                if not all(_LATIN_WORD_RE.match(c) for c in chunk):
                    continue
                # Skip spans fully covered by exact glossary matches
                if all(idx in covered_idx for idx in range(i, end)):
                    continue

                phrase = " ".join(chunk)
                if len(phrase) < 5 or phrase in matched_raw_spans:
                    continue
                max_contained = max(
                    (e - s for s, e in covered_spans if s >= i and e <= end),
                    default=0,
                )
                sig = (phrase, max_contained)
                if sig in seen_ngrams:
                    continue
                seen_ngrams.add(sig)

                best: Optional[Tuple[str, float, str]] = None
                for term, nt, _, wc in norm_terms:
                    if term in CASE_SENSITIVE_ACRONYMS:
                        continue
                    # Don't match an exact-matched shorter span plus flanking words
                    if max_contained > 0 and wc <= max_contained:
                        continue
                    if wc == 1:
                        if size != 1 or len(nt) < 5 or phrase in COMMON_NON_ERROR_WORDS:
                            continue
                        if _is_morph_variant(phrase, nt):
                            continue
                    else:
                        if size < 2 or abs(size - wc) > 1:
                            continue
                        if _is_inflection(phrase, nt):
                            continue

                    score = fuzz.ratio(phrase, nt)
                    thresh = latin_single_thresh if wc == 1 else latin_multi_thresh
                    if thresh <= score < 100.0:
                        if best is None or score > best[1]:
                            best = (term, score, "latin_fuzzy")
                if best is not None:
                    record_suspect(phrase, best[0], best[1], best[2])

    # 4. Pure-Python phonetic Devanagari skeleton matching
    tokens = unicode_tokenize(text)
    for tok in set(tokens):
        if tok in STOPWORDS or tok in alias_set or tok in matched_raw_spans:
            continue
        if not _DEVA_RE.search(tok) or len(tok) < 3:
            continue
        tok_skel = to_phonetic_skeleton(tok)
        if len(tok_skel) < 3:
            continue

        best_sk: Optional[Tuple[str, float, str]] = None
        for term, cand_skel in single_term_skels:
            if len(tok_skel) == 3 or len(cand_skel) == 3:
                if tok_skel == cand_skel:
                    if best_sk is None or 100.0 > best_sk[1]:
                        best_sk = (term, 100.0, "phonetic_short")
                continue
            score = fuzz.ratio(tok_skel, cand_skel)
            if score >= skeleton_thresh:
                if best_sk is None or score > best_sk[1]:
                    best_sk = (term, score, "phonetic_skeleton")
        if best_sk is not None:
            record_suspect(tok, best_sk[0], best_sk[1], best_sk[2])

    # Drop shorter suspected sub-phrases fully contained inside a longer suspected match
    deduped: List[Dict[str, object]] = []
    seen_spans: List[str] = []
    for item in sorted(
        suspected_map.values(),
        key=lambda x: (-len(str(x["raw"]).split()), -float(x["score"]), str(x["raw"])),
    ):
        raw_l = str(item["raw"]).lower()
        if any(raw_l != span and f" {raw_l} " in f" {span} " for span in seen_spans):
            continue
        deduped.append(item)
        seen_spans.append(raw_l)

    deduped.sort(key=lambda x: (-float(x["score"]), str(x["raw"])))
    return sorted(exact_hits, key=str.lower), deduped


def infer_topic(
    glossary_matches: Sequence[str],
    suspected_errors: Sequence[Dict[str, object]],
    keywords: Sequence[str],
    glossary: Dict[str, object],
) -> Optional[str]:
    term_to_cat: Dict[str, str] = glossary.get("term_to_category", {})
    scores: Counter = Counter()
    for term in glossary_matches:
        cat = term_to_cat.get(term.lower())
        if cat:
            scores[cat] += 2.0
    for err in suspected_errors:
        cat = str(err.get("category", "unknown"))
        if cat != "unknown":
            scores[cat] += 0.5
    if scores:
        top_cat, _ = scores.most_common(1)[0]
        return top_cat.replace("_", " ").title()
    return keywords[0] if keywords else None


def extract_lecture_info(
    full_text: str,
    segments: Sequence[str],
    glossary: Dict[str, object],
    top_k: int = 10,
    corpus_keywords: Optional[Sequence[Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Build v2 ExtractedInformation dict for one lecture."""
    kw_dicts = (
        list(corpus_keywords)
        if corpus_keywords is not None
        else extract_keywords_from_segments(segments, top_k=top_k)
    )
    keywords = [str(item["term"]) for item in kw_dicts]
    glossary_matches, suspected = match_glossary(full_text, glossary)
    topic = infer_topic(glossary_matches, suspected, keywords, glossary)
    return {
        "topic": topic,
        "keywords": keywords,
        "glossary_matches": glossary_matches,
        "suspected_term_errors": suspected,
    }


def load_transcript_record(json_path: Path) -> Optional[Dict[str, object]]:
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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Extract TF-IDF keywords, ECE glossary matches, and suspected term errors."
    )
    parser.add_argument("--input", type=Path, default=Path("outputs/preprocessed"))
    parser.add_argument("--glossary", type=Path, default=DEFAULT_GLOSSARY_PATH)
    parser.add_argument("--mode", choices=("auto", "corpus", "segment"), default="auto")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Input path not found: {args.input}")
        return

    records = collect_records(args.input)
    if not records:
        print(f"No valid status='success' transcript JSON files found in: {args.input}")
        return

    glossary = load_glossary(args.glossary)
    kw_map = extract_keywords_corpus(records, top_k=args.top_k, mode=args.mode)
    output: Dict[str, dict] = {}

    print(f"Loaded {len(records)} transcripts | mode={args.mode} | top_k={args.top_k}\n")
    for rec in records:
        lid = str(rec["lecture_id"])
        info = extract_lecture_info(
            full_text=str(rec["full_text"]),
            segments=rec["segments"],
            glossary=glossary,
            top_k=args.top_k,
            corpus_keywords=kw_map.get(lid, []),
        )
        output[lid] = info
        err_preview = [
            f"{e['raw']}->{e['suggested_term']}({e['score']:.0f},{e['match_type']})"
            for e in info["suspected_term_errors"][:6]
        ]
        print(
            f"[{lid}] lang={rec['language']} | topic={info['topic']}\n"
            f"  keywords: {', '.join(info['keywords'][:8])}\n"
            f"  glossary_matches ({len(info['glossary_matches'])}): {', '.join(info['glossary_matches'][:8])}\n"
            f"  suspected_errors ({len(info['suspected_term_errors'])}): {', '.join(err_preview)}"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved NLP extraction preview -> {args.out}")


if __name__ == "__main__":
    main()