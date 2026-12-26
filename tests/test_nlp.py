from src.nlp.extract import (
    extract_keywords_from_segments,
    extract_lecture_info,
    load_glossary,
    match_glossary,
    unicode_tokenize,
)
from src.nlp.language import detect_segment_language


def test_empty_and_whitespace_transcripts():
    glossary = load_glossary()
    assert unicode_tokenize("") == []
    assert unicode_tokenize("   \n\t  ") == []
    assert extract_keywords_from_segments(["", "   "]) == []

    hits, errs = match_glossary("   \n\t ", glossary)
    assert hits == []
    assert errs == []

    info = extract_lecture_info("", [], glossary)
    assert info["keywords"] == []
    assert info["glossary_matches"] == []
    assert info["suspected_term_errors"] == []


def test_hindi_devanagari_preserves_matras():
    text = "मॉड्यूलेशन और चैनल डिग्रेडेशन के लिए फ़्रीक्वेंसी डोमेन।"
    tokens = unicode_tokenize(text)
    assert "मॉड्यूलेशन" in tokens
    assert "चैनल" in tokens
    assert "डिग्रेडेशन" in tokens
    assert "डोमेन" in tokens


def test_multi_word_ngrams_extracted():
    segments = [
        "Today we study Fourier transform in the frequency domain.",
        "The Fourier transform maps a time domain signal to the frequency domain.",
    ]
    kw_dicts = extract_keywords_from_segments(segments, top_k=10)
    terms = {item["term"] for item in kw_dicts}
    assert any("fourier transform" in t for t in terms) or any("frequency domain" in t for t in terms)


def test_exact_vs_corrupted_glossary_matches():
    glossary = load_glossary()
    text = "We analyze frequency domain signals and frequency dome artifacts, AM, and I am fine."
    hits, errs = match_glossary(text, glossary)

    hits_lower = {h.lower() for h in hits}
    assert "frequency domain" in hits_lower
    assert "am" in hits_lower  # uppercase AM matches

    suggested = {(e["raw"].lower(), e["suggested_term"].lower()) for e in errs}
    assert ("frequency dome", "frequency domain") in suggested


def test_language_detection_cases():
    en = detect_segment_language("Fourier transform converts time to frequency.", file_language="en", use_lingua=False)
    assert en["language"] == "en"
    assert en["is_code_switched"] is False

    hi = detect_segment_language("आज हम चैनल और मॉड्यूलेशन पढ़ेंगे।", file_language="hi", use_lingua=False)
    assert hi["language"] == "hi"
    assert hi["is_code_switched"] is False

    mixed = detect_segment_language("आज हम frequency domain और modulation पढ़ेंगे।", file_language="hi", use_lingua=False)
    assert mixed["is_code_switched"] is True
    assert "hi" in mixed["language"] and "en" in mixed["language"]

    hinglish = detect_segment_language("aaj hum modulation kaise kaam karta hai dekhenge", file_language="hi", use_lingua=False)
    assert hinglish["is_code_switched"] is True
    assert hinglish["language"] == "hi-en"

def test_tfidf_filters_generic_fillers_but_keeps_compound_terms():
    from src.nlp.extract import extract_keywords_from_segments

    segments = [
        "Welcome everybody, today we are dealing with superficial concepts because they obey systems theory.",
        "This non causal system allows us to see Fourier transform and shift invariance clearly.",
    ]
    kws = [item["term"] for item in extract_keywords_from_segments(segments, top_k=15)]

    for noisy in ("because", "dealing", "allows", "superficial", "obey", "concepts", "non"):
        assert noisy not in kws
    assert any("fourier" in k or "systems theory" in k or "non causal" in k for k in kws)