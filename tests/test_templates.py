import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from approve import load_template, save_template
from src.templates import generator, matcher, validator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_lab_doc(student: str, course: str = "EC301", date: str = "2027-01-01", score: str = "88") -> str:
    return (
        "# Lab Report\n"
        f"Student Name: {student}\n"
        f"Course Code: {course}\n"
        f"Date: {date}\n"
        f"Score: {score}\n"
    )


def _make_po_doc(po_num: int) -> str:
    return (
        "# Purchase Order\n"
        f"PO Number: PO-{po_num:03d}\n"
        f"Vendor: Vendor {po_num}\n"
        f"Total: {1000 + po_num}\n"
    )


def _active_lab_template() -> dict:
    return {
        "template_id": "lab_report_v1",
        "status": "ACTIVE",
        "headings": ["lab report"],
        "labels": ["course code", "date", "score", "student name"],
        "line_count": 5,
        "fields": [
            {"field": "student_name", "label": "Student Name", "type": "string", "rule": "label_colon"},
            {"field": "course_code", "label": "Course Code", "type": "string", "rule": "label_colon"},
            {"field": "date", "label": "Date", "type": "date", "rule": "label_colon"},
            {"field": "score", "label": "Score", "type": "int", "rule": "label_colon"},
        ],
    }


def _draft_po_template(template_id: str = "draft_po_001") -> dict:
    return {
        "template_id": template_id,
        "status": "DRAFT",
        "headings": ["purchase order"],
        "labels": ["po number", "total", "vendor"],
        "line_count": 4,
        "fields": [
            {"field": "po_number", "label": "PO Number", "type": "string", "rule": "label_colon"},
            {"field": "vendor", "label": "Vendor", "type": "string", "rule": "label_colon"},
            {"field": "total", "label": "Total", "type": "int", "rule": "label_colon"},
        ],
    }


def _resolve_doc(doc_text: str, templates_dir: Path, llm_fn, draft_id: str = "draft_001") -> dict:
    """Minimal dynamic flow tying matcher -> generator -> validator together."""
    match = matcher.match_template(doc_text, templates_dir=templates_dir)
    if match["status"] in ("MATCHED_ACTIVE", "MATCHED_DRAFT", "AMBIGUOUS"):
        return {"match": match, "llm_called": False, "draft_created": False}

    # NO_MATCH -> call LLM once to create a DRAFT template
    draft = llm_fn(doc_text, template_id=draft_id, save=False)
    if draft is None:
        return {
            "match": {
                "status": "LLM_OFFLINE",
                "route": "HUMAN_REVIEW",
                "template_id": None,
                "route_reasons": ["llm_offline_fallback"],
            },
            "llm_called": True,
            "draft_created": False,
        }

    is_valid, errors, extracted = validator.validate_draft_template(draft, doc_text)
    if not is_valid:
        return {
            "match": {
                "status": "INVALID_DRAFT",
                "route": "HUMAN_REVIEW",
                "template_id": None,
                "route_reasons": errors,
            },
            "llm_called": True,
            "draft_created": False,
        }

    save_template(draft, templates_dir)
    return {
        "match": {
            "status": "MATCHED_DRAFT",
            "route": "HUMAN_REVIEW",
            "template_id": draft["template_id"],
            "route_reasons": [f"template_draft_pending_approval:{draft['template_id']}"],
        },
        "llm_called": True,
        "draft_created": True,
        "extracted": extracted,
    }


# ---------------------------------------------------------------------------
# 1. Known format -> ACTIVE template used, ZERO LLM calls
# ---------------------------------------------------------------------------
def test_known_format_no_llm(tmp_path: Path):
    save_template(_active_lab_template(), tmp_path)
    llm_mock = MagicMock()

    res = _resolve_doc(_make_lab_doc("Aayushi"), tmp_path, llm_mock)

    assert res["match"]["status"] == "MATCHED_ACTIVE"
    assert res["match"]["route"] == "AUTO_ACCEPT"
    assert res["match"]["template_id"] == "lab_report_v1"
    assert res["llm_called"] is False
    llm_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 2. First doc in new format -> 1 DRAFT created, routed to HUMAN_REVIEW
# ---------------------------------------------------------------------------
def test_first_doc_new_format_creates_one_draft_and_reviews(tmp_path: Path):
    llm_mock = MagicMock(return_value=_draft_po_template("draft_po_001"))

    res = _resolve_doc(_make_po_doc(1), tmp_path, llm_mock, draft_id="draft_po_001")

    assert res["llm_called"] is True
    assert res["draft_created"] is True
    assert res["match"]["status"] == "MATCHED_DRAFT"
    assert res["match"]["route"] == "HUMAN_REVIEW"
    assert (tmp_path / "draft_po_001.json").is_file()
    llm_mock.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Similar doc after approval -> reused ACTIVE template, ZERO LLM calls
# ---------------------------------------------------------------------------
def test_similar_doc_after_approval_reused_no_llm(tmp_path: Path):
    draft = _draft_po_template("draft_po_001")
    save_template(draft, tmp_path)

    # Simulate approve.py promoting DRAFT -> ACTIVE
    loaded = load_template("draft_po_001", tmp_path)
    loaded["status"] = "ACTIVE"
    save_template(loaded, tmp_path)

    llm_mock = MagicMock()
    res = _resolve_doc(_make_po_doc(42), tmp_path, llm_mock)

    assert res["match"]["status"] == "MATCHED_ACTIVE"
    assert res["match"]["route"] == "AUTO_ACCEPT"
    assert res["match"]["template_id"] == "draft_po_001"
    assert res["llm_called"] is False
    llm_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 4. Ambiguous match resembling two templates -> HUMAN_REVIEW, no guessing
# ---------------------------------------------------------------------------
def test_ambiguous_match_routes_to_human_review(tmp_path: Path):
    save_template(
        {
            "template_id": "lecture_a",
            "status": "ACTIVE",
            "headings": ["lecture notes", "summary"],
            "labels": ["course", "date", "instructor", "topic"],
            "line_count": 6,
        },
        tmp_path,
    )
    save_template(
        {
            "template_id": "lecture_b",
            "status": "ACTIVE",
            "headings": ["lecture notes", "summary"],
            "labels": ["course", "date", "professor", "topic"],
            "line_count": 6,
        },
        tmp_path,
    )

    doc_ambiguous = (
        "# Lecture Notes\n"
        "Course: Signals and Systems\n"
        "Date: 2027-01-01\n"
        "Topic: Fourier Transform\n"
        "# Summary\n"
        "Key concepts covered.\n"
    )
    llm_mock = MagicMock()
    res = _resolve_doc(doc_ambiguous, tmp_path, llm_mock)

    assert res["match"]["status"] == "AMBIGUOUS"
    assert res["match"]["route"] == "HUMAN_REVIEW"
    assert res["match"]["template_id"] is None
    assert res["llm_called"] is False
    llm_mock.assert_not_called()


# ---------------------------------------------------------------------------
# 5. Invalid LLM label / wrong type / unsupported rule -> rejected by code
# ---------------------------------------------------------------------------
def test_invalid_llm_label_and_type_rejected():
    sample_doc = (
        "# Lab Report\n"
        "Student Name: Aayushi\n"
        "Course Code: EC301\n"
        "Date: 2027-01-01\n"
        "Score: 88.5\n"
    )
    bad_draft = {
        "template_id": "draft_bad",
        "status": "DRAFT",
        "headings": ["lab report"],
        "labels": ["course code", "date", "score", "student name"],
        "line_count": 5,
        "fields": [
            {"field": "student_name", "label": "Student Name", "type": "string", "rule": "label_colon"},
            {"field": "professor", "label": "Professor", "type": "string", "rule": "label_colon"},  # hallucinated
            {"field": "score", "label": "Score", "type": "int", "rule": "label_colon"},            # 88.5 != int
            {"field": "date", "label": "Date", "type": "date", "rule": "regex_custom"},            # unsupported rule
        ],
    }

    is_valid, errors, extracted = validator.validate_draft_template(bad_draft, sample_doc)

    assert is_valid is False
    assert len(errors) >= 3
    assert extracted.get("student_name") == "Aayushi"


# ---------------------------------------------------------------------------
# 6. 80 docs in 1 new format -> 1 DRAFT created (NOT 80), 1 LLM call
# ---------------------------------------------------------------------------
def test_80_docs_in_one_new_format_creates_single_draft(tmp_path: Path):
    llm_mock = MagicMock(return_value=_draft_po_template("draft_po_001"))

    drafts_created = 0
    for i in range(1, 81):
        res = _resolve_doc(_make_po_doc(i), tmp_path, llm_mock, draft_id=f"draft_po_{i:03d}")
        if res["draft_created"]:
            drafts_created += 1
        assert res["match"]["route"] == "HUMAN_REVIEW"

    assert drafts_created == 1
    assert llm_mock.call_count == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


# ---------------------------------------------------------------------------
# 7. LLM offline -> graceful message, returns None, known formats keep working
# ---------------------------------------------------------------------------
def test_llm_offline_graceful_message(tmp_path: Path, capsys):
    save_template(_active_lab_template(), tmp_path)

    # Known format keeps working without touching Ollama
    known_match = matcher.match_template(_make_lab_doc("Riya"), templates_dir=tmp_path)
    assert known_match["status"] == "MATCHED_ACTIVE"

    # Unknown format hits dead local port -> graceful [LLM OFFLINE] message, no crash
    draft = generator.create_draft_template(
        _make_po_doc(99),
        template_id="draft_offline",
        ollama_url="http://localhost:11999/api/generate",
        timeout_sec=1,
        save=False,
    )
    out = capsys.readouterr().out
    assert draft is None
    assert "LLM OFFLINE" in out