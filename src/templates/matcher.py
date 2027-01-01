import difflib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_TEMPLATES_DIR = Path("data/templates")

# Tuning thresholds
MATCH_THRESHOLD = 0.72
AMBIGUITY_MARGIN = 0.08

_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+)$", re.MULTILINE)
_LABEL_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _/\-]{1,40})\s*:\s*(.*)$", re.MULTILINE)


def extract_document_signature(text: str) -> Dict[str, Any]:
    """Extract headings, key:value labels, and simple layout cues from raw text."""
    headings = sorted({h.strip().lower() for h in _HEADING_RE.findall(text)})
    labels = sorted({m.group(1).strip().lower() for m in _LABEL_RE.finditer(text)})
    line_count = len([ln for ln in text.splitlines() if ln.strip()])

    return {
        "headings": headings,
        "labels": labels,
        "line_count": line_count,
    }


def load_saved_templates(templates_dir: Path = DEFAULT_TEMPLATES_DIR) -> List[Dict[str, Any]]:
    """Load all saved JSON templates from disk."""
    t_dir = Path(templates_dir)
    if not t_dir.is_dir():
        return []
    templates: List[Dict[str, Any]] = []
    for path in sorted(t_dir.glob("*.json")):
        try:
            templates.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return templates


def _sequence_ratio(a: str, b: str) -> float:
    """Compute difflib similarity ratio in [0.0, 1.0]."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def score_template(doc_sig: Dict[str, Any], template: Dict[str, Any]) -> float:
    """
    Weighted similarity score combining headings (0.35), labels (0.50),
    and layout line count (0.15).
    """
    doc_headings = " ".join(doc_sig.get("headings", []))
    tmpl_headings = " ".join(sorted(set(template.get("headings", []))))
    heading_score = _sequence_ratio(doc_headings, tmpl_headings)

    doc_labels = " ".join(doc_sig.get("labels", []))
    tmpl_labels = " ".join(sorted(set(template.get("labels", []))))
    label_score = _sequence_ratio(doc_labels, tmpl_labels)

    doc_lines = doc_sig.get("line_count", 0)
    tmpl_lines = template.get("line_count", doc_lines)
    max_lines = max(doc_lines, tmpl_lines, 1)
    layout_score = 1.0 - (abs(doc_lines - tmpl_lines) / max_lines)

    return (0.35 * heading_score) + (0.50 * label_score) + (0.15 * layout_score)


def match_template(
    text: str,
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    match_threshold: float = MATCH_THRESHOLD,
    ambiguity_margin: float = AMBIGUITY_MARGIN,
) -> Dict[str, Any]:
    """
    Step 1 (Match):
      Compare headings, labels, and layout against saved templates using difflib.
      If a document resembles two templates, route to HUMAN_REVIEW without guessing.
    """
    sig = extract_document_signature(text)
    if not sig["headings"] and not sig["labels"]:
        return {
            "status": "NO_MATCH",
            "template_id": None,
            "route": "HUMAN_REVIEW",
            "route_reasons": ["template_no_headings_or_labels"],
            "scores": [],
        }

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for tmpl in load_saved_templates(templates_dir):
        score = score_template(sig, tmpl)
        if score >= match_threshold:
            scored.append((score, tmpl))

    if not scored:
        return {
            "status": "NO_MATCH",
            "template_id": None,
            "route": "HUMAN_REVIEW",
            "route_reasons": ["no_matching_template"],
            "scores": [],
        }

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_tmpl = scored[0]
    top_scores = [(t["template_id"], round(s, 3)) for s, t in scored[:3]]

    # Ambiguity check: two templates are too close -> do NOT guess
    if len(scored) >= 2 and (best_score - scored[1][0]) < ambiguity_margin:
        second_score, second_tmpl = scored[1]
        return {
            "status": "AMBIGUOUS",
            "template_id": None,
            "route": "HUMAN_REVIEW",
            "route_reasons": [
                f"template_ambiguous:{best_tmpl['template_id']}({best_score:.2f})"
                f"_vs_{second_tmpl['template_id']}({second_score:.2f})"
            ],
            "scores": top_scores,
        }

    # Draft templates cannot auto-accept until promoted to ACTIVE
    if best_tmpl.get("status") != "ACTIVE":
        return {
            "status": "MATCHED_DRAFT",
            "template_id": best_tmpl["template_id"],
            "route": "HUMAN_REVIEW",
            "route_reasons": [f"template_draft_pending_approval:{best_tmpl['template_id']}"],
            "scores": top_scores,
        }

    return {
        "status": "MATCHED_ACTIVE",
        "template_id": best_tmpl["template_id"],
        "route": "AUTO_ACCEPT",
        "route_reasons": [],
        "scores": top_scores,
    }