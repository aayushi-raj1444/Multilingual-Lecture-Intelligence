import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.templates.matcher import extract_document_signature

DEFAULT_TEMPLATES_DIR = Path("data/templates")
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "llama3.2"
ALLOWED_TYPES = {"string", "int", "float", "date", "list"}


def _build_prompt(text: str) -> str:
    """Ask Ollama for a strict field -> (label, type, rule) JSON schema."""
    return (
        "Extract every `Label: Value` line from the document as a JSON schema.\n"
        "Return ONLY valid JSON with key 'fields'.\n\n"
        "Example Input:\n"
        "Invoice ID: INV-90\n"
        "Total: 450.5\n\n"
        "Example Output:\n"
        '{"fields": [\n'
        '  {"field": "invoice_id", "label": "Invoice ID", "type": "string", "rule": "label_colon"},\n'
        '  {"field": "total", "label": "Total", "type": "float", "rule": "label_colon"}\n'
        "]}\n\n"
        "Rules:\n"
        "- Allowed types: string, int, float, date, list.\n"
        "- Always set rule to 'label_colon'.\n"
        "- Only include labels that literally appear before a colon in the document below.\n\n"
        f"Document:\n{text[:3000]}"
    )


def _normalize_fields(raw_fields: Any) -> Optional[List[Dict[str, str]]]:
    """Basic structural cleanup on the LLM's returned field list."""
    if not isinstance(raw_fields, list) or not raw_fields:
        return None

    cleaned: List[Dict[str, str]] = []
    for item in raw_fields:
        if not isinstance(item, dict):
            continue
        field_name = str(item.get("field", "")).strip()
        label = str(item.get("label", "")).strip()
        field_type = str(item.get("type", "string")).strip().lower()
        rule = str(item.get("rule", "label_colon")).strip() or "label_colon"

        if not field_name or not label:
            continue
        if field_type not in ALLOWED_TYPES:
            field_type = "string"

        cleaned.append({
            "field": field_name,
            "label": label,
            "type": field_type,
            "rule": rule,
        })

    return cleaned or None


def create_draft_template(
    text: str,
    template_id: Optional[str] = None,
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    timeout_sec: int = 30,
    save: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Step 2 (Create):
      Call local Ollama (structured JSON) to generate ONE DRAFT template
      mapping field -> (label, type, extraction rule).
      Returns None gracefully if Ollama is offline or returns invalid JSON.
    """
    t_dir = Path(templates_dir)
    if template_id is None:
        existing = list(t_dir.glob("*.json")) if t_dir.is_dir() else []
        template_id = f"draft_{len(existing) + 1:03d}"

    payload = json.dumps({
        "model": ollama_model,
        "prompt": _build_prompt(text),
        "format": "json",
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(
        ollama_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(body.get("response", "{}"))
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        print(
            f"[LLM OFFLINE] Could not reach Ollama at {ollama_url} ({exc}). "
            "Known formats continue working normally; routing this document to HUMAN_REVIEW."
        )
        return None
    except Exception as exc:
        print(f"[LLM ERROR] Invalid JSON returned by Ollama: {exc}")
        return None

    fields = _normalize_fields(parsed.get("fields"))
    if not fields:
        print("[LLM ERROR] Ollama response did not contain a valid non-empty 'fields' list.")
        return None

    # Reuse Step 1 signature so future docs match this DRAFT immediately
    sig = extract_document_signature(text)
    draft: Dict[str, Any] = {
        "template_id": template_id,
        "status": "DRAFT",
        "headings": sig["headings"],
        "labels": sig["labels"],
        "line_count": sig["line_count"],
        "fields": fields,
    }

    if save:
        t_dir.mkdir(parents=True, exist_ok=True)
        out_path = t_dir / f"{template_id}.json"
        out_path.write_text(
            json.dumps(draft, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return draft