import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

ALLOWED_TYPES = {"string", "int", "float", "date", "list"}
ALLOWED_RULES = {"label_colon"}

DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
)


def _extract_label_values(text: str) -> Dict[str, str]:
    """Extract all 'Label: Value' pairs from a document (case-insensitive label keys)."""
    found: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        label, value = line.split(":", 1)
        clean_label = re.sub(r"\s+", " ", label.strip().lstrip("#*- ")).lower()
        clean_value = value.strip()
        if clean_label:
            found[clean_label] = clean_value
    return found


def _parse_value(raw_value: str, expected_type: str) -> Tuple[bool, Any, str]:
    """Parse and validate a raw extracted string against the expected type."""
    if expected_type == "string":
        if not raw_value:
            return False, None, "value is empty"
        return True, raw_value, ""

    if expected_type == "int":
        # Reject decimals like "88.5" or non-integers
        if re.fullmatch(r"[+-]?\d+", raw_value):
            return True, int(raw_value), ""
        return False, None, f"value '{raw_value}' does not match type 'int'"

    if expected_type == "float":
        try:
            val = float(raw_value)
            if val != val or val in (float("inf"), float("-inf")):
                return False, None, f"value '{raw_value}' is not a finite float"
            return True, val, ""
        except ValueError:
            return False, None, f"value '{raw_value}' does not match type 'float'"

    if expected_type == "date":
        for fmt in DATE_FORMATS:
            try:
                dt = datetime.strptime(raw_value, fmt)
                return True, dt.strftime("%Y-%m-%d"), ""
            except ValueError:
                continue
        return (
            False,
            None,
            f"value '{raw_value}' does not match date formats YYYY-MM-DD / DD-MM-YYYY / DD/MM/YYYY / YYYY/MM/DD",
        )

    if expected_type == "list":
        items = [item.strip() for item in re.split(r"[,;]", raw_value) if item.strip()]
        if not items:
            return False, None, f"value '{raw_value}' produced an empty list"
        return True, items, ""

    return False, None, f"unsupported type '{expected_type}'"


def validate_draft_template(
    draft: Dict[str, Any],
    text: str,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Deterministically validate an LLM-suggested draft template against the source document.

    Checks:
      1. Structure: `fields` is a non-empty list, unique `field` names, valid `type` and `rule`.
      2. Label grounding: every suggested `label` literally exists before a colon in `text`.
      3. Type check: every extracted value parses cleanly as its declared `type`.

    Returns:
      (is_valid, errors, extracted_values)
    """
    errors: List[str] = []
    extracted: Dict[str, Any] = {}

    if not isinstance(draft, dict):
        return False, ["draft must be a dictionary"], {}

    fields = draft.get("fields")
    if not isinstance(fields, list) or len(fields) == 0:
        return False, ["'fields' must be a non-empty list"], {}

    label_map = _extract_label_values(text)
    seen_field_names = set()

    for idx, spec in enumerate(fields):
        if not isinstance(spec, dict):
            errors.append(f"field[{idx}]: entry must be a dict")
            continue

        field_name = str(spec.get("field", "")).strip()
        label = str(spec.get("label", "")).strip()
        expected_type = str(spec.get("type", "")).strip().lower()
        rule = str(spec.get("rule", "")).strip()

        # 1. Structural checks
        if not field_name:
            errors.append(f"field[{idx}]: missing 'field' name")
            continue
        if field_name in seen_field_names:
            errors.append(f"field '{field_name}': duplicate field name")
            continue
        seen_field_names.add(field_name)

        if expected_type not in ALLOWED_TYPES:
            errors.append(
                f"field '{field_name}': invalid type '{expected_type}' (allowed: {sorted(ALLOWED_TYPES)})"
            )
            continue

        if rule not in ALLOWED_RULES:
            errors.append(
                f"field '{field_name}': unsupported rule '{rule}' (expected 'label_colon')"
            )
            continue

        # 2. Label grounding check
        norm_label = re.sub(r"\s+", " ", label).lower()
        if not norm_label or norm_label not in label_map:
            errors.append(
                f"field '{field_name}': label '{label}' does not exist in document"
            )
            continue

        # 3. Type check
        raw_value = label_map[norm_label]
        ok, parsed_value, err_msg = _parse_value(raw_value, expected_type)
        if not ok:
            errors.append(f"field '{field_name}': {err_msg}")
            continue

        extracted[field_name] = parsed_value

    return len(errors) == 0, errors, extracted