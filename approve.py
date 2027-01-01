import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from src.templates.validator import validate_draft_template

DEFAULT_TEMPLATES_DIR = Path("data/templates")


def load_template(template_id: str, templates_dir: Path) -> Dict[str, Any]:
    path = templates_dir / f"{template_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Template '{template_id}' not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_template(template: Dict[str, Any], templates_dir: Path) -> Path:
    templates_dir.mkdir(parents=True, exist_ok=True)
    path = templates_dir / f"{template['template_id']}.json"
    path.write_text(
        json.dumps(template, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def preview_on_samples(template: Dict[str, Any], sample_paths: List[str]) -> bool:
    """Validate and preview the DRAFT template on 2–3 documents."""
    all_ok = True
    for raw_path in sample_paths[:3]:
        p = Path(raw_path)
        print(f"\n--- Preview: {p} ---")
        if not p.is_file():
            print(f"  [WARN] File not found: {p}")
            all_ok = False
            continue

        text = p.read_text(encoding="utf-8")
        is_valid, errors, extracted = validate_draft_template(template, text)
        print(f"  Valid    : {is_valid}")
        print(f"  Extracted: {json.dumps(extracted, ensure_ascii=False)}")
        if errors:
            print(f"  Errors   : {errors}")
            all_ok = False
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Review a DRAFT template on 2–3 documents and promote it to ACTIVE."
    )
    parser.add_argument("template_id", help="Template ID to review (e.g., draft_001)")
    parser.add_argument(
        "--samples",
        nargs="+",
        required=True,
        help="2–3 sample document paths to preview extraction on.",
    )
    parser.add_argument(
        "--templates-dir",
        default=str(DEFAULT_TEMPLATES_DIR),
        help="Directory containing template JSON files (default: data/templates).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive prompt and promote immediately.",
    )
    args = parser.parse_args()

    templates_dir = Path(args.templates_dir)
    try:
        tmpl = load_template(args.template_id, templates_dir)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("=" * 60)
    print(f"Template ID : {tmpl['template_id']}")
    print(f"Status      : {tmpl.get('status')}")
    print(f"Headings    : {tmpl.get('headings', [])}")
    print(f"Labels      : {tmpl.get('labels', [])}")
    print("Fields      :")
    for f in tmpl.get("fields", []):
        print(f"  - {f.get('field')} <- '{f.get('label')}' ({f.get('type')}, rule={f.get('rule')})")
    print("=" * 60)

    if len(args.samples) < 2:
        print("[WARN] Pass 2–3 documents via --samples for a full review.")

    all_ok = preview_on_samples(tmpl, args.samples)
    if not all_ok:
        print("\n[WARN] One or more preview documents failed validation.")

    if not args.yes:
        ans = input(
            f"\nPromote '{args.template_id}' from {tmpl.get('status')} to ACTIVE? [y/N]: "
        ).strip().lower()
        if ans != "y":
            print("Aborted. Template remains DRAFT (docs continue routing to HUMAN_REVIEW).")
            return 0

    tmpl["status"] = "ACTIVE"
    saved_path = save_template(tmpl, templates_dir)
    print(f"\n[OK] Promoted '{args.template_id}' to ACTIVE -> {saved_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())