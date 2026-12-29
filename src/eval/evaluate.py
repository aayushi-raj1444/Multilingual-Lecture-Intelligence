import argparse
import csv
import json
import re
from pathlib import Path
from typing import Optional

import jiwer


def normalize_text(text: str) -> str:
    """Light normalization that preserves Hindi/Gujarati Unicode characters."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s\u0900-\u097F\u0A80-\u0AFF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def index_predictions(pred_dir: Path) -> dict[str, Path]:
    """Map lecture_id (and filename stem) to prediction JSON path recursively."""
    index: dict[str, Path] = {}
    if not pred_dir.exists():
        return index

    for path in pred_dir.rglob("*.json"):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            lecture_id = data.get("lecture_id") or path.stem
        except Exception:
            lecture_id = path.stem
        index[lecture_id] = path
        index.setdefault(path.stem, path)
    return index


def extract_hypothesis(pred_path: Path) -> tuple[Optional[str], str]:
    """Return (hypothesis_text, status_note). Returns (None, reason) on failure."""
    try:
        data = json.loads(pred_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"invalid_json: {exc}"

    if data.get("status") != "success":
        return None, f"status={data.get('status', 'unknown')}"

    segments = data.get("segments") or []
    text = " ".join(
        seg["text"].strip()
        for seg in segments
        if isinstance(seg, dict)
        and isinstance(seg.get("text"), str)
        and seg["text"].strip()
    )
    return text, "ok"


def evaluate(labels_dir: Path, pred_dir: Path, csv_out: Optional[Path] = None) -> None:
    label_files = sorted(labels_dir.glob("*.json"))
    if not label_files:
        print(f"No label JSON files found in: {labels_dir}")
        return

    pred_index = index_predictions(pred_dir)
    rows: list[dict] = []

    for label_path in label_files:
        label = json.loads(label_path.read_text(encoding="utf-8"))
        lecture_id = label.get("lecture_id") or label_path.stem
        language = label.get("language", "unknown")
        noise_level = label.get("noise_level", "unknown")
        ref_raw = label.get("reference_text", "")
        ref_norm = normalize_text(ref_raw)

        pred_path = pred_index.get(lecture_id) or pred_index.get(label_path.stem)

        if pred_path is None:
            wer, cer, note = 1.0, 1.0, "missing_prediction"
        else:
            hyp_raw, status_note = extract_hypothesis(pred_path)
            if hyp_raw is None:
                wer, cer, note = 1.0, 1.0, status_note
            elif not ref_norm:
                wer, cer, note = (
                    (0.0 if not normalize_text(hyp_raw) else 1.0),
                    (0.0 if not normalize_text(hyp_raw) else 1.0),
                    "empty_reference",
                )
            else:
                hyp_norm = normalize_text(hyp_raw)
                if not hyp_norm:
                    wer, cer, note = 1.0, 1.0, "empty_hypothesis"
                else:
                    wer = float(jiwer.wer(ref_norm, hyp_norm))
                    cer = float(jiwer.cer(ref_norm, hyp_norm))
                    note = "ok"

        rows.append({
            "lecture_id": lecture_id,
            "language": language,
            "noise_level": noise_level,
            "wer": round(wer, 4),
            "cer": round(cer, 4),
            "status": note,
        })

    print(f"\n{'ID':<22} {'LANG':<6} {'NOISE':<10} {'WER':>8} {'CER':>8}  STATUS")
    print("-" * 76)
    for r in rows:
        print(
            f"{r['lecture_id']:<22} {r['language']:<6} {r['noise_level']:<10} "
            f"{r['wer']*100:>7.2f}% {r['cer']*100:>7.2f}%  {r['status']}"
        )

    avg_wer = sum(r["wer"] for r in rows) / len(rows)
    avg_cer = sum(r["cer"] for r in rows) / len(rows)
    failed = sum(1 for r in rows if r["status"] != "ok")
    print("-" * 76)
    print(f"TOTAL FILES: {len(rows)} | FAILED/MISSING: {failed} | AVG WER: {avg_wer*100:.2f}% | AVG CER: {avg_cer*100:.2f}%\n")

    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved report -> {csv_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ASR JSON outputs against ground-truth labels using jiwer.")
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--pred-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional path to save CSV report.")
    args = parser.parse_args()
    evaluate(args.labels_dir, args.pred_dir, args.csv_out)


if __name__ == "__main__":
    main()
