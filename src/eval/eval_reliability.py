import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def _extract_reason_keys(seg: dict) -> List[str]:
    """Pull normalized reason names from a segment for error analysis."""
    keys: List[str] = []
    flag_reason = seg.get("flag_reason")
    if isinstance(flag_reason, str) and flag_reason.strip():
        for part in flag_reason.split(";"):
            label = part.strip().split(" (")[0].split(":")[0].strip()
            if label:
                keys.append(label)

    if seg.get("null_reason"):
        nr_key = str(seg["null_reason"]).split(" (")[0].strip()
        if nr_key and nr_key not in keys:
            keys.append(nr_key)
    
    if seg.get("terminology_suggestions"):
        keys.append("suspected_term_error")
    return keys


def load_eval_csv(eval_csv: Path) -> Dict[str, dict]:
    """Load clip-level WER and metadata produced by src/eval/evaluate.py."""
    wer_map: Dict[str, dict] = {}
    with eval_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lid = (row.get("lecture_id") or row.get("id") or "").strip()
            raw_wer = (row.get("wer") or "").strip()
            if not lid or not raw_wer:
                continue
            try:
                wer = float(raw_wer)
            except ValueError:
                continue
            wer_map[lid] = {
                "wer": wer,
                "language": (row.get("language") or "unknown").strip(),
                "noise_level": (row.get("noise_level") or "unknown").strip(),
                "eval_status": (row.get("status") or "ok").strip(),
            }
    return wer_map


def index_checked_jsons(pred_dir: Path) -> Dict[str, dict]:
    """Recursively load lecture transcript JSONs, skipping queue/report files."""
    docs: Dict[str, dict] = {}
    for path in sorted(pred_dir.rglob("*.json")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        # Skip non-lecture JSON files such as review_queue.json (a list)
        if not isinstance(data, dict):
            continue
        if "segments" not in data and data.get("status") not in ("success", "error"):
            continue
        lid = str(data.get("lecture_id") or path.stem).strip()
        docs[lid] = data
    return docs


def evaluate_flags(
    pred_dir: Path,
    eval_csv: Path,
    wer_thresh: float = 0.15,
    min_flag_ratio: float = 0.0,
    use_review_required: bool = False,
    csv_out: Optional[Path] = None,
) -> None:
    wer_map = load_eval_csv(eval_csv)
    if not wer_map:
        print(f"No valid WER rows found in {eval_csv}")
        return

    docs = index_checked_jsons(pred_dir)

    y_true: List[int] = []
    y_pred: List[int] = []
    detail_rows: List[dict] = []
    missing_ids: List[str] = []

    for lid in sorted(wer_map):
        meta = wer_map[lid]
        if lid not in docs:
            missing_ids.append(lid)
            continue

        data = docs[lid]
        status = str(data.get("status") or "success")
        segs = [s for s in (data.get("segments") or []) if isinstance(s, dict)]

        if status != "success":
            # Pipeline errors are penalized at 100% WER and always require review
            total_segs = len(segs)
            flagged_segs = total_segs
            flag_ratio = 1.0
            is_flagged = True
            top_reasons = f"pipeline_status={status}"
        else:
            total_segs = len(segs)
            flagged_list = [s for s in segs if s.get("status") == "needs_review"]
            flagged_segs = len(flagged_list)
            flag_ratio = (flagged_segs / total_segs) if total_segs else 0.0

            if use_review_required:
                is_flagged = bool(data.get("review_required"))
            elif min_flag_ratio <= 0.0:
                is_flagged = flagged_segs > 0
            else:
                is_flagged = flag_ratio >= min_flag_ratio

            reason_counter: Counter = Counter()
            for s in flagged_list:
                reason_counter.update(_extract_reason_keys(s))
            top_reasons = ", ".join(
                f"{k}({v})" for k, v in reason_counter.most_common(3)
            )

        actual = 1 if meta["wer"] >= wer_thresh else 0
        pred = 1 if is_flagged else 0
        y_true.append(actual)
        y_pred.append(pred)

        if actual == 1 and pred == 1:
            outcome = "TP"
        elif actual == 0 and pred == 1:
            outcome = "FP"
        elif actual == 1 and pred == 0:
            outcome = "FN"
        else:
            outcome = "TN"

        detail_rows.append(
            {
                "lecture_id": lid,
                "language": meta["language"],
                "noise_level": meta["noise_level"],
                "wer": round(meta["wer"], 4),
                "actual_high_wer": actual,
                "flagged_segs": flagged_segs,
                "total_segs": total_segs,
                "flag_ratio": round(flag_ratio, 4),
                "pred_flagged": pred,
                "outcome": outcome,
                "top_reasons": top_reasons,
            }
        )

    if not y_true:
        print(
            f"No matching lecture_ids between {pred_dir} and {eval_csv}. "
            "Check that both point to the same run."
        )
        return

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    # Explicitly pass labels=[0, 1] so single-class subsets never crash ravel() or report()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    mode = "review_required" if use_review_required else f"min_flag_ratio={min_flag_ratio:.2f}"
    print(f"Samples: {len(y_true)} | Missing in pred-dir: {len(missing_ids)}")
    if missing_ids:
        print(f"  Missing IDs: {', '.join(missing_ids)}")
    print(f"WER threshold: {wer_thresh * 100:.1f}% | Flag rule: {mode}")
    print("\nConfusion Matrix (rows=actual [clean, high_wer], cols=pred [ok, flagged]):")
    print(cm)
    print(f"TN={tn} | FP={fp} | FN={fn} | TP={tp}")
    print(f"Precision={precision:.3f} | Recall={recall:.3f} | F1={f1:.3f}\n")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["clean/ok", "high_wer"],
            zero_division=0,
        )
    )

    fns = sorted([r for r in detail_rows if r["outcome"] == "FN"], key=lambda x: -x["wer"])
    fps = sorted([r for r in detail_rows if r["outcome"] == "FP"], key=lambda x: -x["flag_ratio"])

    if fns:
        print(f"--- False Negatives: Missed High-WER Clips ({len(fns)}) ---")
        for r in fns:
            print(
                f"  {r['lecture_id']:<24} {r['language']}/{r['noise_level']:<5} "
                f"WER={r['wer']*100:6.2f}% | flagged={r['flagged_segs']}/{r['total_segs']}"
            )
    if fps:
        print(f"\n--- False Positives: Clean Clips Flagged ({len(fps)}) ---")
        for r in fps:
            print(
                f"  {r['lecture_id']:<24} {r['language']}/{r['noise_level']:<5} "
                f"WER={r['wer']*100:6.2f}% | flagged={r['flagged_segs']}/{r['total_segs']} "
                f"| {r['top_reasons']}"
            )

    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detail_rows)
        print(f"\nSaved per-clip reliability report -> {csv_out}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Evaluate Reliability Engine flags against actual high-WER clips using scikit-learn."
    )
    parser.add_argument("--pred-dir", type=Path, required=True, help="Checked JSON outputs dir.")
    parser.add_argument("--eval-csv", type=Path, required=True, help="Matching evaluate.py CSV.")
    parser.add_argument("--wer-thresh", type=float, default=0.15, help="Clip WER cutoff (default: 0.15).")
    parser.add_argument(
        "--min-flag-ratio",
        type=float,
        default=0.0,
        help="Min fraction of flagged segments to flag a clip (0.0 = any single segment).",
    )
    parser.add_argument(
        "--use-review-required",
        action="store_true",
        help="Use clip-level review_required field (includes conflicts) instead of segment ratio.",
    )
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional per-clip CSV report.")
    args = parser.parse_args()

    evaluate_flags(
        pred_dir=args.pred_dir,
        eval_csv=args.eval_csv,
        wer_thresh=args.wer_thresh,
        min_flag_ratio=args.min_flag_ratio,
        use_review_required=args.use_review_required,
        csv_out=args.csv_out,
    )


if __name__ == "__main__":
    main()