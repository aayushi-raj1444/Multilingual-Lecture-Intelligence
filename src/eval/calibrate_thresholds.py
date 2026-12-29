import argparse
import csv
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.reliability.check import DEFAULT_THRESHOLDS, evaluate_segment


def load_wer_map(eval_csv: Path) -> Dict[str, float]:
    wer_map: Dict[str, float] = {}
    with eval_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lid = (row.get("lecture_id") or row.get("id") or "").strip()
            raw_wer = (row.get("wer") or "").strip()
            if not lid or not raw_wer:
                continue
            try:
                wer_map[lid] = float(raw_wer)
            except ValueError:
                continue
    return wer_map


def load_docs(pred_dir: Path, wer_map: Dict[str, float]) -> List[dict]:
    docs: List[dict] = []
    for path in sorted(pred_dir.rglob("*.json")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        lid = str(data.get("lecture_id") or path.stem).strip()
        if lid in wer_map:
            data["_resolved_id"] = lid
            docs.append(data)
    return docs


def call_eval_segment(
    seg: dict,
    clip_ac: Optional[dict],
    lang: Optional[str],
    suspected: List[dict],
    thresholds: Dict[str, float],
) -> Tuple[List[str], List[dict]]:
    """Support both (reasons, suggestions) tuple and legacy reasons-only list."""
    out = evaluate_segment(seg, clip_ac, lang, suspected, thresholds)
    if isinstance(out, tuple):
        return out[0], out[1]
    return list(out), []


def score_predictions(y_true: List[int], y_pred: List[int]) -> Tuple[float, float, float, int, int, int, int]:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    return float(p), float(r), float(f1), tp, fp, fn, tn


def fmt_row(row: dict) -> str:
    conf_s = f"{row['min_conf']:.2f}" if row["min_conf"] is not None else "off"
    term_s = "off" if row["min_term_score"] > 100 else f"{row['min_term_score']:.0f}"
    return (
        f"F1={row['f1']:.3f} | R={row['recall']:.3f} | P={row['precision']:.3f} "
        f"| TP={row['tp']:2d} FP={row['fp']:2d} FN={row['fn']:2d} TN={row['tn']:2d} "
        f"| nsp={row['nsp']:.2f} lp={row['lp']:.2f} cr_en={row['cr_en']:.1f} cr_hi={row['cr_hi']:.1f} "
        f"term>={term_s:<3} conf<{conf_s:<4} ratio>={row['min_ratio']:.2f}"
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Grid-sweep NEBULA Reliability Engine & NLP thresholds."
    )
    parser.add_argument("--pred-dir", type=Path, default=Path("outputs/w4_checked"))
    parser.add_argument("--eval-csv", type=Path, default=Path("outputs/eval_w4_preprocessed.csv"))
    parser.add_argument("--wer-thresh", type=float, default=0.15)
    parser.add_argument("--min-recall", type=float, default=0.90, help="Target recall for high-recall shortlist.")
    parser.add_argument("--csv-out", type=Path, default=Path("outputs/w4_calibration_grid.csv"))
    parser.add_argument(
        "--logprobs",
        type=float,
        nargs="+",
        default=[DEFAULT_THRESHOLDS["min_avg_logprob"]],
        help="Optional list of min_avg_logprob values to sweep (e.g., -1.2 -1.0 -0.8).",
    )
    args = parser.parse_args()

    wer_map = load_wer_map(args.eval_csv)
    docs = load_docs(args.pred_dir, wer_map)
    if not docs:
        print(f"No matching checked JSONs found in {args.pred_dir} for {args.eval_csv}")
        return

    y_true = [1 if wer_map[d["_resolved_id"]] >= args.wer_thresh else 0 for d in docs]
    pos_count = sum(y_true)
    print(f"Loaded {len(docs)} clips ({pos_count} high-WER >= {args.wer_thresh*100:.0f}%, {len(docs)-pos_count} clean/ok)")

    # Parameter grids (min_term_score=101.0 disables glossary suggestions for ablation)
    nsp_grid = [0.50, 0.60, 0.75, 0.85]
    cr_en_grid = [1.9, 2.1, 2.3]
    cr_hi_grid = [2.2, 2.4, 2.6]
    term_score_grid = [0.0, 85.0, 92.0, 101.0]
    conf_grid: List[Optional[float]] = [None, 0.45, 0.55, 0.65]
    ratio_grid = [0.0, 0.10, 0.20]

    def eval_config(
        nsp: float, lp: float, cr_en: float, cr_hi: float, min_term_score: float
    ) -> List[List[Tuple[bool, Optional[float]]]]:
        th = dict(DEFAULT_THRESHOLDS)
        th["max_no_speech_prob"] = nsp
        th["min_avg_logprob"] = lp
        th["max_compression_ratio_en"] = cr_en
        th["max_compression_ratio_hi"] = cr_hi

        per_clip_cache: List[List[Tuple[bool, Optional[float]]]] = []
        for d in docs:
            if str(d.get("status") or "success") != "success":
                per_clip_cache.append([(True, None)])
                continue
            clip_ac = d.get("acoustic_stats")
            lang = d.get("detected_language")
            ext = d.get("extracted_information") or {}
            suspected = [
                e for e in (ext.get("suspected_term_errors") or [])
                if isinstance(e, dict) and float(e.get("score") or 0.0) >= min_term_score
            ]
            clip_segs: List[Tuple[bool, Optional[float]]] = []
            for s in d.get("segments") or []:
                if not isinstance(s, dict):
                    continue
                if s.get("null_reason") is not None:
                    clip_segs.append((True, s.get("confidence_score")))
                    continue
                reasons, suggestions = call_eval_segment(s, clip_ac, lang, suspected, th)
                has_flag = bool(reasons) or bool(suggestions)
                clip_segs.append((has_flag, s.get("confidence_score")))
            per_clip_cache.append(clip_segs)
        return per_clip_cache

    def record_sweep(
        nsp: float, lp: float, cr_en: float, cr_hi: float, min_term: float,
        min_conf: Optional[float], min_ratio: float,
        cache: List[List[Tuple[bool, Optional[float]]]],
    ) -> dict:
        y_pred: List[int] = []
        for clip_segs in cache:
            n = len(clip_segs)
            if n == 0:
                y_pred.append(0)
                continue
            flagged = sum(
                1 for has_flag, conf in clip_segs
                if has_flag or (min_conf is not None and conf is not None and float(conf) < min_conf)
            )
            is_flagged = (flagged > 0) if min_ratio <= 0.0 else ((flagged / n) >= min_ratio)
            y_pred.append(1 if is_flagged else 0)
        p, r, f1, tp, fp, fn, tn = score_predictions(y_true, y_pred)
        return {
            "f1": round(f1, 4),
            "recall": round(r, 4),
            "precision": round(p, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "nsp": nsp, "lp": lp, "cr_en": cr_en, "cr_hi": cr_hi,
            "min_term_score": min_term,
            "min_conf": min_conf,
            "min_ratio": min_ratio,
        }

    # Print current defaults baseline first
    base_cache = eval_config(
        DEFAULT_THRESHOLDS["max_no_speech_prob"],
        DEFAULT_THRESHOLDS["min_avg_logprob"],
        DEFAULT_THRESHOLDS["max_compression_ratio_en"],
        DEFAULT_THRESHOLDS["max_compression_ratio_hi"],
        0.0,
    )
    baseline_row = record_sweep(
        DEFAULT_THRESHOLDS["max_no_speech_prob"],
        DEFAULT_THRESHOLDS["min_avg_logprob"],
        DEFAULT_THRESHOLDS["max_compression_ratio_en"],
        DEFAULT_THRESHOLDS["max_compression_ratio_hi"],
        0.0, None, 0.0, base_cache,
    )
    print("\nCurrent DEFAULT_THRESHOLDS Baseline:")
    print("  " + fmt_row(baseline_row))

    results: List[dict] = []
    # Evaluate expensive evaluate_segment() once per rule tuple, then sweep conf/ratio cheaply
    for nsp, lp, cr_en, cr_hi, min_term in itertools.product(
        nsp_grid, args.logprobs, cr_en_grid, cr_hi_grid, term_score_grid
    ):
        cache = eval_config(nsp, lp, cr_en, cr_hi, min_term)
        for min_conf, min_ratio in itertools.product(conf_grid, ratio_grid):
            results.append(record_sweep(nsp, lp, cr_en, cr_hi, min_term, min_conf, min_ratio, cache))

    results.sort(key=lambda x: (x["f1"], x["recall"], x["precision"]), reverse=True)

    print(f"\nTop 10 Threshold Combinations (ranked by F1 -> Recall -> Precision) [{len(results)} tested]:")
    for row in results[:10]:
        print("  " + fmt_row(row))

    high_rec = [x for x in results if x["recall"] >= args.min_recall]
    if high_rec:
        high_rec.sort(key=lambda x: (x["precision"], x["f1"], x["recall"]), reverse=True)
        print(f"\nTop 5 High-Recall Combinations (Recall >= {args.min_recall:.2f}, ranked by Precision):")
        for row in high_rec[:5]:
            print("  " + fmt_row(row))

    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved full calibration grid -> {args.csv_out}")


if __name__ == "__main__":
    main()