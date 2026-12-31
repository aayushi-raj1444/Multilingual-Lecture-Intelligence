import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel

from src.asr.transcribe import (
    AUDIO_EXTENSIONS,
    load_audio_ffmpeg,
    save_output,
    transcribe_audio,
)
from src.audio.features import extract_segment_features
from src.audio.slicer import save_audio_slice
from src.audio.storage import initialize_database, save_lecture
from src.extractors.audio import AudioExtractor
from src.extractors.base import ExtractorRegistry
from src.extractors.text import TextExtractor
from src.nlp.extract import extract_lecture_info, load_glossary
from src.nlp.language import detect_segment_language
from src.reliability.check import evaluate_lecture_output
from src.reliability.conflicts import (
    compute_pass_agreement_map,
    detect_all_conflicts,
)
from src.schema import (
    AcousticStats,
    ConflictRecord,
    ExtractedInformation,
    LectureOutput,
)

from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import threading

from src.extractors.base import ExtractorRegistry
from src.schema import LectureOutput

# Matches Week 2 confidence band cutoff ("low" < 0.45)
UNCERTAIN_CONFIDENCE_THRESHOLD = 0.45


def _infer_template_name(file_path: Path, result: LectureOutput) -> str:
    """Assign a stable template identifier for Member A's SQLite table."""
    if result.template:
        return result.template
    ext = file_path.suffix.lower()
    if ext in {".txt", ".md"}:
        return "text_notes_v1"
    if ext in {".wav", ".mp3", ".m4a", ".mpeg", ".mpg", ".ogg", ".opus", ".flac", ".aac"}:
        return "audio_lecture_v1"
    return "unknown_v1"


def route_record(
    result: LectureOutput,
    file_path: Optional[Path] = None,
    uncertain_threshold: float = UNCERTAIN_CONFIDENCE_THRESHOLD,
) -> Tuple[str, List[str]]:
    """
    Assign exactly one route: 'AUTO_ACCEPT' or 'HUMAN_REVIEW',
    collecting every triggered reason in route_reasons.
    """
    reasons: List[str] = []

    # 1. Pipeline / extraction error
    if result.status != "success":
        reasons.append(f"rule_failed:processing_error ({result.error or 'unknown error'})")

    # 2. Required top-level fields null
    if not result.lecture_id:
        reasons.append("required_field_null:lecture_id")
    if not result.audio_file:
        reasons.append("required_field_null:audio_file")

    # 3. Empty content
    if result.status == "success" and not result.segments:
        reasons.append("required_field_null:segments_empty")

    # 4. Conflicts detected
    if result.conflicts:
        reasons.append(f"conflict_exists:{len(result.conflicts)}_conflict(s)")

    # 5. Per-segment rules, nulls, and Week 2 confidence uncertainty
    failed_rules = 0
    null_text_segs = 0
    uncertain_segs = 0

    for idx, seg in enumerate(result.segments):
        if seg.status == "needs_review" or seg.flag_reason or seg.terminology_suggestions:
            failed_rules += 1
        if seg.text is None or seg.null_reason is not None:
            null_text_segs += 1
        if seg.confidence_score is not None and seg.confidence_score < uncertain_threshold:
            uncertain_segs += 1

    if failed_rules > 0:
        reasons.append(f"rule_failed:{failed_rules}_segment(s)_needs_review")
    if null_text_segs > 0:
        reasons.append(f"required_field_null:segment_text ({null_text_segs} segment(s))")
    if uncertain_segs > 0:
        reasons.append(
            f"uncertain_field:confidence_below_{uncertain_threshold} ({uncertain_segs} segment(s))"
        )

    route = "HUMAN_REVIEW" if reasons else "AUTO_ACCEPT"

    # Mutate result in-place so saved JSON & SQLite stay locked
    if file_path is not None:
        result.template = _infer_template_name(file_path, result)
    result.route = route  # type: ignore[assignment]
    result.route_reasons = reasons
    result.review_required = (route == "HUMAN_REVIEW")

    return route, reasons


def process_record(
    input_path: Path,
    output_path: Optional[Path] = None,
    lecture_id: Optional[str] = None,
    model: Any = None,
    use_preprocess: bool = True,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    use_nlp: bool = True,
    glossary: Optional[dict] = None,
    raw_dir: Optional[Path] = None,
    compare_raw: bool = False,
    rel_path: Optional[Path] = None,
    raw_output: Optional[dict] = None,
    registry: Optional[ExtractorRegistry] = None,
    model_lock: Optional[threading.Lock] = None,
) -> Dict[str, Any]:
    """
    Single entry point for the complete NEBULA pipeline.
    Returns a locked JSON-ready dict containing all Week 2 fields plus:
      - template
      - route ('AUTO_ACCEPT' | 'HUMAN_REVIEW')
      - route_reasons (list[str])
    """
    path = Path(input_path)
    lec_id = lecture_id or path.stem
    out_path = Path(output_path) if output_path is not None else Path("outputs") / f"{lec_id}.json"

    result = process_file(
        audio_path=path,
        model=model,
        output_path=out_path,
        lecture_id=lec_id,
        use_preprocess=use_preprocess,
        model_name=model_name,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
        vad_filter=vad_filter,
        use_nlp=use_nlp,
        glossary=glossary,
        raw_dir=raw_dir,
        compare_raw=compare_raw,
        rel_path=rel_path,
        raw_output=raw_output,
        registry=registry,
        model_lock=model_lock,
    )

    # Ensure template, route, and route_reasons are always populated and persisted
    route_record(result, file_path=path)
    save_output(result, out_path)

    return result.model_dump()


MODEL_LOCK = threading.Lock()


def make_error_output(
    lecture_id: str,
    audio_file: str,
    error_msg: str,
    preprocessed: bool = False,
) -> LectureOutput:
    """Create a schema-validated fallback error JSON object."""
    return LectureOutput(
        lecture_id=lecture_id or "unknown",
        audio_file=audio_file or "unknown",
        preprocessed=preprocessed,
        detected_language=None,
        language_probability=None,
        segments=[],
        status="error",
        error=error_msg,
    )


def validate_audio_input(audio_path: Path) -> None:
    """Reject missing, unsupported, or 0-byte files before DSP/ASR runs."""
    if not audio_path.exists() or not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{audio_path.suffix or 'none'}' for {audio_path.name}"
        )
    if audio_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {audio_path.name}")


def to_acoustic_stats(raw_stats: Any) -> Optional[AcousticStats]:
    """Normalize acoustic metrics into the locked AcousticStats model."""
    if raw_stats is None:
        return None

    if isinstance(raw_stats, AcousticStats):
        return raw_stats

    if isinstance(raw_stats, dict):
        return AcousticStats(
            rms_volume=raw_stats.get("rms_volume"),
            estimated_snr_db=raw_stats.get("estimated_snr_db"),
            clipping_ratio=raw_stats.get("clipping_ratio"),
            quality_score=raw_stats.get("quality_score"),
        )

    return AcousticStats(
        rms_volume=getattr(raw_stats, "rms_volume", None),
        estimated_snr_db=getattr(raw_stats, "estimated_snr_db", None),
        clipping_ratio=getattr(raw_stats, "clipping_ratio", None),
        quality_score=getattr(raw_stats, "quality_score", None),
    )


def run_preprocess(
    audio_path: Path, temp_dir: Path
) -> Tuple[np.ndarray, Optional[AcousticStats]]:
    """Run preprocessing and return (float32_audio, AcousticStats)."""
    from src.audio.preprocess import calculate_acoustic_metrics, preprocess_audio

    temp_out_wav = temp_dir / f"{audio_path.stem}_processed.wav"
    cleaned_path = preprocess_audio(
        input_path=str(audio_path),
        output_path=str(temp_out_wav),
        apply_denoising=True,
    )

    audio_array = load_audio_ffmpeg(Path(cleaned_path))
    raw_stats = calculate_acoustic_metrics(audio_array)
    return audio_array, to_acoustic_stats(raw_stats)


def _load_raw_json(
    raw_dir: Optional[Path],
    rel_path: Optional[Path],
    lecture_id: str,
) -> Optional[dict]:
    """Load a matching status='success' raw transcript JSON if available."""
    if raw_dir is None or not raw_dir.exists():
        return None

    candidates = []
    if rel_path is not None:
        candidates.append(raw_dir / rel_path.with_suffix(".json"))
    candidates.append(raw_dir / f"{lecture_id}.json")

    seen = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("status") == "success":
            return data

    # Fallback for nested layouts like outputs/w2_raw/raw/en/lecture_01.json
    for path in sorted(raw_dir.rglob(f"{lecture_id}.json")):
        if path in seen:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("status") == "success":
            return data

    return None


def build_default_registry() -> ExtractorRegistry:
    """Create the default NEBULA extractor registry (audio + text)."""
    registry = ExtractorRegistry()
    registry.register(AudioExtractor())
    registry.register(TextExtractor())
    return registry


def collect_input_files(
    input_path: Path,
    registry: ExtractorRegistry,
) -> list[Path]:
    """Collect all registry-supported files recursively, or pass single/missing files through."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p
            for p in input_path.rglob("*")
            if p.is_file() and registry.is_supported(p)
        )
    # Missing path: pass through so process_file() emits a valid status="error" JSON
    return [input_path]


def process_file(
    audio_path: Path,
    model: Any,
    output_path: Path,
    lecture_id: str,
    use_preprocess: bool,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    use_nlp: bool = True,
    glossary: Optional[dict] = None,
    raw_dir: Optional[Path] = None,
    compare_raw: bool = False,
    rel_path: Optional[Path] = None,
    raw_output: Optional[dict] = None,
    registry: Optional[ExtractorRegistry] = None,
    model_lock: Optional[threading.Lock] = None,
) -> LectureOutput:
    """Route any input file through ExtractorRegistry -> optional post-processing -> JSON."""
    active_registry = registry if registry is not None else build_default_registry()

    try:
        extractor = active_registry.get_extractor(audio_path)
    except ValueError as exc:
        result = make_error_output(
            lecture_id=lecture_id,
            audio_file=audio_path.name,
            error_msg=str(exc),
            preprocessed=use_preprocess,
        )
        save_output(result, output_path)
        return result

    try:
        result = extractor.extract(
            audio_path,
            model=model,
            lecture_id=lecture_id,
            preprocess=use_preprocess,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            run_nlp=False,
            slice_dir=Path("temp") / "audio_slices" / lecture_id,
            validate_fn=validate_audio_input,
            preprocess_fn=run_preprocess,
            transcribe_fn=transcribe_audio,
            extract_features_fn=extract_segment_features,
            save_slice_fn=save_audio_slice,
            model_lock=model_lock,
        )

        # Post-processing stages (never run on non-success outputs)
        if result.status == "success":
            # A. Optional NLP extraction & segment language tagging (--no-nlp skips cleanly)
            if use_nlp and result.segments:
                try:
                    for seg in result.segments:
                        if seg.text and seg.text.strip():
                            lang_info = detect_segment_language(
                                seg.text,
                                file_language=result.detected_language,
                            )
                            seg.language = lang_info["language"]
                            seg.is_code_switched = bool(
                                lang_info["is_code_switched"]
                            )

                    seg_texts = [
                        s.text.strip()
                        for s in result.segments
                        if s.text and s.text.strip()
                    ]
                    if seg_texts:
                        full_text = " ".join(seg_texts)
                        active_glossary = (
                            glossary if glossary is not None else load_glossary()
                        )
                        info = extract_lecture_info(
                            full_text=full_text,
                            segments=seg_texts,
                            glossary=active_glossary,
                        )
                        result.extracted_information = (
                            ExtractedInformation.model_validate(info)
                        )
                except Exception as exc:
                    print(
                        f"[WARN] Optional NLP extraction failed for {lecture_id}: {exc}"
                    )

            # Audio-specific post-processing: raw comparison, reliability, conflict detection
            if isinstance(extractor, AudioExtractor):
                # B. Optional raw pass lookup / inline comparison
                raw_dict: Optional[dict] = raw_output
                if raw_dict is None and raw_dir is not None:
                    try:
                        raw_dict = _load_raw_json(raw_dir, rel_path, lecture_id)
                    except Exception as exc:
                        print(f"[WARN] Loading raw JSON failed for {lecture_id}: {exc}")

                if raw_dict is None and compare_raw and use_preprocess:
                    try:
                        raw_audio = load_audio_ffmpeg(audio_path)
                        if model_lock is not None:
                            with model_lock:
                                raw_res = transcribe_audio(
                                    audio_path=audio_path,
                                    model=model,
                                    model_name=model_name,
                                    device=device,
                                    compute_type=compute_type,
                                    beam_size=beam_size,
                                    vad_filter=vad_filter,
                                    preprocessed=False,
                                    audio_array=raw_audio,
                                    lecture_id=lecture_id,
                                )
                        else:
                            raw_res = transcribe_audio(
                                audio_path=audio_path,
                                model=model,
                                model_name=model_name,
                                device=device,
                                compute_type=compute_type,
                                beam_size=beam_size,
                                vad_filter=vad_filter,
                                preprocessed=False,
                                audio_array=raw_audio,
                                lecture_id=lecture_id,
                            )
                        if raw_res.status == "success":
                            raw_dict = raw_res.model_dump()
                    except Exception as exc:
                        print(
                            f"[WARN] Raw comparison pass failed for {lecture_id}: {exc}"
                        )

                # C. Reliability + Confidence + Null enforcement (decoupled from src.nlp.extract)
                pass_agreement_map = {}
                if raw_dict is not None:
                    try:
                        pass_agreement_map = compute_pass_agreement_map(
                            raw_dict,
                            result.model_dump(),
                        )
                    except Exception as exc:
                        print(
                            f"[WARN] Pass agreement calculation failed for {lecture_id}: {exc}"
                        )

                try:
                    result = evaluate_lecture_output(
                        result,
                        run_nlp=False,
                        pass_agreement_map=pass_agreement_map or None,
                    )
                except Exception as exc:
                    print(
                        f"[WARN] Optional reliability/confidence evaluation failed "
                        f"for {lecture_id}: {exc}"
                    )

                # D. Conflict detection (raw vs. preprocessed + glossary vs. suspected errors)
                try:
                    raw_conflicts = detect_all_conflicts(
                        primary_output=result.model_dump(),
                        raw_output=raw_dict,
                    )
                    result.conflicts = [
                        ConflictRecord.model_validate(c) for c in raw_conflicts
                    ]
                    result.review_required = (
                        any(s.status == "needs_review" for s in result.segments)
                        or bool(result.conflicts)
                    )
                except Exception as exc:
                    print(
                        f"[WARN] Optional conflict detection failed for {lecture_id}: {exc}"
                    )

    except Exception as exc:
        result = make_error_output(
            lecture_id=lecture_id,
            audio_file=audio_path.name,
            error_msg=str(exc),
            preprocessed=use_preprocess,
        )

    save_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "NEBULA CLI pipeline "
            "(ExtractorRegistry -> Audio/Text Extraction -> "
            "Optional NLP -> Reliability/Confidence/Conflicts -> JSON)."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to one supported file or a directory of files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/preprocessed"),
        help="Directory for validated output JSON files.",
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Skip audio preprocessing (raw baseline A/B mode).",
    )
    parser.add_argument(
        "--no-nlp",
        action="store_true",
        help="Skip NLP keyword extraction, glossary matching, and segment language tagging.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional directory of precomputed raw JSONs for pass conflict detection.",
    )
    parser.add_argument(
        "--compare-raw",
        action="store_true",
        help="When preprocessing is enabled, also run a raw ASR pass for conflict detection.",
    )
    parser.add_argument("--model", default="small", help="Whisper model size.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="int8 for CPU, float16 for CUDA.",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="Beam width.")
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable built-in Silero VAD filtering.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker threads for batch processing (default: 1).",
    )
    args = parser.parse_args()

    workers = max(1, args.workers)
    use_preprocess = not args.no_preprocess
    db_path = Path("data") / "nebula.db"
    initialize_database(db_path)
    use_nlp = not args.no_nlp

    registry = build_default_registry()
    input_files = collect_input_files(args.input, registry)

    if not input_files:
        fallback = make_error_output(
            lecture_id=args.input.stem or "empty_input",
            audio_file=args.input.name or str(args.input),
            error_msg=f"No supported files found in: {args.input}",
            preprocessed=use_preprocess,
        )
        out_path = args.output_dir / f"{fallback.lecture_id}_error.json"
        save_output(fallback, out_path)
        print(f"[ERROR] {fallback.error} -> {out_path}")
        return

    mode = "PREPROCESSED" if use_preprocess else "RAW (no-preprocess)"
    nlp_mode = "ON" if use_nlp else "OFF (--no-nlp)"

    needs_whisper = any(AudioExtractor.supports(p) for p in input_files)
    model = None

    if needs_whisper:
        print(
            f"Mode: {mode} | NLP: {nlp_mode} | "
            f"Loading faster-whisper '{args.model}' "
            f"({args.device}, {args.compute_type})..."
        )

        try:
            model = WhisperModel(
                args.model,
                device=args.device,
                compute_type=args.compute_type,
            )
        except Exception as exc:
            for file_path in input_files:
                rel_path = (
                    file_path.relative_to(args.input)
                    if args.input.is_dir()
                    else Path(file_path.name)
                )
                out_path = args.output_dir / rel_path.with_suffix(".json")

                err_result = make_error_output(
                    lecture_id=file_path.stem,
                    audio_file=file_path.name,
                    error_msg=f"Model initialization failed: {exc}",
                    preprocessed=use_preprocess,
                )
                save_output(err_result, out_path)
                print(f"  [ERROR] {err_result.error} -> {out_path}")

            return
    else:
        print(f"Mode: {mode} | NLP: {nlp_mode} | Text-only batch (skipping Whisper load)...")

    glossary = load_glossary() if use_nlp else None
    vad_filter = not args.no_vad

    ok_count = 0
    err_count = 0

    def _finalize_result(
        result: LectureOutput,
        lecture_id: str,
        out_path: Path,
    ) -> bool:
        try:
            save_lecture(result, db_path)
        except Exception as exc:
            print(f"  [WARN] SQLite save failed for {lecture_id}: {exc}")

        if result.status == "success":
            snr = (
                f"{result.acoustic_stats.estimated_snr_db:.1f}dB"
                if result.acoustic_stats
                and result.acoustic_stats.estimated_snr_db is not None
                else "n/a"
            )
            print(
                f"  [OK] lang={result.detected_language} "
                f"(p={result.language_probability}), "
                f"preprocessed={result.preprocessed}, "
                f"snr={snr}, segments={len(result.segments)}, "
                f"conflicts={len(result.conflicts)}, "
                f"review_required={result.review_required} -> {out_path}"
            )
            return True

        print(f"  [ERROR] {result.error} -> {out_path}")
        return False

    if workers == 1:
        for file_path in input_files:
            rel_path = (
                file_path.relative_to(args.input)
                if args.input.is_dir()
                else Path(file_path.name)
            )
            lecture_id = file_path.stem
            out_path = args.output_dir / rel_path.with_suffix(".json")

            print(f"Processing [{mode}]: {rel_path.as_posix()}")

            result = process_file(
                audio_path=file_path,
                model=model,
                output_path=out_path,
                lecture_id=lecture_id,
                use_preprocess=use_preprocess,
                model_name=args.model,
                device=args.device,
                compute_type=args.compute_type,
                beam_size=args.beam_size,
                vad_filter=vad_filter,
                use_nlp=use_nlp,
                glossary=glossary,
                raw_dir=args.raw_dir,
                compare_raw=args.compare_raw,
                rel_path=rel_path,
                registry=registry,
                model_lock=MODEL_LOCK,
            )

            if _finalize_result(result, lecture_id, out_path):
                ok_count += 1
            else:
                err_count += 1
    else:
        print(f"Running batch with {workers} worker threads (Whisper inference locked)...")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {}
            for file_path in input_files:
                rel_path = (
                    file_path.relative_to(args.input)
                    if args.input.is_dir()
                    else Path(file_path.name)
                )
                lecture_id = file_path.stem
                out_path = args.output_dir / rel_path.with_suffix(".json")

                fut = executor.submit(
                    process_file,
                    audio_path=file_path,
                    model=model,
                    output_path=out_path,
                    lecture_id=lecture_id,
                    use_preprocess=use_preprocess,
                    model_name=args.model,
                    device=args.device,
                    compute_type=args.compute_type,
                    beam_size=args.beam_size,
                    vad_filter=vad_filter,
                    use_nlp=use_nlp,
                    glossary=glossary,
                    raw_dir=args.raw_dir,
                    compare_raw=args.compare_raw,
                    rel_path=rel_path,
                    registry=registry,
                    model_lock=MODEL_LOCK,
                )
                future_map[fut] = (file_path, rel_path, lecture_id, out_path)

            for fut in as_completed(future_map):
                file_path, rel_path, lecture_id, out_path = future_map[fut]
                print(f"Completed [{mode}]: {rel_path.as_posix()}")
                try:
                    result = fut.result()
                except Exception as exc:
                    result = make_error_output(
                        lecture_id=lecture_id,
                        audio_file=file_path.name,
                        error_msg=str(exc),
                        preprocessed=use_preprocess,
                    )
                    save_output(result, out_path)

                if _finalize_result(result, lecture_id, out_path):
                    ok_count += 1
                else:
                    err_count += 1

    print(
        f"\nDone ({mode}): "
        f"{ok_count} succeeded, {err_count} failed."
    )


if __name__ == "__main__":
    main()