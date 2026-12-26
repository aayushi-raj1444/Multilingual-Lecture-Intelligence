import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel

from src.asr.transcribe import (
    AUDIO_EXTENSIONS,
    collect_audio_files,
    load_audio_ffmpeg,
    save_output,
    transcribe_audio,
)
from src.audio.features import extract_segment_features
from src.audio.slicer import save_audio_slice
from src.audio.storage import initialize_database, save_lecture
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
) -> LectureOutput:
    """Run validation -> optional preprocess -> ASR -> features -> NLP/reliability/conflicts -> JSON."""
    try:
        validate_audio_input(audio_path)

        audio_array: Optional[np.ndarray] = None
        acoustic_stats: Optional[AcousticStats] = None

        if use_preprocess:
            with tempfile.TemporaryDirectory(prefix="nebula_prep_") as tmp:
                audio_array, acoustic_stats = run_preprocess(
                    audio_path, Path(tmp)
                )
        else:
            audio_array = load_audio_ffmpeg(audio_path)

        result = transcribe_audio(
            audio_path=audio_path,
            model=model,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            preprocessed=use_preprocess,
            audio_array=audio_array,
            lecture_id=lecture_id,
        )

        # 1. Per-segment acoustic features & padded audio slices
        if result.status == "success" and audio_array is not None:
            audio_duration = len(audio_array) / 16000.0
            for index, segment in enumerate(result.segments, start=1):
                if segment.end <= segment.start or segment.start >= audio_duration:
                    continue

                features = extract_segment_features(
                    audio=audio_array,
                    start=segment.start,
                    end=segment.end,
                    text=segment.text or "",
                    sample_rate=16000,
                )

                segment.acoustic_stats = features["acoustic_stats"]
                segment.zcr = features["zcr"]
                segment.speech_rate_wps = features["speech_rate_wps"]

                try:
                    segment.audio_slice_path = save_audio_slice(
                        audio=audio_array,
                        start=segment.start,
                        end=segment.end,
                        output_dir=Path("temp") / "audio_slices" / lecture_id,
                        segment_index=index,
                        sample_rate=16000,
                    )
                except ValueError:
                    segment.audio_slice_path = None

        # 2. Assign clip-level acoustic stats BEFORE reliability evaluation runs
        if acoustic_stats is not None and result.status == "success":
            result.acoustic_stats = acoustic_stats

        # 3. Post-processing stages (never run on non-success ASR outputs)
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

            # B. Optional raw pass lookup / inline comparison (runs even if segments == [])
            raw_dict: Optional[dict] = raw_output
            if raw_dict is None and raw_dir is not None:
                try:
                    raw_dict = _load_raw_json(raw_dir, rel_path, lecture_id)
                except Exception as exc:
                    print(f"[WARN] Loading raw JSON failed for {lecture_id}: {exc}")

            if raw_dict is None and compare_raw and use_preprocess:
                try:
                    raw_audio = load_audio_ffmpeg(audio_path)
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
            "(Raw -> Optional Preprocess -> ASR -> Features -> "
            "Optional NLP -> Reliability/Confidence/Conflicts -> JSON)."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to one audio file or a directory of audio clips.",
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

    args = parser.parse_args()

    use_preprocess = not args.no_preprocess
    db_path = Path("data") / "nebula.db"
    initialize_database(db_path)
    use_nlp = not args.no_nlp

    audio_files = collect_audio_files(args.input)

    if not audio_files:
        fallback = make_error_output(
            lecture_id=args.input.stem or "empty_input",
            audio_file=args.input.name or str(args.input),
            error_msg=f"No supported audio files found in: {args.input}",
            preprocessed=use_preprocess,
        )
        out_path = args.output_dir / f"{fallback.lecture_id}_error.json"
        save_output(fallback, out_path)
        print(f"[ERROR] {fallback.error} -> {out_path}")
        return

    mode = "PREPROCESSED" if use_preprocess else "RAW (no-preprocess)"
    nlp_mode = "ON" if use_nlp else "OFF (--no-nlp)"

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
        for audio_path in audio_files:
            rel_path = (
                audio_path.relative_to(args.input)
                if args.input.is_dir()
                else Path(audio_path.name)
            )
            out_path = args.output_dir / rel_path.with_suffix(".json")

            err_result = make_error_output(
                lecture_id=audio_path.stem,
                audio_file=audio_path.name,
                error_msg=f"Model initialization failed: {exc}",
                preprocessed=use_preprocess,
            )
            save_output(err_result, out_path)
            print(f"  [ERROR] {err_result.error} -> {out_path}")

        return

    glossary = load_glossary() if use_nlp else None
    vad_filter = not args.no_vad

    ok_count = 0
    err_count = 0

    for audio_path in audio_files:
        rel_path = (
            audio_path.relative_to(args.input)
            if args.input.is_dir()
            else Path(audio_path.name)
        )
        lecture_id = audio_path.stem
        out_path = args.output_dir / rel_path.with_suffix(".json")

        print(f"Processing [{mode}]: {rel_path.as_posix()}")

        result = process_file(
            audio_path=audio_path,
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
        )

        try:
            save_lecture(result, db_path)
        except Exception as exc:
            print(f"  [WARN] SQLite save failed for {lecture_id}: {exc}")

        if result.status == "success":
            ok_count += 1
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
        else:
            err_count += 1
            print(f"  [ERROR] {result.error} -> {out_path}")

    print(
        f"\nDone ({mode}): "
        f"{ok_count} succeeded, {err_count} failed."
    )


if __name__ == "__main__":
    main()