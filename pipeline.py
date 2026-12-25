import argparse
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
from src.reliability.check import DEFAULT_THRESHOLDS, evaluate_segment
from src.schema import AcousticStats, ExtractedInformation, LectureOutput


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
) -> LectureOutput:
    """Run validation -> optional preprocess -> ASR -> features -> optional NLP/reliability -> JSON."""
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
        if result.status == "success" and audio_array is not None:
            audio_duration = len(audio_array) / 16000.0
            for index, segment in enumerate(result.segments, start=1):
                if segment.end <= segment.start or segment.start >= audio_duration:
                    continue

                features = extract_segment_features(
                    audio=audio_array,
                    start=segment.start,
                    end=segment.end,
                    text=segment.text,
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

        # 2. Assign clip-level acoustic stats BEFORE reliability evaluation
        if acoustic_stats is not None and result.status == "success":
            result.acoustic_stats = acoustic_stats

        # 3. Optional NLP extraction & reliability evaluation (graceful fallback)
        if use_nlp and result.status == "success" and result.segments:
            try:
                for seg in result.segments:
                    lang_info = detect_segment_language(
                        seg.text,
                        file_language=result.detected_language,
                    )
                    seg.language = lang_info["language"]
                    seg.is_code_switched = bool(
                        lang_info["is_code_switched"]
                    )

                seg_texts = [
                    s.text for s in result.segments if s.text.strip()
                ]
                full_text = " ".join(seg_texts)
                active_glossary = (
                    glossary if glossary is not None else load_glossary()
                )

                info = extract_lecture_info(
                    full_text=full_text,
                    segments=seg_texts,
                    glossary=active_glossary,
                )
                result.extracted_information = ExtractedInformation(**info)
            except Exception as exc:
                print(
                    f"[WARN] Optional NLP extraction failed for {lecture_id}: {exc}"
                )

            try:
                clip_ac = (
                    result.acoustic_stats.model_dump()
                    if result.acoustic_stats is not None
                    else None
                )
                suspected = (
                    result.extracted_information.suspected_term_errors
                    if result.extracted_information is not None
                    else []
                )
                any_flagged = False
                for seg in result.segments:
                    reasons = evaluate_segment(
                        seg=seg.model_dump(),
                        clip_acoustic=clip_ac,
                        detected_language=result.detected_language,
                        suspected_errors=suspected,
                        thresholds=DEFAULT_THRESHOLDS,
                    )
                    if reasons:
                        seg.status = "needs_review"
                        seg.flag_reason = "; ".join(reasons)
                        any_flagged = True
                    else:
                        seg.status = "accepted"
                        seg.flag_reason = None
                result.review_required = any_flagged
            except Exception as exc:
                print(
                    f"[WARN] Optional reliability evaluation failed for {lecture_id}: {exc}"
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
            "NEBULA Week 2 CLI pipeline "
            "(Raw -> Optional Preprocess -> ASR -> Optional NLP/Reliability -> JSON)."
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
        help="Skip NLP keyword extraction, glossary matching, reliability evaluation, and segment language tagging.",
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
        )

        save_lecture(result, db_path)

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
                f"snr={snr}, segments={len(result.segments)} -> {out_path}"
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