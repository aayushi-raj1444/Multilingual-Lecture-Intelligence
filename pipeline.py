import argparse
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from src.asr.transcribe import (
    collect_audio_files,
    save_output,
    transcribe_audio,
)
from src.schema import AcousticStats, LectureOutput


def run_preprocess(
    audio_path: Path, temp_dir: Path, apply_denoising: bool = True
) -> Tuple[np.ndarray, AcousticStats]:
    """Run teammate's preprocessing in temp_dir and return (1-D float32 audio, AcousticStats)."""
    from src.audio.preprocess import calculate_acoustic_metrics, preprocess_audio

    cleaned_wav = temp_dir / f"{audio_path.stem}_processed.wav"
    preprocess_audio(
        input_path=str(audio_path),
        output_path=str(cleaned_wav),
        apply_denoising=apply_denoising,
    )

    audio_array, _ = sf.read(cleaned_wav, dtype="float32")
    if audio_array.ndim > 1:
        audio_array = audio_array.mean(axis=1)
    audio_array = np.ascontiguousarray(audio_array, dtype=np.float32)

    raw_metrics = calculate_acoustic_metrics(audio_array)
    stats = AcousticStats(
        rms_volume=round(raw_metrics["rms_volume"], 6),
        estimated_snr_db=(
            round(raw_metrics["estimated_snr_db"], 4)
            if raw_metrics["estimated_snr_db"] is not None
            else None
        ),
        clipping_ratio=round(raw_metrics["clipping_ratio"], 6),
    )
    return audio_array, stats


def process_file(
    audio_path: Path,
    model: WhisperModel,
    output_path: Path,
    lecture_id: str,
    use_preprocess: bool,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
) -> LectureOutput:
    """Run one clip through optional preprocessing -> faster-whisper -> validated JSON."""
    try:
        audio_array: Optional[np.ndarray] = None
        acoustic_stats: Optional[AcousticStats] = None

        if use_preprocess:
            if not audio_path.exists() or not audio_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            # Temp folder auto-deletes after loading so data/raw and data/noisy stay untouched
            with tempfile.TemporaryDirectory(prefix="nebula_prep_") as tmp:
                audio_array, acoustic_stats = run_preprocess(audio_path, Path(tmp))

        # Avoid double-VAD trimming: preprocess_audio() already ran Riya's tuned SileroVAD
        effective_vad = False if use_preprocess else vad_filter

        result = transcribe_audio(
            audio_path=audio_path,
            model=model,
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=effective_vad,
            preprocessed=use_preprocess,
            audio_array=audio_array,
            lecture_id=lecture_id,
        )

        if acoustic_stats is not None and result.status == "success":
            result.acoustic_stats = acoustic_stats

    except Exception as exc:
        result = LectureOutput(
            lecture_id=lecture_id,
            audio_file=audio_path.name,
            preprocessed=use_preprocess,
            status="error",
            error=str(exc),
        )

    save_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NEBULA Week 1 CLI pipeline (Raw -> Optional Preprocess -> ASR -> JSON)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to one audio file or a directory of clips.",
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
        help="Disable built-in Silero VAD when running with --no-preprocess.",
    )
    args = parser.parse_args()

    use_preprocess = not args.no_preprocess
    audio_files = collect_audio_files(args.input)
    if not audio_files:
        print(f"No supported audio files found in: {args.input}")
        return

    mode = "PREPROCESSED" if use_preprocess else "RAW (no-preprocess)"
    print(
        f"Mode: {mode} | Loading faster-whisper '{args.model}' "
        f"({args.device}, {args.compute_type})..."
    )
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    vad_filter = not args.no_vad
    ok_count, err_count = 0, 0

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
        )

        if result.status == "success":
            ok_count += 1
            snr = (
                f"{result.acoustic_stats.estimated_snr_db:.1f}dB"
                if result.acoustic_stats and result.acoustic_stats.estimated_snr_db is not None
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

    print(f"\nDone ({mode}): {ok_count} succeeded, {err_count} failed.")


if __name__ == "__main__":
    main()