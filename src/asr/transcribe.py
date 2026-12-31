import argparse
import inspect
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
from faster_whisper import WhisperModel

from src.schema import LectureOutput, ModelMetadata, Segment

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".mpeg", ".mpg", ".ogg", ".opus", ".flac", ".aac"
}


def load_audio_ffmpeg(audio_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode an audio file to a 16 kHz mono float32 NumPy waveform via FFmpeg.

    Bypasses faster-whisper's PyAV decoder (Python 3.14 compatibility) and
    creates no temporary WAV files on disk.
    """
    if not audio_path.exists() or not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads", "0",
        "-i", str(audio_path),
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        err_msg = result.stderr.decode("utf-8", errors="ignore").strip()
        tail = err_msg.splitlines()[-1] if err_msg else "FFmpeg decoding failed."
        raise RuntimeError(f"FFmpeg failed on {audio_path.name}: {tail}")

    audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        raise ValueError(f"Decoded audio is empty (0 samples): {audio_path.name}")
    return audio


def _build_transcribe_kwargs(
    model: WhisperModel,
    language: Optional[str],
    beam_size: int,
    vad_filter: bool,
    condition_on_previous_text: bool,
) -> dict:
    """Build model.transcribe() kwargs safely for both WhisperModel and test fakes."""
    kwargs = {
        "language": language,  # None -> auto-detect file-level language (en / hi / gu)
        "beam_size": beam_size,
        "vad_filter": vad_filter,
    }

    try:
        params = inspect.signature(model.transcribe).parameters
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        supports_task = accepts_var_kw or "task" in params
        supports_cond = accepts_var_kw or "condition_on_previous_text" in params
    except (TypeError, ValueError):
        is_real = isinstance(model, WhisperModel)
        supports_task = is_real
        supports_cond = is_real

    if supports_task:
        kwargs["task"] = "transcribe"
    if supports_cond:
        kwargs["condition_on_previous_text"] = condition_on_previous_text

    return kwargs


def transcribe_stream(
    audio_path: Path,
    model=None,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    preprocessed: bool = False,
    audio_array: Optional[np.ndarray] = None,
    lecture_id: Optional[str] = None,
    language: Optional[str] = None,
    condition_on_previous_text: bool = True,
):
    """Yield incremental metadata, Segment objects, and final LectureOutput."""
    path = Path(audio_path)
    lec_id = lecture_id or path.stem

    try:
        if model is None:
            model = WhisperModel(model_name, device=device, compute_type=compute_type)

        waveform = audio_array if audio_array is not None else load_audio_ffmpeg(path)
        waveform = np.ascontiguousarray(waveform, dtype=np.float32)

        if waveform.ndim != 1:
            raise ValueError(f"Expected 1-D mono waveform, got shape {waveform.shape}")
        if waveform.size == 0:
            raise ValueError(f"Audio waveform is empty: {path.name}")

        kwargs = _build_transcribe_kwargs(
            model=model,
            language=language or None,
            beam_size=beam_size,
            vad_filter=vad_filter,
            condition_on_previous_text=condition_on_previous_text,
        )
        raw_segments, info = model.transcribe(waveform, **kwargs)

        raw_prob = getattr(info, "language_probability", None)
        lang_prob = (
            round(min(max(float(raw_prob), 0.0), 1.0), 4)
            if raw_prob is not None
            else None
        )
        raw_duration = getattr(info, "duration", None)
        duration_sec = round(float(raw_duration), 2) if raw_duration is not None else None

        # 2. Yield detected language & duration immediately
        yield {
            "type": "metadata",
            "detected_language": getattr(info, "language", None),
            "language_probability": lang_prob,
            "duration_sec": duration_sec,
        }

        # 3. Yield each Segment lazily as it decodes
        collected: list[Segment] = []
        for s in raw_segments:
            raw_lp = getattr(s, "avg_logprob", None)
            raw_nsp = getattr(s, "no_speech_prob", None)
            raw_cr = getattr(s, "compression_ratio", None)

            seg = Segment(
                start=max(0.0, round(float(s.start), 2)),
                end=max(0.0, round(float(s.end), 2)),
                text=s.text.strip(),
                avg_logprob=round(float(raw_lp), 4) if raw_lp is not None else None,
                no_speech_prob=round(float(raw_nsp), 4) if raw_nsp is not None else None,
                compression_ratio=round(float(raw_cr), 4) if raw_cr is not None else None,
            )
            collected.append(seg)
            yield {"type": "segment", "segment": seg}

        metadata = ModelMetadata(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            language_mode="auto" if not language else language,
            duration_sec=duration_sec,
        )

        # 4. Yield completed LectureOutput
        yield {
            "type": "result",
            "output": LectureOutput(
                lecture_id=lec_id,
                audio_file=path.name,
                preprocessed=preprocessed,
                detected_language=getattr(info, "language", None),
                language_probability=lang_prob,
                model_metadata=metadata,
                segments=collected,
                status="success",
            ),
        }
    except Exception as exc:
        yield {
            "type": "result",
            "output": LectureOutput(
                lecture_id=lec_id,
                audio_file=path.name,
                preprocessed=preprocessed,
                status="error",
                error=str(exc),
            ),
        }


def transcribe_audio(
    audio_path: Path,
    model: WhisperModel,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    beam_size: int = 5,
    vad_filter: bool = True,
    preprocessed: bool = False,
    audio_array: Optional[np.ndarray] = None,
    lecture_id: Optional[str] = None,
    language: Optional[str] = None,
    condition_on_previous_text: bool = True,
) -> LectureOutput:
    """Transcribe one clip (auto-detect when language=None) and return LectureOutput."""
    resolved_id = lecture_id or audio_path.stem

    try:
        waveform = audio_array if audio_array is not None else load_audio_ffmpeg(audio_path)
        waveform = np.ascontiguousarray(waveform, dtype=np.float32)

        if waveform.ndim != 1:
            raise ValueError(f"Expected 1-D mono waveform, got shape {waveform.shape}")
        if waveform.size == 0:
            raise ValueError(f"Audio waveform is empty: {audio_path.name}")

        transcribe_kwargs = _build_transcribe_kwargs(
            model=model,
            language=language or None,
            beam_size=beam_size,
            vad_filter=vad_filter,
            condition_on_previous_text=condition_on_previous_text,
        )
        raw_segments, info = model.transcribe(waveform, **transcribe_kwargs)

        # Decoding runs lazily while iterating over raw_segments
        segments = [
            Segment(
                start=max(0.0, round(float(seg.start), 2)),
                end=max(0.0, round(float(seg.end), 2)),
                text=seg.text.strip(),
                avg_logprob=round(float(seg.avg_logprob), 4),
                no_speech_prob=round(float(seg.no_speech_prob), 4),
                compression_ratio=round(float(seg.compression_ratio), 4),
            )
            for seg in raw_segments
        ]

        lang_prob = min(max(float(info.language_probability), 0.0), 1.0)
        metadata = ModelMetadata(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            vad_filter=vad_filter,
            language_mode="auto",
            duration_sec=round(float(info.duration), 2),
        )

        return LectureOutput(
            lecture_id=resolved_id,
            audio_file=audio_path.name,
            preprocessed=preprocessed,
            detected_language=info.language,
            language_probability=round(lang_prob, 4),
            model_metadata=metadata,
            segments=segments,
            status="success",
        )

    except Exception as exc:
        return LectureOutput(
            lecture_id=resolved_id,
            audio_file=audio_path.name,
            preprocessed=preprocessed,
            status="error",
            error=str(exc),
        )


def save_output(result: LectureOutput, output_path: Path) -> None:
    """Write Pydantic-validated JSON as UTF-8 (preserves Devanagari/Gujarati)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")


def collect_audio_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
    # Missing path: pass through so transcribe_audio emits a status="error" JSON
    return [input_path]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NEBULA ASR transcription script using faster-whisper."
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
        default=Path("outputs"),
        help="Folder to save validated JSON files (default: outputs).",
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
        "--language",
        default=None,
        help="Optional ISO language code (e.g., hi, en, gu). Omit for auto-detect.",
    )
    parser.add_argument(
        "--no-condition-prev",
        action="store_true",
        help="Disable condition_on_previous_text to help reduce repetition loops.",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable built-in Silero VAD filtering.",
    )
    parser.add_argument(
        "--preprocessed",
        action="store_true",
        help="Mark output JSON as preprocessed (leave unset for raw baseline).",
    )
    args = parser.parse_args()

    audio_files = collect_audio_files(args.input)
    if not audio_files:
        print(f"No supported audio files found in: {args.input}")
        return

    print(f"Loading faster-whisper '{args.model}' ({args.device}, {args.compute_type})...")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    vad_filter = not args.no_vad
    condition_on_previous_text = not args.no_condition_prev
    for audio_path in audio_files:
        rel_path = (
            audio_path.relative_to(args.input)
            if args.input.is_dir()
            else Path(audio_path.name)
        )
        lecture_id = "_".join(rel_path.with_suffix("").parts)
        out_path = args.output_dir / rel_path.with_suffix(".json")

        print(f"Transcribing: {rel_path.as_posix()}")
        result = transcribe_audio(
            audio_path=audio_path,
            model=model,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            vad_filter=vad_filter,
            preprocessed=args.preprocessed,
            lecture_id=lecture_id,
            language=args.language,
            condition_on_previous_text=condition_on_previous_text,
        )
        save_output(result, out_path)

        if result.status == "success":
            print(
                f"  [OK] lang={result.detected_language} "
                f"(p={result.language_probability}), "
                f"segments={len(result.segments)} -> {out_path}"
            )
        else:
            print(f"  [ERROR] {result.error} -> {out_path}")


if __name__ == "__main__":
    main()