import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

from src.asr.transcribe import (
    AUDIO_EXTENSIONS,
    load_audio_ffmpeg,
    transcribe_audio,
)
from src.audio.features import extract_segment_features
from src.audio.slicer import save_audio_slice
from src.extractors.base import BaseExtractor
from src.reliability.check import evaluate_lecture_output
from src.schema import AcousticStats, LectureOutput

logger = logging.getLogger(__name__)


def _make_error_output(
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


def _validate_audio_input(audio_path: Path) -> None:
    """Reject missing, unsupported, or 0-byte files before DSP/ASR runs."""
    if not audio_path.exists() or not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{audio_path.suffix or 'none'}' for {audio_path.name}"
        )
    if audio_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {audio_path.name}")


def _to_acoustic_stats(raw_stats: Any) -> Optional[AcousticStats]:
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


def _run_preprocess(
    audio_path: Path,
    temp_dir: Path,
) -> Tuple[np.ndarray, Optional[AcousticStats]]:
    """Run Member A's preprocessing in temp_dir and return (float32_audio, AcousticStats)."""
    from src.audio.preprocess import calculate_acoustic_metrics, preprocess_audio

    temp_out_wav = temp_dir / f"{audio_path.stem}_processed.wav"
    cleaned_path = preprocess_audio(
        input_path=str(audio_path),
        output_path=str(temp_out_wav),
        apply_denoising=True,
    )
    audio_array = load_audio_ffmpeg(Path(cleaned_path))
    raw_stats = calculate_acoustic_metrics(audio_array)
    return audio_array, _to_acoustic_stats(raw_stats)


def _process_one_segment(
    list_idx: int,
    segment_index: int,
    segment: Any,
    audio_array: np.ndarray,
    audio_duration: float,
    sample_rate: int,
    slice_dir: Optional[Path],
    file_name: str,
    extract_features_fn: Any,
    save_slice_fn: Any,
) -> Tuple[int, Optional[dict], Optional[str], bool]:
    """Extract features and save WAV slice for one segment (thread-safe)."""
    if segment.end <= segment.start or segment.start >= audio_duration:
        return list_idx, None, None, False

    features: Optional[dict] = None
    try:
        features = extract_features_fn(
            audio=audio_array,
            start=segment.start,
            end=segment.end,
            text=segment.text or "",
            sample_rate=sample_rate,
        )
    except Exception as exc:
        logger.warning(
            "Segment %d feature extraction failed for %s: %s",
            segment_index,
            file_name,
            exc,
        )

    slice_path_str: Optional[str] = None
    if slice_dir is not None:
        try:
            slice_path = save_slice_fn(
                audio=audio_array,
                start=segment.start,
                end=segment.end,
                output_dir=slice_dir,
                segment_index=segment_index,
                sample_rate=sample_rate,
            )
            slice_path_str = str(slice_path) if slice_path is not None else None
        except ValueError:
            slice_path_str = None
        except Exception as exc:
            logger.warning(
                "Segment %d audio slicing failed for %s: %s",
                segment_index,
                file_name,
                exc,
            )

    return list_idx, features, slice_path_str, True


class AudioExtractor(BaseExtractor):
    """Wraps NEBULA's existing audio preprocessing, ASR, feature extraction, and reliability flow."""

    supported_extensions: set[str] = set(AUDIO_EXTENSIONS)

    def extract(self, file_path: Path, **kwargs) -> LectureOutput:
        path = Path(file_path)
        lecture_id: str = kwargs.get("lecture_id") or path.stem
        model = kwargs.get("model")
        model_name: str = kwargs.get("model_name", "small")
        device: str = kwargs.get("device", "cpu")
        compute_type: str = kwargs.get("compute_type", "int8")
        beam_size: int = kwargs.get("beam_size", 5)
        vad_filter: bool = kwargs.get("vad_filter", True)
        preprocess: bool = kwargs.get("preprocess", True)
        run_nlp: bool = kwargs.get("run_nlp", True)
        glossary_path: Optional[Path] = kwargs.get("glossary_path")
        slice_dir: Optional[Path] = kwargs.get(
            "slice_dir", Path("temp") / "audio_slices" / lecture_id
        )
        sample_rate: int = kwargs.get("sample_rate", 16000)
        segment_workers: int = max(1, int(kwargs.get("segment_workers", 4)))
        model_lock = kwargs.get("model_lock")

        # Optional dependency hooks (allow pipeline.py tests to monkeypatch cleanly)
        validate_fn = kwargs.get("validate_fn", _validate_audio_input)
        preprocess_fn = kwargs.get("preprocess_fn", _run_preprocess)
        transcribe_fn = kwargs.get("transcribe_fn", transcribe_audio)
        extract_features_fn = kwargs.get("extract_features_fn", extract_segment_features)
        save_slice_fn = kwargs.get("save_slice_fn", save_audio_slice)

        try:
            validate_fn(path)

            if model is None:
                from faster_whisper import WhisperModel

                model = WhisperModel(model_name, device=device, compute_type=compute_type)

            audio_array: Optional[np.ndarray] = None
            acoustic_stats: Optional[AcousticStats] = None

            if preprocess:
                with tempfile.TemporaryDirectory(prefix="nebula_prep_") as temp_dir:
                    audio_array, acoustic_stats = preprocess_fn(path, Path(temp_dir))
            else:
                audio_array = load_audio_ffmpeg(path, sample_rate=sample_rate)

            if model_lock is not None:
                with model_lock:
                    result = transcribe_fn(
                        audio_path=path,
                        model=model,
                        model_name=model_name,
                        device=device,
                        compute_type=compute_type,
                        beam_size=beam_size,
                        vad_filter=vad_filter,
                        preprocessed=preprocess,
                        audio_array=audio_array,
                        lecture_id=lecture_id,
                    )
            else:
                result = transcribe_fn(
                    audio_path=path,
                    model=model,
                    model_name=model_name,
                    device=device,
                    compute_type=compute_type,
                    beam_size=beam_size,
                    vad_filter=vad_filter,
                    preprocessed=preprocess,
                    audio_array=audio_array,
                    lecture_id=lecture_id,
                )

            if result.status == "success" and audio_array is not None:
                audio_duration = len(audio_array) / float(sample_rate)

                if result.segments:
                    with ThreadPoolExecutor(max_workers=segment_workers) as executor:
                        futures = {
                            executor.submit(
                                _process_one_segment,
                                list_idx,
                                list_idx + 1,  # 1-based segment_index for save_audio_slice
                                segment,
                                audio_array,
                                audio_duration,
                                sample_rate,
                                slice_dir,
                                path.name,
                                extract_features_fn,
                                save_slice_fn,
                            ): list_idx
                            for list_idx, segment in enumerate(result.segments)
                        }
                        for future in as_completed(futures):
                            list_idx = futures[future]
                            try:
                                _, features, slice_path_str, processed = future.result()
                                if not processed:
                                    continue
                                seg = result.segments[list_idx]
                                if features is not None:
                                    seg.acoustic_stats = features["acoustic_stats"]
                                    seg.zcr = features["zcr"]
                                    seg.speech_rate_wps = features["speech_rate_wps"]
                                if slice_dir is not None:
                                    seg.audio_slice_path = slice_path_str
                            except Exception as exc:
                                logger.warning(
                                    "Segment %d post-processing failed for %s: %s",
                                    list_idx + 1,
                                    path.name,
                                    exc,
                                )

                if acoustic_stats is not None:
                    result.acoustic_stats = acoustic_stats

                if run_nlp:
                    try:
                        result = evaluate_lecture_output(
                            result=result,
                            glossary_path=glossary_path,
                            run_nlp=run_nlp,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Optional NLP/reliability evaluation failed for %s: %s",
                            path.name,
                            exc,
                        )

            return result

        except Exception as exc:
            return _make_error_output(
                lecture_id=lecture_id,
                audio_file=path.name,
                error_msg=str(exc),
                preprocessed=preprocess,
            )