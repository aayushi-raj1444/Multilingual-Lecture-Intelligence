
from pathlib import Path

import numpy as np
import soundfile as sf


SAMPLE_RATE = 16000
SLICE_PADDING_MS = 250


def save_audio_slice(
    audio: np.ndarray,
    start: float,
    end: float,
    output_dir: Path,
    segment_index: int,
    sample_rate: int = SAMPLE_RATE,
) -> str:
    """Save one timestamped mono audio segment as a PCM-16 WAV file."""

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if not np.isfinite(start) or not np.isfinite(end):
        raise ValueError("Timestamps must be finite")

    if start < 0 or end <= start:
        raise ValueError("Timestamps must satisfy 0 <= start < end")

    audio = np.asarray(audio, dtype=np.float32)

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite samples")

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    elif audio.ndim != 1:
        raise ValueError("Audio must be mono or multi-channel")

    padding_samples = int(sample_rate * SLICE_PADDING_MS / 1000)

    start_sample = int(start * sample_rate) - padding_samples
    end_sample = int(end * sample_rate) + padding_samples

    start_sample = max(0, start_sample)
    start_sample = min(start_sample, len(audio))
    end_sample = min(end_sample, len(audio))

    if end_sample <= start_sample:
        raise ValueError("Audio slice is empty or outside the recording")

    segment_audio = audio[start_sample:end_sample]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"segment_{segment_index:03d}.wav"

    sf.write(
        output_path,
        segment_audio,
        sample_rate,
        subtype="PCM_16",
    )

    return str(output_path)
