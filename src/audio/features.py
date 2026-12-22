import numpy as np

from src.audio.preprocess import calculate_acoustic_metrics
from src.schema import AcousticStats


def extract_segment_features(
    audio: np.ndarray,
    start: float,
    end: float,
    text: str = "",
    sample_rate: int = 16000,
) -> dict:
    """Extract acoustic features for one Whisper timestamped segment."""

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if start < 0 or end <= start:
        raise ValueError("Segment timestamps must satisfy 0 <= start < end")

    audio = np.asarray(audio, dtype=np.float32)

    # Convert multi-channel audio to mono if necessary.
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    elif audio.ndim != 1:
        raise ValueError("Audio must be a mono or multi-channel array")

    # Convert timestamps (seconds) to sample indices.
    start_sample = int(start * sample_rate)
    end_sample = int(end * sample_rate)

    # Keep indices within the available audio.
    start_sample = min(start_sample, len(audio))
    end_sample = min(end_sample, len(audio))

    segment_audio = audio[start_sample:end_sample]
    duration = (end_sample - start_sample) / sample_rate

    # Reuse the project's existing acoustic-metrics calculation.
    metrics = calculate_acoustic_metrics(segment_audio)

    # Zero-crossing rate: proportion of adjacent samples
    # that change sign.
    if len(segment_audio) >= 2:
        zcr = float(
            np.mean(
                np.signbit(segment_audio[1:])
                != np.signbit(segment_audio[:-1])
            )
        )
    else:
        zcr = None

    # Speech rate: number of recognized words per second.
    words = text.split()
    speech_rate_wps = (
        float(len(words) / duration)
        if duration > 0 and words
        else None
    )

    return {
        "acoustic_stats": AcousticStats(**metrics),
        "zcr": zcr,
        "speech_rate_wps": speech_rate_wps,
    }
