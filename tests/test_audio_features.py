import numpy as np
import pytest

from src.audio.features import extract_segment_features


SAMPLE_RATE = 16000


def test_extract_features_from_valid_segment():
    t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    audio = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    result = extract_segment_features(
        audio, 0.5, 1.5, "signal processing lecture test"
    )

    stats = result["acoustic_stats"]
    assert stats.rms_volume == pytest.approx(0.1414, abs=0.001)
    assert stats.clipping_ratio == 0.0
    assert stats.estimated_snr_db is not None
    assert result["zcr"] == pytest.approx(0.0549, abs=0.002)
    assert result["speech_rate_wps"] == 4.0


def test_stereo_audio_is_converted_to_mono():
    audio = np.ones((SAMPLE_RATE, 2), dtype=np.float32) * 0.2

    result = extract_segment_features(audio, 0, 1, "test")

    assert result["acoustic_stats"].rms_volume == pytest.approx(0.2)


def test_silence_is_handled():
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

    result = extract_segment_features(audio, 0, 1, "silence test")

    assert result["acoustic_stats"].rms_volume == 0.0
    assert result["acoustic_stats"].clipping_ratio == 0.0
    assert result["acoustic_stats"].estimated_snr_db is None


def test_segment_outside_audio_returns_empty_metrics():
    audio = np.ones(SAMPLE_RATE, dtype=np.float32) * 0.2

    result = extract_segment_features(audio, 2, 3, "outside audio")

    assert result["acoustic_stats"].rms_volume == 0.0
    assert result["zcr"] is None
    assert result["speech_rate_wps"] is None


@pytest.mark.parametrize(
    "start,end",
    [(-1, 1), (1, 1), (2, 1)],
)
def test_invalid_timestamps_raise_error(start, end):
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

    with pytest.raises(ValueError):
        extract_segment_features(audio, start, end)


def test_invalid_sample_rate_raises_error():
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)

    with pytest.raises(ValueError):
        extract_segment_features(audio, 0, 1, sample_rate=0)
