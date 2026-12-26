import numpy as np
from src.audio.preprocess import calculate_acoustic_metrics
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
def make_speech_with_noise(noise_std):
    """Create speech bursts with background noise and quiet regions."""
    rng = np.random.default_rng(42)

    duration = 2
    t = np.arange(SAMPLE_RATE * duration) / SAMPLE_RATE

    # Speech is active only between 0.4 and 1.6 seconds.
    speech = np.zeros_like(t)
    active = (t >= 0.4) & (t <= 1.6)

    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t[active])
    speech[active] = (
        0.2 * envelope * np.sin(2 * np.pi * 220 * t[active])
    )

    noise = rng.normal(0, noise_std, len(t))

    return (speech + noise).astype(np.float32)


def test_snr_decreases_when_background_noise_increases():
    quiet_noise_audio = make_speech_with_noise(0.002)
    loud_noise_audio = make_speech_with_noise(0.02)

    quiet_metrics = calculate_acoustic_metrics(quiet_noise_audio)
    loud_metrics = calculate_acoustic_metrics(loud_noise_audio)

    assert quiet_metrics["estimated_snr_db"] is not None
    assert loud_metrics["estimated_snr_db"] is not None

    assert (
        quiet_metrics["estimated_snr_db"]
        > loud_metrics["estimated_snr_db"]
    )


def test_very_quiet_audio_has_low_rms():
    audio = np.full(SAMPLE_RATE, 0.0001, dtype=np.float32)

    metrics = calculate_acoustic_metrics(audio)

    assert metrics["rms_volume"] == pytest.approx(0.0001)
    assert metrics["clipping_ratio"] == 0.0


def test_clipped_audio_is_detected():
    audio = np.ones(SAMPLE_RATE, dtype=np.float32)

    metrics = calculate_acoustic_metrics(audio)

    assert metrics["clipping_ratio"] == 1.0


def test_empty_audio_returns_safe_metrics():
    metrics = calculate_acoustic_metrics(np.array([], dtype=np.float32))

    assert metrics["rms_volume"] == 0.0
    assert metrics["estimated_snr_db"] is None
    assert metrics["clipping_ratio"] == 0.0
def test_quality_score_is_within_valid_range():
    audio = make_speech_with_noise(0.002)
    metrics = calculate_acoustic_metrics(audio)

    assert metrics["quality_score"] is not None
    assert 0.0 <= metrics["quality_score"] <= 100.0


def test_silence_has_zero_quality_score():
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    metrics = calculate_acoustic_metrics(audio)

    assert metrics["quality_score"] == 0.0
def test_partial_overlap_uses_available_audio_only():
    audio = np.full(SAMPLE_RATE, 0.2, dtype=np.float32)

    result = extract_segment_features(
        audio, 0.5, 1.5, "one two three four"
    )

    assert result["acoustic_stats"].rms_volume == pytest.approx(0.2)
    assert result["zcr"] == 0.0
    assert result["speech_rate_wps"] == pytest.approx(8.0)