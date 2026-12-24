
import numpy as np

from src.audio.vad import (
    SAMPLE_RATE,
    WINDOW_SIZE,
    get_speech_timestamps,
    remove_silence,
)


class FakeVAD:
    """Return predefined speech probabilities without loading ONNX."""

    def __init__(self, probabilities):
        self.probabilities = np.asarray(
            probabilities, dtype=np.float32
        )

    def predict(self, audio):
        return self.probabilities


def test_speech_boundaries_include_padding():
    probabilities = [0.8] * 5 + [0.1] * 18
    audio = np.zeros(len(probabilities) * WINDOW_SIZE, dtype=np.float32)

    chunks = get_speech_timestamps(audio, FakeVAD(probabilities))

    assert len(chunks) == 1
    assert chunks[0]["start"] == 0
    assert chunks[0]["end"] <= len(audio)
    assert chunks[0]["end"] > 5 * WINDOW_SIZE


def test_intermediate_probability_resets_silence_timer():
    probabilities = (
        [0.8] * 5
        + [0.1] * 10
        + [0.25]
        + [0.1] * 17
    )
    audio = np.zeros(len(probabilities) * WINDOW_SIZE, dtype=np.float32)

    chunks = get_speech_timestamps(audio, FakeVAD(probabilities))

    assert len(chunks) == 1
    assert chunks[0]["end"] >= 15000


def test_empty_audio_returns_no_speech_chunks():
    audio = np.array([], dtype=np.float32)

    chunks = get_speech_timestamps(audio, FakeVAD([]))

    assert chunks == []


def test_no_speech_fallback_preserves_audio():
    audio = np.array([0.1, 0.2, 0.3], dtype=np.float64)

    result = remove_silence(audio, [])

    assert result.dtype == np.float32
    np.testing.assert_allclose(result, audio.astype(np.float32))
