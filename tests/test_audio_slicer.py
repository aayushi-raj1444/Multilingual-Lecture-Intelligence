
from pathlib import Path

import numpy as np
import soundfile as sf
import pytest

from src.audio.slicer import save_audio_slice


def test_save_audio_slice_creates_valid_wav(tmp_path):
    sample_rate = 16000
    audio = np.sin(
        2 * np.pi * 440 * np.arange(32000) / sample_rate
    ).astype(np.float32)

    output_path = save_audio_slice(
        audio=audio,
        start=0.5,
        end=1.5,
        output_dir=tmp_path,
        segment_index=1,
        sample_rate=sample_rate,
    )

    assert Path(output_path).exists()

    saved_audio, saved_rate = sf.read(output_path)

    assert saved_rate == 16000
    assert saved_audio.ndim == 1
    assert len(saved_audio) == 24000
    assert Path(output_path).name == "segment_001.wav"


def test_save_audio_slice_creates_output_directory(tmp_path):
    audio = np.ones(16000, dtype=np.float32)
    output_dir = tmp_path / "new_folder"

    output_path = save_audio_slice(
        audio, 0, 0.5, output_dir, 2
    )

    assert output_dir.exists()
    assert Path(output_path).exists()


def test_save_audio_slice_rejects_invalid_timestamps(tmp_path):
    audio = np.ones(16000, dtype=np.float32)

    with pytest.raises(ValueError):
        save_audio_slice(audio, 1.0, 0.5, tmp_path, 1)

    with pytest.raises(ValueError):
        save_audio_slice(audio, -0.1, 0.5, tmp_path, 1)


def test_save_audio_slice_rejects_empty_slice(tmp_path):
    audio = np.ones(16000, dtype=np.float32)

    with pytest.raises(ValueError):
        save_audio_slice(audio, 2.0, 3.0, tmp_path, 1)


def test_save_audio_slice_rejects_invalid_sample_rate(tmp_path):
    audio = np.ones(16000, dtype=np.float32)

    with pytest.raises(ValueError):
        save_audio_slice(
            audio, 0, 0.5, tmp_path, 1, sample_rate=0
        )
def test_save_audio_slice_clamps_end_to_recording_duration(tmp_path):
    sample_rate = 16000
    audio = np.ones(16000, dtype=np.float32)

    output_path = save_audio_slice(
        audio, 0.5, 2.0, tmp_path, 3,
        sample_rate=sample_rate,
    )

    saved_audio, saved_rate = sf.read(output_path)

    assert saved_rate == sample_rate
    assert len(saved_audio) == 12000

def test_save_audio_slice_handles_long_recording(tmp_path):
    sample_rate = 16000
    audio = np.zeros(sample_rate * 600, dtype=np.float32)

    output_path = save_audio_slice(
        audio, 100.0, 500.0, tmp_path, 10, sample_rate
    )

    saved_audio, saved_rate = sf.read(output_path)

    assert saved_rate == sample_rate
    assert len(saved_audio) == int(400.5 * sample_rate)


def test_save_audio_slice_handles_silent_recording(tmp_path):
    audio = np.zeros(16000, dtype=np.float32)

    output_path = save_audio_slice(
        audio, 0.2, 0.7, tmp_path, 11
    )

    saved_audio, _ = sf.read(output_path)

    assert len(saved_audio) > 0
    assert np.allclose(saved_audio, 0.0)


def test_save_audio_slice_downmixes_stereo_to_mono(tmp_path):
    sample_rate = 16000
    left = np.full(sample_rate * 2, 0.2, dtype=np.float32)
    right = np.full(sample_rate * 2, 0.1, dtype=np.float32)
    stereo = np.column_stack((left, right))

    output_path = save_audio_slice(
        stereo, 0.5, 1.0, tmp_path, 12, sample_rate
    )

    saved_audio, saved_rate = sf.read(output_path)

    assert saved_rate == sample_rate
    assert saved_audio.ndim == 1
    assert np.allclose(saved_audio, 0.15, atol=1e-4)


def test_save_audio_slice_rejects_three_dimensional_audio(tmp_path):
    audio = np.zeros((16000, 2, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="mono or multi-channel"):
        save_audio_slice(audio, 0.1, 0.5, tmp_path, 13)


@pytest.mark.parametrize("start,end", [
    (float("nan"), 1.0),
    (0.0, float("nan")),
    (float("inf"), 2.0),
    (0.0, float("inf")),
    (float("-inf"), 1.0),
])
def test_save_audio_slice_rejects_non_finite_timestamps(
    tmp_path, start, end
):
    audio = np.ones(16000, dtype=np.float32)

    with pytest.raises(ValueError):
        save_audio_slice(audio, start, end, tmp_path, 1)


@pytest.mark.parametrize("bad_value", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_save_audio_slice_rejects_non_finite_audio(
    tmp_path, bad_value
):
    audio = np.ones(16000, dtype=np.float32)
    audio[100] = bad_value

    with pytest.raises(ValueError):
        save_audio_slice(audio, 0.1, 0.5, tmp_path, 1)
