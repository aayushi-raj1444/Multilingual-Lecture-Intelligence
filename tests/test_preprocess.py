
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio.preprocess import preprocess_audio


def test_zero_byte_file(tmp_path):
    """An empty audio file should raise an error."""
    source = tmp_path / "empty.wav"
    output = tmp_path / "output.wav"

    source.write_bytes(b"")

    with pytest.raises(Exception):
        preprocess_audio(str(source), str(output))


def test_corrupted_audio_header(tmp_path):
    """An invalid audio header should not crash the test suite."""
    source = tmp_path / "corrupted.wav"
    output = tmp_path / "output.wav"

    source.write_bytes(b"This is not a valid audio file.")

    with pytest.raises(Exception):
        preprocess_audio(str(source), str(output))


def test_pure_silence(tmp_path):
    """A silent WAV should be handled without invalid output."""
    source = tmp_path / "silence.wav"
    output = tmp_path / "processed_silence.wav"

    silence = np.zeros(16000, dtype=np.float32)
    sf.write(source, silence, 16000)

    try:
        preprocess_audio(str(source), str(output))
    except Exception:
        # Silence may produce no speech chunks.
        return

    if output.exists():
        audio, sample_rate = sf.read(output)
        assert sample_rate == 16000
        assert np.all(np.isfinite(audio))


@pytest.mark.parametrize("extension", [".wav", ".mp3", ".m4a"])
def test_supported_audio_formats(tmp_path, extension):
    """WAV, MP3 and M4A inputs should be converted and processed."""
    wav_source = tmp_path / "source.wav"
    source = tmp_path / f"sample{extension}"
    output = tmp_path / f"processed{extension}.wav"

    sample_rate = 16000
    duration = 3

    t = np.arange(sample_rate * duration) / sample_rate
    audio = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    sf.write(wav_source, audio, sample_rate)

    if extension == ".wav":
        source.write_bytes(wav_source.read_bytes())
    else:
        codec = "libmp3lame" if extension == ".mp3" else "aac"

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(wav_source),
                "-c:a", codec,
                str(source),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    preprocess_audio(str(source), str(output))

    assert output.exists()

    processed, processed_rate = sf.read(output)

    assert processed_rate == 16000
    assert len(processed) > 0
    assert np.all(np.isfinite(processed))

def test_very_short_audio_metrics():
    """Audio shorter than one analysis frame should return no SNR."""
    from src.audio.preprocess import calculate_acoustic_metrics

    audio = np.ones(160, dtype=np.float32) * 0.1

    metrics = calculate_acoustic_metrics(audio)

    assert metrics["estimated_snr_db"] is None
    assert metrics["rms_volume"] > 0
    assert metrics["quality_score"] is not None

def test_normalize_loudness_prevents_clipping():
    """Loudness normalization should prevent peaks from exceeding 0.99."""
    from src.audio.preprocess import normalize_loudness

    audio = np.zeros(16000, dtype=np.float32)
    audio[0] = 1.0

    normalized = normalize_loudness(audio)

    assert np.all(np.isfinite(normalized))
    assert np.max(np.abs(normalized)) <= 0.99