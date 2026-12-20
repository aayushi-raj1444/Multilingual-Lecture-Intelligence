import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import noisereduce as nr
from scipy.signal import butter, sosfiltfilt


SAMPLE_RATE = 16000
HIGH_PASS_CUTOFF = 80
NOISE_REDUCTION_STRENGTH = 0.3


def convert_to_wav(input_path: Path, output_path: Path) -> None:
    """Convert audio to 16 kHz mono WAV using FFmpeg."""

    command = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(output_path),
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def normalize_loudness(audio: np.ndarray) -> np.ndarray:
    """Normalize audio to a consistent RMS level."""

    rms = np.sqrt(np.mean(audio ** 2))

    if rms < 1e-8:
        return audio

    target_rms = 0.1
    normalized = audio * (target_rms / rms)

    # Prevent clipping.
    peak = np.max(np.abs(normalized))

    if peak > 0.99:
        normalized = normalized * (0.99 / peak)

    return normalized.astype(np.float32)


def apply_high_pass_filter(audio: np.ndarray) -> np.ndarray:
    """Remove frequencies below 80 Hz."""

    sos = butter(
        4,
        HIGH_PASS_CUTOFF,
        btype="highpass",
        fs=SAMPLE_RATE,
        output="sos",
    )

    return sosfiltfilt(sos, audio).astype(np.float32)


def reduce_noise(audio: np.ndarray) -> np.ndarray:
    """Apply gentle spectral noise reduction."""

    reduced = nr.reduce_noise(
        y=audio,
        sr=SAMPLE_RATE,
        prop_decrease=NOISE_REDUCTION_STRENGTH,
        stationary=False,
    )

    return reduced.astype(np.float32)
def calculate_acoustic_metrics(audio: np.ndarray) -> dict:
    """Calculate basic acoustic statistics for processed audio."""

    if len(audio) == 0:
        return {
            "rms_volume": 0.0,
            "estimated_snr_db": None,
            "clipping_ratio": 0.0,
        }

    # Root Mean Square volume
    rms = float(np.sqrt(np.mean(audio ** 2)))

    # Proportion of samples close to clipping
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.99))

    # Approximate SNR using signal and residual noise estimate.
    # This is a rough estimate, not a ground-truth SNR.
    noise_estimate = audio - np.convolve(
        audio,
        np.ones(5) / 5,
        mode="same",
    )

    noise_power = float(np.mean(noise_estimate ** 2))
    signal_power = float(np.mean(audio ** 2))

    if noise_power < 1e-12:
        estimated_snr_db = None
    else:
        estimated_snr_db = float(
            10 * np.log10(signal_power / noise_power)
        )

    return {
        "rms_volume": rms,
        "estimated_snr_db": estimated_snr_db,
        "clipping_ratio": clipping_ratio,
    }


def preprocess_audio(
    input_path: str,
    output_path: str,
    apply_denoising: bool = True,
) -> Path:
    """
    Preprocess one audio recording using filtering, denoising and VAD.

    Original input is never modified.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input audio not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_wav = Path(temp_dir) / "converted.wav"

        convert_to_wav(input_path, temp_wav)

        audio, sample_rate = sf.read(
            temp_wav,
            dtype="float32",
        )

        if sample_rate != SAMPLE_RATE:
            raise ValueError("Unexpected sample rate after FFmpeg conversion.")

        # 1. Normalize loudness
        audio = normalize_loudness(audio)

        # 2. Remove low-frequency noise
       # audio = apply_high_pass_filter(audio)

        # 3. Apply spectral denoising
        if apply_denoising:
            audio = reduce_noise(audio)

        # 4. Detect speech using Silero VAD
        vad = SileroVAD()
        speech_chunks = get_speech_timestamps(audio, vad)

        # 5. Remove non-speech regions
        audio = remove_silence(audio, speech_chunks)

        # 6. Prevent clipping
        audio = np.clip(audio, -1.0, 1.0)

        # 7. Calculate acoustic metrics
        metrics = calculate_acoustic_metrics(audio)

        print(f"\nProcessed: {input_path.name}")
        print(f"Speech chunks: {len(speech_chunks)}")
        print(f"Final duration: {len(audio) / SAMPLE_RATE:.2f} seconds")
        print(f"Acoustic metrics: {metrics}")

        # 8. Save processed audio
        sf.write(
            output_path,
            audio,
            SAMPLE_RATE,
            subtype="PCM_16",
        )

    return output_path
from src.audio.vad import SileroVAD, get_speech_timestamps, remove_silence