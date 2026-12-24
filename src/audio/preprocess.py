
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import noisereduce as nr
from scipy.signal import butter, sosfiltfilt

from src.audio.vad import SileroVAD, get_speech_timestamps, remove_silence


SAMPLE_RATE = 16000
HIGH_PASS_CUTOFF = 80
NOISE_REDUCTION_STRENGTH = 0.3
SNR_DENOISING_THRESHOLD_DB = 10.0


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
    """Calculate RMS, clipping, estimated SNR and normalized quality score."""

    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    elif audio.ndim != 1:
        raise ValueError("Audio must be mono or multi-channel")

    if len(audio) == 0:
        return {
            "rms_volume": 0.0,
            "estimated_snr_db": None,
            "clipping_ratio": 0.0,
            "quality_score": None,
        }

    # RMS volume
    signal_power = float(np.mean(audio ** 2))
    rms = float(np.sqrt(signal_power))

    # Clipping ratio
    clipping_ratio = float(np.mean(np.abs(audio) >= 0.99))

    # Frame-based noise-floor estimation
    frame_length = int(SAMPLE_RATE * 0.020)
    hop_length = int(SAMPLE_RATE * 0.010)

    if len(audio) < frame_length or signal_power < 1e-12:
        estimated_snr_db = None
    else:
        frame_rms = []

        for start in range(0, len(audio) - frame_length + 1, hop_length):
            frame = audio[start:start + frame_length]
            frame_rms.append(np.sqrt(np.mean(frame ** 2)))

        frame_rms = np.asarray(frame_rms)

        # Estimate background noise from the quietest 20% of frames.
        noise_frame_count = max(1, int(np.ceil(len(frame_rms) * 0.20)))

        quiet_frames = np.partition(
            frame_rms, noise_frame_count - 1
        )[:noise_frame_count]

        noise_rms = float(np.median(quiet_frames))
        noise_power = noise_rms ** 2

        signal_only_power = signal_power - noise_power

        if noise_power < 1e-12 or signal_only_power <= 0:
            estimated_snr_db = None
        else:
            estimated_snr_db = float(
                10 * np.log10(signal_only_power / noise_power)
            )

    # --------------------------------------------------
    # Provisional normalized acoustic quality score
    # Range: 0-100
    # --------------------------------------------------

    # SNR component: 0 dB = 0, 30 dB or higher = 100.
    snr_score = (
        float(np.clip(estimated_snr_db / 30.0, 0.0, 1.0) * 100)
        if estimated_snr_db is not None
        else None
    )

    # RMS component: preferred speech range is 0.05-0.20.
    if rms <= 0.005 or rms >= 0.8:
        rms_score = 0.0
    elif rms < 0.05:
        rms_score = (rms - 0.005) / 0.045 * 100
    elif rms <= 0.20:
        rms_score = 100.0
    else:
        rms_score = (0.8 - rms) / 0.6 * 100

    # Clipping component: 1% or more receives zero points.
    clipping_score = float(
        np.clip(1.0 - clipping_ratio / 0.01, 0.0, 1.0) * 100
    )

    # Avoid assigning a reasonable score to near-silent audio.
    if rms <= 0.005:
        quality_score = 0.0
    elif snr_score is None:
        quality_score = (rms_score + clipping_score) / 2
    else:
        quality_score = (
            0.50 * snr_score
            + 0.25 * rms_score
            + 0.25 * clipping_score
        )

    return {
        "rms_volume": rms,
        "estimated_snr_db": estimated_snr_db,
        "clipping_ratio": clipping_ratio,
        "quality_score": round(float(quality_score), 2),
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

                # 2. Remove low-frequency noise (disabled for isolated testing)
        # audio = apply_high_pass_filter(audio)

        # 3. Apply conditional spectral denoising
        initial_metrics = calculate_acoustic_metrics(audio)
        initial_snr = initial_metrics["estimated_snr_db"]

        denoising_applied = False

        if (
            apply_denoising
            and initial_snr is not None
            and initial_snr < SNR_DENOISING_THRESHOLD_DB
        ):
            audio = reduce_noise(audio)
            denoising_applied = True

        print(
            f"Initial SNR: {initial_snr} dB | "
            f"Denoising applied: {denoising_applied}"
        )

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
