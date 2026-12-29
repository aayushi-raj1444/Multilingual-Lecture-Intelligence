
import subprocess
import tempfile
from pathlib import Path
from functools import lru_cache

import numpy as np
import soundfile as sf
import noisereduce as nr
from scipy.signal import butter, sosfiltfilt

from src.audio.vad import SileroVAD, get_speech_timestamps, remove_silence


SAMPLE_RATE = 16000
HIGH_PASS_CUTOFF = 80
NOISE_REDUCTION_STRENGTH = 0.3
SNR_DENOISING_THRESHOLD_DB = 10.0

# SNR estimation safeguards
SNR_FRAME_LENGTH_MS = 20
SNR_HOP_LENGTH_MS = 10
MIN_NOISE_REGION_MS = 1000
MIN_TOTAL_NOISE_MS = 1000
MIN_SPEECH_MS = 300
MIN_NOISE_RMS = 1e-6
MIN_SPEECH_NOISE_RATIO = 1.05


@lru_cache(maxsize=1)
def get_shared_vad() -> SileroVAD:
    """Load and reuse one Silero VAD instance."""
    return SileroVAD()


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

    if len(audio) == 0:
        return audio.astype(np.float32)

    rms = np.sqrt(np.mean(audio ** 2))

    if rms < 1e-8:
        return audio

    target_rms = 0.1
    normalized = audio * (target_rms / rms)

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


def _estimate_vad_snr(
    audio: np.ndarray,
    vad: SileroVAD,
) -> float | None:
    """
    Estimate SNR using sufficiently long non-speech regions.

    Returns None when speech or a reliable noise reference
    cannot be established.

    This is a heuristic estimate, not ground-truth SNR.
    """

    if len(audio) < SAMPLE_RATE:
        return None

    speech_regions = get_speech_timestamps(audio, vad)

    if not speech_regions:
        return None

    # Build a speech mask.
    speech_mask = np.zeros(len(audio), dtype=bool)

    for region in speech_regions:
        start = max(0, region["start"])
        end = min(len(audio), region["end"])
        speech_mask[start:end] = True

    frame_length = int(
        SAMPLE_RATE * SNR_FRAME_LENGTH_MS / 1000
    )
    hop_length = int(
        SAMPLE_RATE * SNR_HOP_LENGTH_MS / 1000
    )

    speech_rms = []
    noise_rms = []

    # Analyze only complete frames.
    for start in range(
        0,
        len(audio) - frame_length + 1,
        hop_length,
    ):
        end = start + frame_length

        frame = audio[start:end]
        frame_rms = float(np.sqrt(np.mean(frame ** 2)))

        # Accept only frames entirely outside speech regions.
        if np.any(speech_mask[start:end]):
            continue

        noise_rms.append(frame_rms)

    # Calculate speech-frame RMS separately.
    for start in range(
        0,
        len(audio) - frame_length + 1,
        hop_length,
    ):
        end = start + frame_length

        if np.all(speech_mask[start:end]):
            frame = audio[start:end]
            speech_rms.append(
                float(np.sqrt(np.mean(frame ** 2)))
            )

    min_speech_frames = int(
        np.ceil(MIN_SPEECH_MS / SNR_HOP_LENGTH_MS)
    )

    min_noise_frames = int(
        np.ceil(MIN_TOTAL_NOISE_MS / SNR_HOP_LENGTH_MS)
    )

    if (
        len(speech_rms) < min_speech_frames
        or len(noise_rms) < min_noise_frames
    ):
        return None

    # Require at least one continuous noise-only region.
    longest_noise_run = 0
    current_noise_run = 0

    for start in range(
        0,
        len(audio) - frame_length + 1,
        hop_length,
    ):
        end = start + frame_length

        if not np.any(speech_mask[start:end]):
            current_noise_run += 1
            longest_noise_run = max(
                longest_noise_run,
                current_noise_run,
            )
        else:
            current_noise_run = 0

    min_region_frames = int(
        np.ceil(MIN_NOISE_REGION_MS / SNR_HOP_LENGTH_MS)
    )

    if longest_noise_run < min_region_frames:
        return None

    # Median reduces sensitivity to isolated loud frames.
    estimated_noise_rms = float(np.median(noise_rms))
    estimated_speech_rms = float(np.median(speech_rms))

    if estimated_noise_rms < MIN_NOISE_RMS:
        return None

    # Reject unreliable noise references.
    if estimated_speech_rms <= (
        estimated_noise_rms * MIN_SPEECH_NOISE_RATIO
    ):
        return None

    # RMS ratio is used as a practical power-ratio estimate.
    estimated_snr_db = 20.0 * np.log10(
        estimated_speech_rms / estimated_noise_rms
    )

    if not np.isfinite(estimated_snr_db):
        return None

    return float(estimated_snr_db)


def calculate_acoustic_metrics(
    audio: np.ndarray,
    vad: SileroVAD | None = None,
) -> dict:
    """
    Calculate RMS, clipping, conservative estimated SNR
    and normalized acoustic quality score.

    The optional VAD argument preserves compatibility
    with existing callers.
    """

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

    signal_power = float(np.mean(audio ** 2))
    rms = float(np.sqrt(signal_power))

    clipping_ratio = float(
        np.mean(np.abs(audio) >= 0.99)
    )

    estimated_snr_db = None

    if signal_power >= 1e-12 and len(audio) >= SAMPLE_RATE:
        try:
            active_vad = (
                vad if vad is not None else get_shared_vad()
            )

            estimated_snr_db = _estimate_vad_snr(
                audio,
                active_vad,
            )

        except (RuntimeError, ValueError, OSError):
            # Do not substitute an unreliable SNR estimate.
            estimated_snr_db = None

    # --------------------------------------------------
    # Provisional normalized acoustic quality score.
    # Range: 0-100 when SNR is available.
    # --------------------------------------------------

    snr_score = (
        float(
            np.clip(
                estimated_snr_db / 30.0,
                0.0,
                1.0,
            ) * 100
        )
        if estimated_snr_db is not None
        else None
    )

    if rms <= 0.005 or rms >= 0.8:
        rms_score = 0.0
    elif rms < 0.05:
        rms_score = (rms - 0.005) / 0.045 * 100
    elif rms <= 0.20:
        rms_score = 100.0
    else:
        rms_score = (0.8 - rms) / 0.6 * 100

    clipping_score = float(
        np.clip(
            1.0 - clipping_ratio / 0.01,
            0.0,
            1.0,
        ) * 100
    )

    if rms <= 0.005:
        quality_score = 0.0
    elif snr_score is None:
        # Do not generate a quality score from incomplete metrics.
        quality_score = None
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
        "quality_score": (
            round(float(quality_score), 2)
            if quality_score is not None
            else None
        ),
    }


def preprocess_audio(
    input_path: str,
    output_path: str,
    apply_denoising: bool = True,
) -> Path:
    """
    Preprocess one audio recording using filtering,
    conditional denoising and VAD.

    Original input is never modified.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input audio not found: {input_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_wav = Path(temp_dir) / "converted.wav"

        convert_to_wav(input_path, temp_wav)

        audio, sample_rate = sf.read(
            temp_wav,
            dtype="float32",
        )

        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                "Unexpected sample rate after FFmpeg conversion."
            )

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        # 1. Normalize loudness.
        audio = normalize_loudness(audio)

        # 2. High-pass filter remains disabled for isolated testing.
        # audio = apply_high_pass_filter(audio)

        # 3. Load shared VAD and estimate initial SNR.
        vad = get_shared_vad()

        initial_metrics = calculate_acoustic_metrics(
            audio,
            vad=vad,
        )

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

        # 4. Detect speech using the same VAD instance.
        speech_chunks = get_speech_timestamps(
            audio,
            vad,
        )

        # 5. Remove non-speech regions.
        audio = remove_silence(
            audio,
            speech_chunks,
        )

        # 6. Prevent clipping.
        audio = np.clip(
            audio,
            -1.0,
            1.0,
        )

        # 7. Calculate final acoustic metrics.
        metrics = calculate_acoustic_metrics(
            audio,
            vad=vad,
        )

        print(f"\nProcessed: {input_path.name}")
        print(f"Speech chunks: {len(speech_chunks)}")
        print(
            f"Final duration: "
            f"{len(audio) / SAMPLE_RATE:.2f} seconds"
        )
        print(f"Acoustic metrics: {metrics}")

        # 8. Save processed audio.
        sf.write(
            output_path,
            audio,
            SAMPLE_RATE,
            subtype="PCM_16",
        )

    return output_path
