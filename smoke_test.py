import subprocess
import wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
from src.schema import LectureOutput, Segment

AUDIO_PATH = Path("data/raw/en/lecture_01.wav")
TEMP_WAV = Path("temp_16k_mono.wav")


def load_wav_as_float32(wav_path: Path) -> np.ndarray:
    """Read a 16-bit mono PCM WAV file into a normalized float32 array."""
    with wave.open(str(wav_path), "rb") as wf:
        raw_frames = wf.readframes(wf.getnframes())
    return np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0


def main():
    if not AUDIO_PATH.exists():
        raise FileNotFoundError(f"Put a test audio clip at: {AUDIO_PATH}")

    # 1. Verify FFmpeg by converting input to 16 kHz 16-bit mono WAV
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(AUDIO_PATH),
            "-ac", "1", "-ar", "16000", str(TEMP_WAV),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[OK] FFmpeg converted {AUDIO_PATH.name} -> {TEMP_WAV.name}")

    # 2. Load the 16 kHz WAV into a float32 NumPy waveform (bypasses PyAV)
    audio_array = load_wav_as_float32(TEMP_WAV)

    # 3. Load faster-whisper (already cached locally from your previous run)
    print("Loading faster-whisper model...")
    model = WhisperModel("small", device="cpu", compute_type="int8")

    # 4. Transcribe with auto language detection + built-in Silero VAD
    raw_segments, info = model.transcribe(
        audio_array,
        language=None,
        vad_filter=True,
    )

    segments = [
        Segment(
            start=round(seg.start, 2),
            end=round(seg.end, 2),
            text=seg.text.strip(),
            avg_logprob=round(seg.avg_logprob, 4),
            no_speech_prob=round(seg.no_speech_prob, 4),
            compression_ratio=round(seg.compression_ratio, 4),
        )
        for seg in raw_segments
    ]

    # 5. Validate against your locked Pydantic schema
    result = LectureOutput(
        lecture_id="TEST_001",
        audio_file=AUDIO_PATH.name,
        preprocessed=False,
        detected_language=info.language,
        language_probability=round(info.language_probability, 4),
        segments=segments,
    )

    print("\n--- Validated JSON Output ---")
    print(result.model_dump_json(indent=2))

    # Clean up temp file
    TEMP_WAV.unlink(missing_ok=True)


if __name__ == "__main__":
    main()