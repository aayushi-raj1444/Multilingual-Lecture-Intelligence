
from pathlib import Path
import importlib.util

import numpy as np
import onnxruntime as ort


SAMPLE_RATE = 16000
WINDOW_SIZE = 512
CONTEXT_SIZE = 64

# Conservative initial settings to avoid cutting soft speech.
VAD_THRESHOLD = 0.35
VAD_NEG_THRESHOLD = 0.20
MIN_SPEECH_DURATION_MS = 100
MIN_SILENCE_DURATION_MS = 500
SPEECH_PAD_MS = 500


def find_vad_model() -> Path:
    """Locate the Silero VAD ONNX model bundled with faster-whisper."""

    spec = importlib.util.find_spec("faster_whisper")

    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("faster-whisper package not found.")

    package_dir = Path(list(spec.submodule_search_locations)[0])
    model_path = package_dir / "assets" / "silero_vad_v6.onnx"

    if not model_path.exists():
        raise FileNotFoundError(f"Silero VAD model not found: {model_path}")

    return model_path


class SileroVAD:
    """Run Silero VAD directly through ONNX Runtime."""

    def __init__(self):
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 4

        self.session = ort.InferenceSession(
            str(find_vad_model()),
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )

    def predict(self, audio: np.ndarray) -> np.ndarray:
        """Return one speech probability per 512-sample window."""

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim != 1:
            raise ValueError("VAD expects mono, one-dimensional audio.")

        remainder = len(audio) % WINDOW_SIZE
        if remainder:
            audio = np.pad(audio, (0, WINDOW_SIZE - remainder))

        if len(audio) == 0:
            return np.array([], dtype=np.float32)

        h = np.zeros((1, 1, 128), dtype=np.float32)
        c = np.zeros((1, 1, 128), dtype=np.float32)

        frames = audio.reshape(-1, WINDOW_SIZE)

        context = frames[:, -CONTEXT_SIZE:].copy()
        context[-1] = 0
        context = np.roll(context, 1, axis=0)

        batches = np.concatenate([context, frames], axis=1)

        probabilities = []

        for frame in batches:
            model_input = frame.reshape(1, -1)

            output, h, c = self.session.run(
                None,
                {
                    "input": model_input,
                    "h": h,
                    "c": c,
                },
            )

            probabilities.append(float(np.asarray(output).reshape(-1)[0]))

        return np.asarray(probabilities, dtype=np.float32)


def get_speech_timestamps(
    audio: np.ndarray,
    vad: SileroVAD,
) -> list[dict]:
    """Detect speech regions and return start/end sample positions."""

    if audio.ndim != 1:
        raise ValueError("Expected mono audio.")

    if len(audio) == 0:
        return []

    probabilities = vad.predict(audio)

    min_speech_samples = int(
        SAMPLE_RATE * MIN_SPEECH_DURATION_MS / 1000
    )
    min_silence_samples = int(
        SAMPLE_RATE * MIN_SILENCE_DURATION_MS / 1000
    )
    padding_samples = int(
        SAMPLE_RATE * SPEECH_PAD_MS / 1000
    )

    speeches = []
    speech_start = None
    silence_start = None

    for i, probability in enumerate(probabilities):
        current_sample = i * WINDOW_SIZE

        if probability >= VAD_THRESHOLD:
            if speech_start is None:
                speech_start = current_sample

            silence_start = None

        elif speech_start is not None and probability >= VAD_NEG_THRESHOLD:
            # Intermediate probability is uncertain, not confirmed silence.
            silence_start = None

        elif speech_start is not None and probability < VAD_NEG_THRESHOLD:
            if silence_start is None:
                silence_start = current_sample

            if current_sample - silence_start >= min_silence_samples:
                speech_end = silence_start

                if speech_end - speech_start >= min_speech_samples:
                    speeches.append({
                        "start": speech_start,
                        "end": min(speech_end, len(audio)),
                    })

                speech_start = None
                silence_start = None

    # Keep speech continuing until the end of the recording.
    if speech_start is not None:
        speech_end = len(audio)

        if speech_end - speech_start >= min_speech_samples:
            speeches.append({
                "start": speech_start,
                "end": speech_end,
            })

    # Add padding so speech boundaries are not cut too tightly.
    for i, chunk in enumerate(speeches):
        chunk["start"] = max(0, chunk["start"] - padding_samples)
        chunk["end"] = min(len(audio), chunk["end"] + padding_samples)

        if i > 0 and chunk["start"] < speeches[i - 1]["end"]:
            chunk["start"] = speeches[i - 1]["end"]

    return speeches


def remove_silence(
    audio: np.ndarray,
    chunks: list[dict],
) -> np.ndarray:
    """Concatenate detected speech regions."""

    if not chunks:
        # Do not discard an entire recording if VAD detects no speech.
        return audio.astype(np.float32)

    speech_audio = [
        audio[chunk["start"]:chunk["end"]]
        for chunk in chunks
    ]

    return np.concatenate(speech_audio).astype(np.float32)
