from pathlib import Path
import soundfile as sf

from src.audio.preprocess import (
    convert_to_wav,
    normalize_loudness,
    apply_high_pass_filter,
    reduce_noise,
    SAMPLE_RATE,
)

import numpy as np
import noisereduce as nr


INPUT_FILE = Path("data/noisy/overlapped_lecture_01.wav")
OUTPUT_DIR = Path("temp/denoising_comparison")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Convert original recording
temp_wav = OUTPUT_DIR / "original_converted.wav"
convert_to_wav(INPUT_FILE, temp_wav)

audio, sr = sf.read(temp_wav, dtype="float32")

audio = normalize_loudness(audio)
audio = apply_high_pass_filter(audio)

# Compare three denoising strengths
for strength in [0.3, 0.5, 0.7]:

    reduced = nr.reduce_noise(
        y=audio,
        sr=SAMPLE_RATE,
        prop_decrease=strength,
        stationary=False,
    )

    output_file = OUTPUT_DIR / f"denoised_{strength}.wav"

    sf.write(
        output_file,
        np.clip(reduced, -1.0, 1.0),
        SAMPLE_RATE,
        subtype="PCM_16",
    )

    print(f"Created: {output_file}")

print("\nDenoising comparison completed.")