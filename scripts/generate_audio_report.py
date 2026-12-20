import csv
from pathlib import Path

import soundfile as sf

from src.audio.preprocess import calculate_acoustic_metrics

INPUT_DIR = Path("temp/processed")
OUTPUT_FILE = Path("temp/audio_metrics_report.csv")

rows = []

for audio_file in sorted(INPUT_DIR.glob("*_processed.wav")):
    audio, sample_rate = sf.read(audio_file, dtype="float32")

    metrics = calculate_acoustic_metrics(audio)

    rows.append({
        "filename": audio_file.name,
        "sample_rate": sample_rate,
        "duration_seconds": round(len(audio) / sample_rate, 2),
        "rms_volume": round(metrics["rms_volume"], 6),
        "estimated_snr_db": (
            round(metrics["estimated_snr_db"], 2)
            if metrics["estimated_snr_db"] is not None
            else ""
        ),
        "clipping_ratio": round(metrics["clipping_ratio"], 6),
    })

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Report created: {OUTPUT_FILE}")
print(f"Total recordings analysed: {len(rows)}")