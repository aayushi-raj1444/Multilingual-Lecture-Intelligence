import csv
import io
import re
from contextlib import redirect_stdout
from pathlib import Path

from faster_whisper import WhisperModel
from src.audio.preprocess import preprocess_audio
from src.asr.transcribe import transcribe_audio, save_output

MANIFEST = Path("data/manifest.csv")
LABEL_DIR = Path("data/labels")
PROCESSED_DIR = Path("temp/processed_32_conditional")
PREDICTION_DIR = Path("outputs/conditional_denoised_32")
GATE_REPORT = Path("outputs/conditional_preprocess_gate_32.csv")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 32:
    raise RuntimeError(f"Expected 32 rows, found {len(rows)}")

jobs = []

for row in rows:
    lecture_id = row["sample_id"].strip()
    relative_path = Path(row["filename"].strip())
    candidates = [
        Path("data") / relative_path,
        Path("data/new") / relative_path.name,
    ]
    audio_path = next((candidate for candidate in candidates if candidate.exists()), None)
    if audio_path is None:
        raise FileNotFoundError(f"Audio not found for {row['sample_id']}: checked {candidates}")
    label_id = audio_path.stem
    label_path = LABEL_DIR / f"{label_id}.json"

    if not audio_path.exists():
        raise FileNotFoundError(audio_path)
    if not label_path.exists():
        raise FileNotFoundError(label_path)

    jobs.append((lecture_id, audio_path, row["language"]))

print(f"Validated {len(jobs)} audio-label pairs.")

print("\nLoading Whisper small model...")
model = WhisperModel("small", device="cpu", compute_type="int8")

successful = 0
failed = 0
gate_rows = []

for i, (lecture_id, audio_path, language) in enumerate(jobs, 1):
    processed_path = PROCESSED_DIR / f"{lecture_id}_processed.wav"
    prediction_path = PREDICTION_DIR / f"{lecture_id}.json"

    print(f"\n[{i}/32] {lecture_id}: {audio_path.name}")

    try:
        captured = io.StringIO()

        with redirect_stdout(captured):
            preprocess_audio(
                input_path=str(audio_path),
                output_path=str(processed_path),
                apply_denoising=True,
            )

        log = captured.getvalue()
        print(log)

        match = re.search(
            r"Initial SNR:\s*([-\d.]+|None)\s*dB\s*\|\s*"
            r"Denoising applied:\s*(True|False)",
            log,
        )

        snr = None
        applied = None

        if match:
            snr = None if match.group(1) == "None" else float(match.group(1))
            applied = match.group(2) == "True"

        if not processed_path.exists():
            raise FileNotFoundError(processed_path)

        result = transcribe_audio(
            audio_path=processed_path,
            model=model,
            model_name="small",
            device="cpu",
            compute_type="int8",
            beam_size=5,
            vad_filter=True,
            preprocessed=True,
            lecture_id=lecture_id,
            language=None,
        )

        save_output(result, prediction_path)

        gate_rows.append({
            "lecture_id": lecture_id,
            "language": language,
            "initial_snr_db": snr,
            "denoising_applied": applied,
            "status": result.status,
        })

        if result.status == "success":
            successful += 1
            print(f"SUCCESS | {result.detected_language} | {len(result.segments)} segments")
        else:
            failed += 1
            print(f"TRANSCRIPTION ERROR: {result.error}")

    except Exception as error:
        failed += 1
        print(f"FAILED: {error}")

        gate_rows.append({
            "lecture_id": lecture_id,
            "language": language,
            "initial_snr_db": None,
            "denoising_applied": None,
            "status": "error",
        })

with GATE_REPORT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "lecture_id",
            "language",
            "initial_snr_db",
            "denoising_applied",
            "status",
        ],
    )
    writer.writeheader()
    writer.writerows(gate_rows)

print("\n========== SUMMARY ==========")
print(f"Total: {len(jobs)}")
print(f"Successful: {successful}")
print(f"Failed: {failed}")
print(f"Denoising applied: {sum(r['denoising_applied'] is True for r in gate_rows)}")
print(f"Denoising skipped: {sum(r['denoising_applied'] is False for r in gate_rows)}")
print(f"Unknown gate status: {sum(r['denoising_applied'] is None for r in gate_rows)}")
print(f"Gate report: {GATE_REPORT}")

if failed:
    print("WARNING: Resolve failures before evaluation.")
