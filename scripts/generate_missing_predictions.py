from pathlib import Path

from faster_whisper import WhisperModel
from src.asr.transcribe import transcribe_audio, save_output

INPUT_DIR = Path("data/new")
OUTPUT_DIR = Path("outputs/conditional_new")
LABEL_DIR = Path("data/labels")

audio_files = sorted(INPUT_DIR.glob("new_sample*.wav"))

if len(audio_files) != 12:
    raise RuntimeError(
        f"Expected 12 new audio files, found {len(audio_files)}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Checking audio and ground-truth files...")
for audio_path in audio_files:
    label_path = LABEL_DIR / f"{audio_path.stem}.json"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing ground-truth label: {label_path}")

print("\nLoading faster-whisper small model (CPU, int8)...")
model = WhisperModel("small", device="cpu", compute_type="int8")

success = 0
errors = 0
skipped = 0

for i, audio_path in enumerate(audio_files, 1):
    lecture_id = audio_path.stem
    output_path = OUTPUT_DIR / f"{lecture_id}.json"

    if output_path.exists():
        print(f"[{i}/12] SKIP {lecture_id}: output already exists")
        skipped += 1
        continue

    print(f"[{i}/12] Transcribing {lecture_id}...")

    result = transcribe_audio(
        audio_path=audio_path,
        model=model,
        model_name="small",
        device="cpu",
        compute_type="int8",
        beam_size=5,
        vad_filter=True,
        preprocessed=False,
        lecture_id=lecture_id,
        language=None,
    )

    save_output(result, output_path)

    if result.status == "success":
        print(
            f"    OK | language={result.detected_language} | "
            f"segments={len(result.segments)}"
        )
        success += 1
    else:
        print(f"    ERROR: {result.error}")
        errors += 1

print("\n========== GENERATION SUMMARY ==========")
print(f"Successful: {success}")
print(f"Errors:     {errors}")
print(f"Skipped:    {skipped}")
print(f"Output:     {OUTPUT_DIR.resolve()}")
