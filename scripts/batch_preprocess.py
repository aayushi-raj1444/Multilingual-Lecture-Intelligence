from pathlib import Path

from src.audio.preprocess import preprocess_audio


# Input folders
CLEAN_EN = Path("data/raw/en")
CLEAN_HI = Path("data/raw/hi")
NOISY_EN = Path("data/noisy")

# Output folder
OUTPUT_DIR = Path("temp/processed")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = []

    # Collect 10 clean English recordings
    audio_files.extend(CLEAN_EN.glob("*.wav"))

    # Collect 5 clean Hindi recordings
    audio_files.extend(CLEAN_HI.glob("*.mp3"))

    # Collect 5 noisy English recordings
    audio_files.extend(NOISY_EN.glob("*.wav"))

    print(f"Found {len(audio_files)} audio recordings.\n")

    successful = 0
    failed = 0

    for index, input_file in enumerate(sorted(audio_files), start=1):

        output_file = OUTPUT_DIR / f"{input_file.stem}_processed.wav"

        try:
            print(f"[{index}/20] Processing: {input_file.name}")

            preprocess_audio(
                input_path=str(input_file),
                output_path=str(output_file),
                apply_denoising=True,
            )

            print(f"   Saved: {output_file}\n")
            successful += 1

        except Exception as error:
            print(f"   FAILED: {error}\n")
            failed += 1

    print("\n========== SUMMARY ==========")
    print(f"Total recordings: {len(audio_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()