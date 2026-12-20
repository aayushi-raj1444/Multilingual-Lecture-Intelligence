
import json
from pathlib import Path

from src.schema import LectureOutput, ModelMetadata, Segment

INPUT_FILE = Path("data/transcript.json")
OUTPUT_FILE = Path("outputs/final_lecture_01.json")

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Transcript not found: {INPUT_FILE}")

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        raw_segments = json.load(f)

    segments = [
        Segment(
            start=item["start"],
            end=item["end"],
            text=item["text"],
            status="pending",
        )
        for item in raw_segments
    ]

    duration = max(segment.end for segment in segments)

    result = LectureOutput(
        lecture_id="final_lecture_01",
        audio_file="final_lecture_01.wav",
        preprocessed=True,
        detected_language="en",
        language_probability=None,
        model_metadata=ModelMetadata(
            model_name="base",
            device="cpu",
            compute_type="int8",
            beam_size=5,
            vad_filter=True,
            language_mode="auto",
            duration_sec=duration,
        ),
        segments=segments,
        status="success",
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print("Nebula transcript imported successfully!")
    print("Lecture ID:", result.lecture_id)
    print("Language:", result.detected_language)
    print("Segments:", len(result.segments))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
