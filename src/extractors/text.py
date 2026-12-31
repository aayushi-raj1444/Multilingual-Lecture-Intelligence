from pathlib import Path

from src.extractors.base import BaseExtractor
from src.schema import LectureOutput, Segment


class TextExtractor(BaseExtractor):
    """Extracts structured LectureOutput from plain-text (.txt, .md) files."""

    supported_extensions = {".txt", ".md"}

    def extract(self, file_path: Path, **kwargs) -> LectureOutput:
        path = Path(file_path)
        lecture_id = kwargs.get("lecture_id") or path.stem

        if not path.exists():
            return LectureOutput(
                lecture_id=lecture_id,
                audio_file=path.name,
                status="error",
                error=f"Text file not found: {path}",
            )

        try:
            content = path.read_text(encoding="utf-8").strip()
        except Exception as exc:
            return LectureOutput(
                lecture_id=lecture_id,
                audio_file=path.name,
                status="error",
                error=f"Failed to read text file: {exc}",
            )

        if not content:
            return LectureOutput(
                lecture_id=lecture_id,
                audio_file=path.name,
                status="error",
                error=f"Text file is empty: {path.name}",
            )

        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        segments = [
            Segment(start=0.0, end=0.0, text=para, status="pending")
            for para in paragraphs
        ]

        return LectureOutput(
            lecture_id=lecture_id,
            audio_file=path.name,
            preprocessed=False,
            segments=segments,
            status="success",
        )