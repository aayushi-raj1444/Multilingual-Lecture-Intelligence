from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from src.schema import LectureOutput


class BaseExtractor(ABC):
    """Common interface for all NEBULA input extractors."""

    supported_extensions: set[str] = set()

    @classmethod
    def supports(cls, file_path: Path) -> bool:
        return file_path.suffix.lower() in cls.supported_extensions

    @abstractmethod
    def extract(self, file_path: Path, **kwargs) -> LectureOutput:
        """Process a file and return a schema-validated LectureOutput."""

    def extract_stream(self, file_path: Path, **kwargs) -> Iterator:
        """Optional streaming hook; defaults to yielding the full extract() result."""
        yield self.extract(file_path, **kwargs)


class ExtractorRegistry:
    """Dynamically routes files to registered extractors by extension."""

    def __init__(self) -> None:
        self._extractors: dict[str, BaseExtractor] = {}

    def register(self, extractor: BaseExtractor) -> None:
        for ext in extractor.supported_extensions:
            self._extractors[ext.lower()] = extractor

    @property
    def supported_extensions(self) -> set[str]:
        return set(self._extractors.keys())

    def is_supported(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self._extractors

    def get_extractor(self, file_path: Path) -> BaseExtractor:
        ext = file_path.suffix.lower()
        if ext not in self._extractors:
            supported = ", ".join(sorted(self._extractors)) or "none"
            raise ValueError(
                f"Unsupported file extension '{ext or '<none>'}'. "
                f"Supported extensions: {supported}"
            )
        return self._extractors[ext]