from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class AcousticStats(BaseModel):
    """Acoustic measurements and provisional quality score."""
    rms_volume: Optional[float] = None
    estimated_snr_db: Optional[float] = None
    clipping_ratio: Optional[float] = None
    quality_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Provisional normalized acoustic quality score (0-100)",
    )


class Segment(BaseModel):
    """Single timestamped speech segment from faster-whisper."""
    start: float = Field(..., ge=0.0, description="Segment start time in seconds")
    end: float = Field(..., ge=0.0, description="Segment end time in seconds")
    text: Optional[str] = Field(
        default=None,
        description="Transcribed text, or null if unreadable/silent",
    )

    # Whisper metadata (used by the Reliability Engine)
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    compression_ratio: Optional[float] = None

    # Reliability fields
    status: Literal["pending", "accepted", "needs_review"] = "pending"
    flag_reason: Optional[str] = None
    terminology_suggestions: List[dict] = Field(default_factory=list)
    null_reason: Optional[str] = None
    confidence_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_breakdown: Optional[dict] = None

    # Per-segment acoustic & language fields (all optional)
    acoustic_stats: Optional[AcousticStats] = None
    audio_slice_path: Optional[str] = None
    zcr: Optional[float] = None
    speech_rate_wps: Optional[float] = None
    language: Optional[str] = None
    is_code_switched: Optional[bool] = None


class ExtractedInformation(BaseModel):
    """Populated by the technical extraction module."""
    topic: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)
    glossary_matches: List[str] = Field(default_factory=list)
    suspected_term_errors: List[dict] = Field(default_factory=list)


class ModelMetadata(BaseModel):
    """Whisper inference settings and clip metadata for reproducibility."""
    model_name: str
    device: str
    compute_type: str
    beam_size: int
    vad_filter: bool
    language_mode: str = "auto"
    duration_sec: Optional[float] = None


class ConflictRecord(BaseModel):
    """Structured disagreement between passes or glossary vs. raw text."""
    conflict_type: Literal[
        "raw_vs_preprocessed",
        "glossary_match_vs_suspected_error",
        "suspected_term_vs_glossary",
    ]
    severity: Literal["low", "medium", "high"] = "medium"
    left_source: str
    left_value: Optional[str] = None
    right_source: str
    right_value: Optional[str] = None
    explanation: str
    source_text: Optional[str] = None
    segment_index: Optional[int] = None
    start: Optional[float] = None
    end: Optional[float] = None
    similarity: Optional[float] = None


class LectureOutput(BaseModel):
    # ... existing Week 1/2/3 fields ...
    template: Optional[str] = None
    route: Literal["AUTO_ACCEPT", "HUMAN_REVIEW"] = "AUTO_ACCEPT"
    route_reasons: List[str] = Field(default_factory=list)
    """Top-level v1 JSON contract for NEBULA."""
    lecture_id: str
    audio_file: str
    preprocessed: bool = False
    detected_language: Optional[str] = Field(
        default=None,
        description="File-level ISO language code (e.g., 'en', 'hi', 'gu')",
    )
    language_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    model_metadata: Optional[ModelMetadata] = None
    acoustic_stats: Optional[AcousticStats] = None
    segments: List[Segment] = Field(default_factory=list)
    extracted_information: ExtractedInformation = Field(
        default_factory=ExtractedInformation
    )
    review_required: bool = False
    conflicts: List[ConflictRecord] = Field(default_factory=list)
    status: Literal["success", "error"] = "success"
    error: Optional[str] = None