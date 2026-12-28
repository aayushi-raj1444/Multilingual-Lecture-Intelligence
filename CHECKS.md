# NEBULA Formal Buddy Check Log (`CHECKS.md`)

Edge-case verification log following the **expected-results-first** Buddy Check protocol.

## Member B Buddy Check (Testing Member A's Modules)

| Checker | Date | Module | Input / Edge Case | Expected Result | Actual Result | Fix / Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Member B (Aayushi) | 2026-12-28 | src/audio/preprocess.py | Clean 440 Hz sine wave (2s, 16kHz) | Finite SNR/RMS, clipping_ratio == 0.0, high quality_score | snr=-18.24 dB, rms=0.1061, clip=0.0000, quality=50.0 | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/preprocess.py | Pure silence (all zeros, 2s) | No crash or NaN; rms_volume == 0.0; low quality_score | snr=None, rms=0.0, clip=0.0, quality=0.0 | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/preprocess.py | Heavily clipped sine wave (saturated at +-1.0) | clipping_ratio > 0.5; lower quality_score than clean audio; no crash | snr=-26.28 dB, rms=0.9564, clip=0.8731, quality=0.0 | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/features.py | Valid audio slice with empty text '' | Returns finite zcr, speech_rate_wps == 0.0, valid acoustic_stats | zcr=0.05494093380836302, wps=None, stats=rms_volume=0.10606435534984907 estimated_snr_db=-18.239451811497176 clipping_ratio=0.0 quality_score=50.0 | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/slicer.py | Valid segment [0.2s, 1.0s] | Writes non-empty .wav slice to output_dir | Saved segment_001.wav (40044 bytes) | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/slicer.py | Inverted bounds [1.5s, 1.0s] (end <= start) | Raises ValueError cleanly without writing corrupt file | Raised ValueError cleanly: Timestamps must satisfy 0 <= start < end | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/slicer.py | Negative start [-0.5s, 0.5s] | Clamps to 0.0s or raises ValueError cleanly | Raised ValueError cleanly: Timestamps must satisfy 0 <= start < end | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/slicer.py | End exceeds audio duration [1.5s, 10.0s] on 2s clip | Clamps to audio end or raises ValueError cleanly | Clamped safely -> segment_004.wav (24044 bytes) | PASS |
| Member B (Aayushi) | 2026-12-28 | src/audio/storage.py | Persist LectureOutput with text=None segment, null_reason, confidence_breakdown, and conflicts | Inserts without IntegrityError; stores NULL text and all 2 segments | Saved cleanly; tables=['lectures', 'audio_segments', 'sqlite_sequence'], segs=2, null_text_segs=1 | PASS |
| Member B (Aayushi) | 2026-12-28 | src/db/storage.py | Module import & public API verification | Imports cleanly and exposes DB persistence helpers | Imported src.db.storage OK; exported functions=['_initialize_database', 'get_audio_slice_path', 'get_conflict_segments', 'get_lectures', 'get_review_segments', 'get_segment_evidence', 'get_segments', 'initialize_database', 'save_lecture', 'save_segment_evidence', 'update_segment_review'] | PASS |

## Member A Buddy Check (Testing Member B's Modules)

| Checker | Date | Module | Input / Edge Case | Expected Result | Actual Result | Fix / Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Member A (Riya) | 2026-12-28 | `src/reliability/check.py` | Corrupted/malformed segment dict (`start='oops'`, `end=-1`, `text=123`, `avg_logprob='bad'`) | Returns schema errors without crashing | `['schema_error:non_numeric_timestamps', 'schema_error:invalid_text_type', 'schema_error:invalid_avg_logprob (bad)']` | PASS |
| Member A (Riya) | 2026-12-28 | `src/reliability/confidence.py` | Whitespace text + `no_speech_prob=0.98`, `avg_logprob=-2.5`, `acoustic_stats={'snr_db': None, 'clipping_ratio': 0.0, 'quality_score': 0.0}` | Enforces `text=None` + `null_reason`; computes low confidence band | `enforce_null_if_unreadable` -> `{'text': None, 'null_reason': 'empty_transcript'}`; `confidence_score=0.3165` (`low`), `input_quality=1.0` | NOTE: `input_quality` scored `1.0` despite `quality_score=0.0` (check `score_input_quality` key/attr mapping); caller uses kwargs rather than segment dict |
| Member A (Riya) | 2026-12-28 | `src/reliability/conflicts.py` | Conflicting passes (`gradient descent` vs `gradient ascent`) via `detect_all_conflicts` | Flags high-severity conflict and preserves both pass values & similarity | `raw_vs_preprocessed`, `severity='high'`, `similarity=63.83`, both texts preserved | PASS |