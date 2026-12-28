# NEBULA Reliability Rules, Confidence Formula & Test Results

Confidence scoring and validation are intentionally **decoupled and reported separately**: a high-confidence segment can still fail validation and be routed to `needs_review`.

## 1. Validation Rules (`src/reliability/check.py`)

`src/reliability/check.py` runs independently of `src/nlp/extract.py` and enforces four rule groups:

1. **Schema & Type Integrity (`validate_segment_schema_and_types`)**
   - Rejects `bool`, non-numeric strings, `NaN`, and `±inf` across all numeric fields.
   - Enforces `start >= 0`, `end > start`, non-negative `rms_volume`, `zcr`, `speech_rate_wps`, and `compression_ratio`.
   - Enforces `clipping_ratio`, `no_speech_prob`, and `confidence_score` within `[0.0, 1.0]`, and `avg_logprob <= 0.0` (while permitting negative finite `estimated_snr_db`).
   - Requires an explicit `null_reason` whenever `text is None`.
2. **Acoustic Health Rules (Signal 1)**
   - Flags low SNR (`estimated_snr_db < min_snr_db`), low volume (`rms_volume < min_rms`), and clipping (`clipping_ratio > max_clipping_ratio`), falling back to clip-level `acoustic_stats` if segment stats are absent.
3. **ASR Consistency & Hallucination Rules (Signal 2)**
   - Flags low `avg_logprob`, high `no_speech_prob`, and script-aware `compression_ratio` spikes (stricter for English than Devanagari Hindi).
   - Regex detectors catch repetition/punctuation loops (`_LOOP_ARTIFACT_RE`), foreign-script drift (`_GARBAGE_SCRIPT_RE`), Devanagari triple consonant stacks (`_TRIPLE_CLUSTER_RE`), and Hindi-to-English translation drift.
4. **Domain Vocabulary, Null Enforcement & Conflicts (Signal 3)**
   - Flags segments matching `suspected_term_errors` against `data/glossary.json` (e.g., `"frequency dome"` -> `"frequency domain"`).
   - `enforce_null_if_unreadable()` replaces empty, silent (`rms_volume < 0.001`), high-`no_speech_prob` (`>= 0.85`), or unreadable (`avg_logprob < -2.0`) segments with `text: null` and an explicit `null_reason` instead of guessing.
   - `src/reliability/conflicts.py` detects `raw_vs_preprocessed` and `glossary_match_vs_suspected_error` disagreements, preserving **both values**, a plain-English explanation, `source_text`, and `[start, end]` timestamps.

### Active Thresholds (`DEFAULT_THRESHOLDS`)
| Parameter | Threshold |
| :--- | :---: |
| `min_snr_db` | `7.0` |
| `min_rms` | `0.01` |
| `max_clipping_ratio` | `0.01` |
| `min_avg_logprob` | `-1.0` |
| `max_no_speech_prob` | `0.6` |
| `max_compression_ratio_en` | `1.9` |
| `max_compression_ratio_hi` | `2.4` |
| `two_pass_min_sim` | `65.0` |

## 2. Confidence Score Formula (`src/reliability/confidence.py`)

Each segment receives an explainable weighted score in `[0.0, 1.0]` (`confidence_score`) plus a per-component `confidence_breakdown` dictionary and confidence band (`high` >= `0.75`, `medium` >= `0.45`, `low` < `0.45`):

$$\text{confidence\_score} = \sum_{i} w_i \cdot s_i, \quad \sum_i w_i = 1.00$$

| Component Signal | Weight ($w_i$) | Normalization Rule |
| :--- | :---: | :--- |
| `logprob` | `0.30` | Linearly mapped from `[-1.5, -0.1]` to `[0.0, 1.0]` |
| `speech_presence` | `0.20` | `1.0 - no_speech_prob` (clamped to `[0.0, 1.0]`) |
| `input_quality` | `0.20` | Combines `estimated_snr_db`, `rms_volume`, and `clipping_ratio` |
| `glossary_match` | `0.15` | `1.0` on clean match, `0.75` neutral baseline, penalized on suspected errors |
| `pass_agreement` | `0.15` | Raw vs. preprocessed similarity in `[0.0, 1.0]` (`0.5` if single-pass) |

Confidence is always displayed **separately from validation status** in both JSON outputs and the Streamlit review UI.

## 3. Automated Test Results & High-Confidence Wrong-Output Proof

- **Test Suite Status:** `python -m pytest -v` passes **83/83** automated tests covering preprocessing, acoustic features, audio slicing, SQLite persistence, NLP extraction, schema/type validation, confidence scoring, null enforcement, and conflict detection.
- **Key Edge Case — High-Confidence Wrong Output (`tests/test_reliability.py` / `tests/test_confidence_conflicts.py`):**
  - **Input:** `"We analyze the signal in the frequency dome."` with spotless acoustic/ASR metrics (`avg_logprob = -0.15`, `no_speech_prob = 0.02`, `estimated_snr_db = 20.0 dB`, `clipping_ratio = 0.0`, `pass_agreement = 0.95`).
  - **Confidence Output:** `confidence_band = "high"`.
  - **Validation Output:** **FAILED (`needs_review`)** with `suspected_term_error` (`"frequency dome"` -> `"frequency domain"`).
  - **Takeaway:** High model confidence never overrides domain or schema validation rules.