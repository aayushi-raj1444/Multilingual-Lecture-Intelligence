# NEBULA – Multilingual Lecture Intelligence

> **Turning unreliable lecture recordings into structured, verified knowledge.**

---

## System Architecture

```text
                AUDIO INPUT (.mp3 / .wav / .m4a)
                              |
                              v
                    AUDIO PREPROCESSING              [Week 1]
                - 16 kHz Mono Conversion (FFmpeg)
                - Loudness Normalization
                - Spectral Noise Reduction
                - Acoustic Analysis (SNR, RMS, Clipping)
                              |
                              v
                    SPEECH RECOGNITION               [Week 1]
                  faster-whisper (CTranslate2)
                - Built-in Silero VAD (Speech Detection)
                - File-Level Language Detection
                - Segment Timestamps
                              |
                              v
                    TECHNICAL EXTRACTION             [Week 2]
                - Technical Keyword Extraction
                - Engineering Glossary Matching
                              |
                              v
                     RELIABILITY ENGINE              [Week 3]
                - Acoustic Health Rules (SNR / Volume)
                - Model Consistency
                  (no_speech_prob, compression_ratio)
                - Domain Vocabulary Validation
                              |
                              v
                  INITIAL STRUCTURED JSON            [Week 1+]
               (Pydantic-Validated Output)
                              |
                +-------------+-------------+
                |                           |
                v                           v
            ACCEPTED                     FLAGGED
         (Auto-Approved)             (Needs Review)
                |                           |
                |                           v
                |                    STREAMLIT APP   [Week 3]
                |              (Human-in-the-Loop Queue:
                |               Listen, Edit, Approve)
                |                           |
                +-------------+-------------+
                              |
                              v
                    FINAL VERIFIED JSON
```

---

## Week 1: Core Extraction Engine

- Modular Python repository and Pydantic v2 output schema (`src/schema.py`).
- Starter dataset of **20 labelled audio samples**:
  - 10 Clean English
  - 5 Clean Hindi
  - 5 Noisy English
  - Gujarati samples were not included in Week 1.
- Original recordings in `data/raw/` and `data/noisy/` were kept untouched during preprocessing and testing.
- Audio preprocessing pipeline using FFmpeg for 16 kHz mono WAV conversion, loudness normalization, spectral noise reduction, and Silero VAD.
- `faster-whisper` ASR extractor with automatic file-level language detection (`language=None`), producing structured, schema-validated JSON. Week 1 evaluation covered English and Hindi.
- Automated evaluation harness using `jiwer` to compare **Baseline (Raw)** and **Preprocessed** WER and CER.
- Graceful error handling and automated `pytest` tests covering corrupted, empty, and unsupported audio files.
- Command-line pipeline connecting preprocessing, speech recognition, and structured JSON generation.

### Deliberate Implementation Deviations

| Area | Original Plan | Week 1 Implementation |
|---|---|---|
| Dataset composition | 5 Clean English, 5 Clean Hindi, 5 Clean Gujarati, 5 Noisy/Difficult | 10 Clean English, 5 Clean Hindi, 5 Noisy English. No Gujarati samples were included. |
| High-pass filtering | Active 80 Hz high-pass filter before denoising | Disabled for Week 1. `apply_high_pass_filter()` remains defined in `src/audio/preprocess.py`, but its call is commented out in `preprocess_audio()`. |

Automatic file-level language detection is used through `language=None`. Gujarati was not part of the Week 1 dataset or evaluation.

Week 1 preprocessing results therefore reflect 16 kHz mono conversion, loudness normalization, spectral noise reduction, and Silero VAD without high-pass filtering.

### Week 1 Benchmark Results

The evaluation harness compared raw audio against preprocessed audio across the 20-sample dataset.

| Metric | Baseline (Raw) | Preprocessed |
|---|---:|---:|
| Average WER | 21.39% | 21.95% |
| Average CER | 14.33% | 12.41% |
| Files evaluated | 20 | 20 |
| Failed / Missing files | 0 | 0 |

**Observations:**
- WER increased by 0.56 percentage points after preprocessing.
- CER decreased by 1.92 percentage points.
- The results show mixed effects: preprocessing improved character-level error but did not improve average word-level error.

These measurements are retained as the Week 1 baseline for further improvement.

---

## Repository Structure

```text
nebula/
├── data/
│   ├── raw/                 # Original clean audio recordings (en/, hi/)
│   ├── noisy/               # Original noisy English recordings
│   ├── labels/              # Ground-truth JSON transcripts
│   └── manifest.csv         # Metadata (language, noise level, duration)
├── docs/                    # Benchmark reports and documentation
├── outputs/                 # Evaluation reports and generated outputs
├── src/
│   ├── audio/
│   │   └── preprocess.py    # FFmpeg conversion, normalization, denoising, acoustic stats
│   ├── asr/
│   │   └── transcribe.py    # faster-whisper inference
│   ├── eval/
│   │   └── evaluate.py      # jiwer WER/CER benchmark
│   └── schema.py            # Pydantic v2 data contracts
├── tests/
│   ├── test_preprocess.py   # Audio preprocessing and edge-case tests
│   └── test_pipeline.py     # Schema, evaluator, and pipeline tests
├── pipeline.py              # Main CLI orchestrator
├── requirements.txt
└── README.md
```

---

## Integration & Validation Results

### Automated Test Suite

The integrated repository was tested using `pytest`.

```text
18 passed, 1 warning
```

- 12 pipeline, schema, and evaluator tests passed.
- 6 audio preprocessing tests passed.
- One runtime warning occurred during the pure-silence denoising test. It did not cause a test failure.

The test suite covers schema validation, evaluation behaviour, preprocessing edge cases, and graceful handling of invalid audio inputs.

### Noisy Audio Integration Test

A separate noisy test mixture was generated to validate the integrated pipeline.

**Test inputs:**
- Speech: `lecture_10.wav`
- Noise: `102.wav` (20-second noise recording, looped to cover the lecture)
- Noise volume: 20% of the original noise recording.
- Generated test file: `temp/unseen_test/unseen_noisy_lecture.wav`

Original source recordings and `data/raw/` were left untouched.

**Pipeline command:**

```powershell
python pipeline.py --input "temp\unseen_test\unseen_noisy_lecture.wav" --output-dir "outputs\unseen_test"
```

**Results:**

| Metric | Result |
|---|---:|
| Detected language | English |
| Language probability | 0.9991 |
| Speech chunks | 5 |
| Processed duration | 116.04 seconds |
| Estimated SNR | 10.64 dB |
| Clipping ratio | 0.0 |
| Transcript segments | 18 |
| Successful files | 1 |
| Failed files | 0 |

Validated JSON output:

`outputs/unseen_test/unseen_noisy_lecture.json`

**Test limitation:** This was a newly generated noisy mixture, not a fully independent unseen recording. The speech source was an existing dataset lecture (`lecture_10.wav`) mixed with a separate noise recording.

### Independent Unseen Recording Test

An additional validation was performed using independently recorded speech and background noise.

**Test data:**
- Speech: newly recorded 201.35-second English recording.
- Noise: separately recorded 20-second background noise sample.
- Mixing: noise added at a target SNR of 10 dB.
- Ground truth: manually verified transcript containing 391 words.
- Original dataset and `data/raw/` remained untouched.

**Pipeline commands:**

```powershell
python pipeline.py --input "temp\unseen_test\unseen_clean.wav" --output-dir "outputs\unseen_independent_clean"

python pipeline.py --input "temp\unseen_test\unseen_noisy.wav" --output-dir "outputs\unseen_independent_noisy"
```

**Pipeline results:**

| Metric | Clean | Noisy |
|---|---:|---:|
| Input duration | 201.35 s | 201.35 s |
| Speech chunks | 18 | 17 |
| Detected language | English | English |
| Language probability | 0.9993 | 0.9987 |
| Estimated post-processing SNR | 12.53 dB | 10.57 dB |
| RMS volume | 0.07999 | 0.07895 |
| Clipping ratio | 0.0 | 0.0 |
| Transcript segments | 30 | 48 |
| Pipeline status | Success | Success |

**WER/CER evaluation against the manually verified reference:**

| Metric | Clean | Noisy |
|---|---:|---:|
| WER | 0.25% | 2.02% |
| CER | 0.04% | 0.52% |
| Evaluation status | OK | OK |

Evaluation report:

`temp/unseen_test/independent_wer_cer.csv`

**Observations:**

- Both recordings were successfully processed and identified as English.
- The noisy recording showed higher transcription error than the clean recording.
- Both recordings maintained low measured WER and CER.
- These results represent one independent recording pair and should not be interpreted as general model accuracy.

---

## Week 1 Exit Criteria

| Criterion | Status |
|---|---|
| CLI command runs audio-to-JSON pipeline | Verified |
| 20-sample WER/CER evaluation reproducible | Verified |
| Original `data/raw/` recordings remain untouched | Verified |
| Corrupted files produce structured error JSON without crashing | Verified through automated tests |

The Week 1 core extraction pipeline and its functional exit criteria have been validated.

---

## Week 2: Architecture Status & Benchmark

- **Conditional Audio DSP (`src/audio/preprocess.py`):** 16 kHz mono FFmpeg conversion, loudness normalization, and SNR-gated spectral denoising (`SNR_DENOISING_THRESHOLD_DB=10.0`, `NOISE_REDUCTION_STRENGTH=0.3`). The 80 Hz high-pass filter remains disabled pending isolated A/B evaluation.
- **Per-Segment Features, Slicing & Storage (`src/audio/features.py`, `src/audio/slicer.py`, `src/audio/storage.py`):** Extracts per-segment RMS, SNR, clipping ratio, ZCR, and speech rate (WPS), saves padded `.wav` segment slices to `temp/audio_slices/`, and persists lecture/segment records to SQLite (`data/nebula.db`).
- **Technical NLP Extraction (`src/nlp/extract.py`, `src/nlp/language.py`, `data/glossary.json`):** Unicode-safe TF-IDF (`ngram_range=(1, 3)`), RapidFuzz + phonetic-skeleton glossary matching with Hindi Devanagari aliases (`70.1%` keyword recall across 20 clips), and per-segment language/code-switch tagging (toggleable via `--no-nlp`).
- **3-Signal Reliability Engine (`src/reliability/check.py`):** Flags segments needing human review using acoustic health, Whisper uncertainty/hallucination checks, and suspected technical term errors; wired into `pipeline.py` with graceful fallback so optional NLP/reliability errors never fail a valid ASR run.
- **Automated Tests (`tests/`):** 57 passing `pytest` tests covering audio preprocessing, per-segment features, audio slicing, SQLite storage, NLP extraction, reliability rules, and pipeline error fallbacks.

### Week 2 Benchmark Results (Conditional SNR-Gated DSP)

Evaluated across all 20 clips (`faster-whisper` `small`, `cpu`, `int8`, auto language detection; full breakdown in `docs/week2_dsp_report.md`):

| Category | Samples | Average WER | Average CER |
| :--- | :---: | :---: | :---: |
| Clean English (`en/clean`) | 10 | 1.19% | 0.47% |
| Noisy English (`en/noisy`) | 5 | 2.29% | 1.92% |
| Clean Hindi (`hi/clean`) | 5 | 71.98% | 41.80% |
| **Overall (Week 2)** | **20** | **19.16%** | **11.17%** |

*Comparison vs. Week 1:* Overall WER improved from **21.39%** (Week 1 baseline) and **21.95%** (Week 1 preprocessed) to **19.16%**; overall CER improved from **14.33%** / **12.41%** to **11.17%**. All 20 clips had estimated SNR above 10 dB (24.48–44.25 dB), so spectral denoising was skipped on every clip.

### Week 2 Reproduction Commands

```powershell
# 1. Full Week 2 pipeline (Preprocess + ASR + Features/Slices + NLP + Reliability + SQLite)
python pipeline.py --input data/raw --output-dir outputs/w2_preprocessed/raw
python pipeline.py --input data/noisy --output-dir outputs/w2_preprocessed/noisy

# 2. CLI toggles (skip preprocessing or skip NLP/reliability)
python pipeline.py --input data/raw/en/lecture_01.wav --output-dir outputs/test_raw --no-preprocess
python pipeline.py --input data/raw/en/lecture_01.wav --output-dir outputs/test_no_nlp --no-nlp

# 3. Evaluate WER/CER against ground-truth labels
python -m src.eval.evaluate --labels-dir data/labels --pred-dir outputs/w2_preprocessed

# 4. Run full automated test suite (57 tests)
python -m pytest -v

## Week 3 Reliability, SQLite & Streamlit Review UI

- **Reliability & Confidence Docs:** See [`docs/reliability_rules.md`](docs/reliability_rules.md) for the full validation rules list, confidence score formula, and high-confidence wrong-output test results.
- **Formal Buddy Check Log:** See [`CHECKS.md`](CHECKS.md) for edge-case verification results across audio features, slicing, SQLite storage, and reliability modules.
- **Human-in-the-Loop UI (`app/streamlit_app.py`):** Loads processed lectures from JSON or SQLite (`src/db/storage.py` / `src/audio/storage.py`), displays confidence separately from validation status, plays exact `[start, end]` audio slices (`src/audio/slicer.py`), shows raw-vs-preprocessed and glossary conflicts side by side, and exports **Final Verified JSON**.

### Week 3 Run & Verification Commands

```powershell
# 1. Run full pipeline with multi-pass raw-vs-preprocessed conflict detection
python pipeline.py --input data/raw/en/lecture_01.wav --output-dir outputs/demo --compare-raw

# 2. Launch the Streamlit Human-in-the-Loop Review App
streamlit run app/streamlit_app.py

# 3. Run the complete test suite (83 tests)
python -m pytest -v
```

## Week 4 Final Evaluation Results (`32` Labelled Clips)

### 1. WER / CER Benchmark (`src/eval/evaluate.py`)
Evaluated on `32` UTF-8 ground-truth JSONs in `data/labels/` (`TOTAL FILES: 32 | FAILED/MISSING: 0`). Missing, failed, and corrupted predictions remain penalized at `100.00%` error.

| Category | n | Baseline `--no-preprocess` (WER / CER) | Preprocessed (WER / CER) | Delta (WER / CER) |
| :--- | :---: | :---: | :---: | :---: |
| `en/clean` (`lecture_01`–`10`) | 10 | 0.44% / 0.23% | 1.14% / 0.68% | +0.70 pp / +0.45 pp |
| `en/clean` (`new_sample01`–`12`) | 12 | 0.36% / 0.32% | 0.74% / 0.47% | +0.38 pp / +0.15 pp |
| `en/clean` (all) | 22 | 0.40% / 0.28% | 0.92% / 0.57% | +0.53 pp / +0.29 pp |
| `en/noisy` (`overlapped_01`–`05`) | 5 | 2.21% / 2.08% | 3.08% / 2.37% | +0.87 pp / +0.29 pp |
| **English (`en` — all)** | **27** | **0.73% / 0.61%** | **1.32% / 0.90%** | **+0.59 pp / +0.29 pp** |
| **Hindi (`hi/clean`, `sample_1`–`5`)** | **5** | **62.84% / 32.57%** | **62.24% / 31.17%** | **-0.60 pp / -1.40 pp** |
| **Overall** | **32** | **10.44% / 5.61%** | **10.84% / 5.63%** | **+0.40 pp / +0.02 pp** |

*Note:* Following the loud-speech null-rescue fix in `src/reliability/confidence.py`, `lecture_01` dropped from `2.94% -> 0.37%` WER and `overlapped_lecture_01` dropped from `3.28% -> 0.73%` WER.

### 2. Reliability Engine Flag Precision / Recall (`src/eval/eval_reliability.py`)

| WER Cutoff | Flag Rule (`min_flag_ratio`) | TP | FP | FN | TN | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `>= 15%` | `0.00` (any segment, pre-glossary refresh) | 5 | 7 | 0 | 20 | 0.417 | 1.000 | 0.588 |
| `>= 15%` | `0.20` (>=20% segments)* | 5 | 0 | 0 | 27 | 1.000 | 1.000 | 1.000 |
| `>= 5%` | `0.00` (any segment) | 5 | 7 | 1 | 19 | 0.417 | 0.833 | 0.556 |

*\*Length-imbalance caveat:* All 5 high-WER positives are short Hindi clips (`1–3` segments), while English clips are longer; see [`docs/what_failed_report.md`](docs/what_failed_report.md) for full details.

## Week 4 Reproduction Commands

# 1. Run full automated test suite
python -m pytest -v

# 2. Evaluate WER/CER against all 32 labelled clips
python -m src.eval.evaluate --labels-dir data/labels --pred-dir outputs/w4_preprocessed --csv-out outputs/eval_w4_preprocessed.csv

# 3. Run Reliability Engine checks
python -m src.reliability.check --input outputs/w4_preprocessed --out-dir outputs/w4_checked --review-queue outputs/w4_review_queue.json

# 4. Measure Reliability Engine Precision / Recall / F1
python -m src.eval.eval_reliability --pred-dir outputs/w4_checked --eval-csv outputs/eval_w4_preprocessed.csv --wer-thresh 0.15 --csv-out outputs/eval_w4_reliability.csv

# 5. Launch the Human-in-the-Loop Streamlit Review UI
streamlit run app/streamlit_app.py

### 1. Modular Multi-Input Extraction (`src/extractors/`)
- **`BaseExtractor` & `ExtractorRegistry` (`src/extractors/base.py`):** Abstract extractor interface and extension-based router (`is_supported()`, `get_extractor()`) so new formats can be plugged in without modifying `pipeline.py`.
- **`AudioExtractor` (`src/extractors/audio.py`):** Wraps NEBULA's preprocessing, `faster-whisper` ASR, per-segment acoustic features, audio slicing, and reliability hooks while returning the unified `LectureOutput` schema.
- **`TextExtractor` (`src/extractors/text.py`):** Parses `.txt` and `.md` lecture transcripts/notes into paragraph-level `Segment` objects and returns a valid `LectureOutput`, allowing downstream NLP and verification stages to work unchanged.
- **`pipeline.py`:** Routes all inputs through `build_default_registry()` instead of hardcoded audio extensions, lazy-loads `WhisperModel` only when audio files are present, and emits a valid `status="error"` JSON for unsupported extensions.

### 2. Streaming Partial Results (`src/asr/transcribe.py`, `app/streamlit_app.py`)
- **`transcribe_stream()`:** Uses `faster-whisper`'s lazy segment generator to yield incremental `metadata` (detected language, probability, duration), `segment`, and final `result` (`LectureOutput`) events while keeping `transcribe_audio()` 100% backward-compatible.
- **Streamlit Live Progress UI (`app/streamlit_app.py`):** Displays detected language, a live progress bar, and timestamped transcript segments inside `st.status(...)` as decoding runs, followed by the Review Queue, Conflicts & Evidence, and always-visible **Download JSON** export.

### 3. Concurrency & Pipeline Optimization
- **Per-Segment `ThreadPoolExecutor` (`src/extractors/audio.py`):** Runs independent per-segment acoustic feature extraction and WAV slicing in parallel while preserving original segment ordering and isolating per-segment errors.
- **Batch Concurrency (`--workers N` in `pipeline.py`):** Optional multi-threaded batch execution (`default=1`). File I/O and preprocessing overlap across threads while `WhisperModel` inference is serialized behind `MODEL_LOCK` and SQLite writes remain on the main thread.

### Reproduction Commands

# 1. Process a text/markdown file via TextExtractor (skips Whisper load)
python pipeline.py --input README.md --output-dir outputs/test_text --no-preprocess

# 2. Run concurrent batch processing with 2 worker threads
python pipeline.py --input data/raw/hi --output-dir outputs/test_workers --workers 2 --no-preprocess

# 3. Launch live-streaming Streamlit HITL Review UI
streamlit run app/streamlit_app.py

# 4. Run full automated test suite (116 tests)
python -m pytest -v

## Week 3 Architecture: Dynamic Templates, Routing & Human Review

Input Document (.wav / .mp3 / .m4a / .txt / .md)
       │
       ▼
src/extractors/ (ExtractorRegistry: AudioExtractor / TextExtractor)
       │
       ▼
src/templates/matcher.py  (difflib: headings, labels, layout)
       ├── MATCHED_ACTIVE  ─────────────────────────┐ (0 LLM calls)
       ├── MATCHED_DRAFT   ──► HUMAN_REVIEW ────────┤ (pending approve.py)
       ├── AMBIGUOUS       ──► HUMAN_REVIEW ────────┤ (no guessing)
       └── NO_MATCH        ──► generator.py (Ollama structured JSON)
                                 ├── Offline / Error ──► HUMAN_REVIEW ([LLM OFFLINE])
                                 └── Draft JSON      ──► validator.py (label + type check)
                                                           ├── Invalid ──► HUMAN_REVIEW
                                                           └── Valid   ──► Save DRAFT -> HUMAN_REVIEW
                                                                                 │
                                                                    python approve.py <template_id>
                                                                                 ▼
                                                                     Status promoted: DRAFT -> ACTIVE
       │
       ▼
Reliability Engine (check.py, confidence.py, conflicts.py)
       │
       ▼
pipeline.py: process_record() -> Routing Rule
       ├── AUTO_ACCEPT   (0 failed rules, 0 conflicts, no null/uncertain fields)
       └── HUMAN_REVIEW  (explicit route_reasons list -> Streamlit Review Queue)
       │
       ▼
SQLite Persistence (data/nebula.db) & Verified JSON Output
