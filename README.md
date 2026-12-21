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
                - Normalization & Noise Reduction
                - Acoustic Analysis (SNR, RMS, Clipping)
                              |
                              v
                    SPEECH RECOGNITION               [Week 1]
                  faster-whisper (CTranslate2)
                - Built-in Silero VAD (Speech Detection)
                - File-Level Language Detection (En / Hi / Gu)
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
                - Model Consistency (no_speech_prob, compression_ratio)
                - Domain Vocabulary Validation
                              |
                              v
                  INITIAL STRUCTURED JSON            [Week 1+]
               (Pydantic-Validated: Accepted + Flagged)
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

-  Modular Python repository and locked Pydantic v2 output schema (`src/schema.py`)
- Starter dataset of **20 labelled audio samples** (10 Clean English, 5 Clean Hindi, 5 Noisy English; raw files kept untouched)
-  Audio preprocessing pipeline (16 kHz mono WAV via FFmpeg, loudness normalization, spectral noise reduction, Silero VAD)
-  `faster-whisper` ASR extractor with automatic file-level language detection (`en` / `hi` / `gu`) outputting structured, schema-validated JSON
-  Automated evaluation harness (`jiwer`) comparing **Baseline (Raw)** vs. **Preprocessed** WER & CER
-  Graceful error handling & `pytest` test suite for corrupted, empty, and unsupported audio files

---

## Repository Structure

```text
nebula/
├── data/
│   ├── raw/                 # Original untouched audio recordings
│   ├── labels/              # Manually verified ground-truth JSON transcripts
│   └── manifest.csv         # Metadata (language, noise level, duration)
├── src/
│   ├── audio/
│   │   └── preprocess.py    # FFmpeg conversion, normalization, denoising, acoustic stats
│   ├── asr/
│   │   └── transcribe.py    # faster-whisper inference + Silero VAD
│   ├── eval/
│   │   └── evaluate.py      # jiwer WER/CER benchmark (Baseline vs. Preprocessed)
│   └── schema.py            # Pydantic v2 data contracts (LectureOutput, Segment)
├── tests/
│   ├── test_preprocess.py   # Edge-case audio & preprocessing tests
│   └── test_pipeline.py     # Schema validation & end-to-end tests
├── pipeline.py              # Main CLI orchestrator
├── requirements.txt
└── README.md
```
---

## Day 7: Buddy Check & Integration Validation

### Automated Tests

Pulled Member B's ASR/evaluation code onto the clean branch `buddy-check/member-b` and ran the complete pytest suite.

```text
18 passed, 1 warning
```

- 12 pipeline, schema, and evaluator tests passed.
- 6 audio preprocessing tests passed.
- One runtime warning was observed during the pure-silence denoising test; it did not cause test failure.

### Noisy Audio Integration Test

Created a separate noisy test mixture using:
- Speech: `lecture_10.wav`
- Noise: `102.wav` (20-second noise recording, looped to cover the lecture)
- Noise volume: 20% of the original noise recording.

The generated test file was saved under `temp/unseen_test/`. Original source files and `data/raw/` were left untouched.

**Pipeline command:**

```powershell
python pipeline.py --input "temp\unseen_test\unseen_noisy_lecture.wav" --output-dir "outputs\unseen_test"
```

**Results:**

| Metric | Result |
|---|---:|
| Language detected | English |
| Language probability | 0.9991 |
| Speech chunks | 5 |
| Processed duration | 116.04 seconds |
| Estimated SNR | 10.64 dB |
| Clipping ratio | 0.0 |
| Transcription segments | 18 |
| Successful files | 1 |
| Failed files | 0 |

Validated JSON output:

`outputs/unseen_test/unseen_noisy_lecture.json`

**Test limitation:** This was a newly generated noisy mixture, not a fully independent unseen recording. The speech source was an existing dataset lecture (`lecture_10.wav`), mixed with a noise recording.

### Day 7 Status

- [x] Pull Member B's ASR/evaluation code on a clean branch.
- [x] Run the complete pytest suite.
- [x] Run the integrated pipeline on a newly generated noisy test mixture.
- [x] Document the Buddy Check results in README.md.

### Independent Unseen Recording Test

To strengthen the Day 7 validation, a second test was performed using independently recorded speech and background noise.

**Test data:**
- Speech: newly recorded 201.35-second English recording.
- Noise: separately recorded 20-second background noise sample.
- Mixing: noise added at a target SNR of 10 dB.
- Ground truth: manually verified transcript (391 words).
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

**Observation:** Both recordings were successfully processed and identified as English. The noisy recording showed higher transcription error than the clean recording, while maintaining low measured WER and CER.

These results represent one independent recording pair and should not be interpreted as general model accuracy.
