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
-  Starter dataset of **20 manually labelled single-language audio samples** (5 Clean English, 5 Clean Hindi, 5 Clean Gujarati, 5 Noisy/Difficult; raw files kept untouched)
-  Audio preprocessing pipeline (16 kHz mono WAV via FFmpeg, loudness normalization, high-pass filter, spectral noise reduction, Silero VAD)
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
