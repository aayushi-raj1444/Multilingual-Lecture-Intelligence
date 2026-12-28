# Week 2: Conditional SNR-Gated DSP and ASR Benchmark

**Pipeline:** `src/audio/preprocess.py` with conditional SNR-gated denoising (`SNR_DENOISING_THRESHOLD_DB=10.0`, `NOISE_REDUCTION_STRENGTH=0.3`). The resulting WAV files were passed to `pipeline.py` using `--no-preprocess` to avoid preprocessing them twice. ASR configuration: faster-whisper `small`, `cpu`, `int8`, automatic language detection.

**Dataset:** 20 clips (10 clean English, 5 noisy overlapped English, 5 clean Hindi) evaluated against `data/labels/` using `src/eval/evaluate.py`. All 20 predictions succeeded; no missing or failed files.

## 1. Conditional Denoising Gate Audit

| Dataset | Clips | Initial SNR range | Denoising applied |
| :--- | :---: | :---: | :---: |
| Clean English | 10 | 24.53–30.78 dB | 0 |
| Clean Hindi | 5 | 36.56–44.25 dB | 0 |
| Noisy overlapped English | 5 | 24.48–30.41 dB | 0 |
| **Total** | **20** | **24.48–44.25 dB** | **0** |

All 20 clips had estimated SNR above the configured 10 dB threshold. Therefore, spectral denoising was skipped for every clip.

**Observation:** The current SNR estimator does not clearly distinguish overlapped English recordings from clean English recordings. The noisy clips received estimated SNR values similar to those of clean English clips. This is a limitation to investigate before relying on the estimator to identify overlapping speech.

## 2. Conditional-Gate ASR Results

| Category | Samples | Average WER | Average CER |
| :--- | :---: | :---: | :---: |
| Clean English (`en/clean`) | 10 | 1.19% | 0.47% |
| Noisy English (`en/noisy`) | 5 | 2.29% | 1.92% |
| Clean Hindi (`hi/clean`) | 5 | 71.98% | 41.80% |
| **Overall** | **20** | **19.16%** | **11.17%** |

## 3. Comparison Against Week 1

| Benchmark | Average WER | Average CER |
| :--- | :---: | :---: |
| Week 1 baseline | 21.39% | 14.33% |
| Week 1 preprocessed | 21.95% | 12.41% |
| Week 2 conditional-gate run | **19.16%** | **11.17%** |

Compared with the Week 1 baseline, the current run has a WER reduction of 2.23 percentage points and a CER reduction of 3.16 percentage points.

Compared with the Week 1 preprocessed run, WER is lower by 2.79 percentage points and CER by 1.24 percentage points.

These are observed benchmark differences, not proof that conditional denoising caused the improvement. Denoising was skipped on every clip, and the comparison should be interpreted in the context of the pipeline and audio-processing configurations.

## 4. Key Observations

1. **Conditional gate behavior:** The SNR gate executed across all 20 clips. None crossed the 10 dB threshold, so no spectral denoising was applied.
2. **English ASR performance:** Clean English averaged 1.19% WER, while noisy overlapped English averaged 2.29% WER.
3. **Hindi remains challenging:** Hindi averaged 71.98% WER and 41.80% CER. These higher error rates substantially affect the overall averages and should be considered separately from English performance.
4. **SNR estimator limitation:** The estimated SNR ranges for clean and overlapped English are similar. The current estimator may not adequately represent interference caused by overlapping speakers.
5. **High-pass filter A/B evaluation:** An isolated 80 Hz HPF comparison was conducted on all five noisy English recordings using identical faster-whisper settings. Without HPF, the average across the five recordings was 2.02% WER and 1.78% CER; with HPF, it was 2.33% WER and 1.87% CER. HPF worsened the aggregate results, so it remains disabled in the main preprocessing pipeline.

## 5. Next Steps

- Investigate why overlapped speech receives relatively high estimated SNR values.
- Validate the SNR estimator and threshold using representative clean and overlapped recordings. Do not lower the threshold merely to force denoising.
- Keep the 80 Hz high-pass filter disabled based on the completed five-recording A/B evaluation.
- Continue testing short segments, pure silence, clipped audio, invalid segment boundaries, and audio-slicer bounds.
- Preserve the Week 1 benchmark CSV files for reproducible comparisons.

## 6. Week 2 Buddy Check — NLP Integration
- Confirmed Member B's NLP integration is present in `main` through the merged Week 2 NLP integration PR.
- Ran the integrated pipeline on the unseen recording `data/raw/en/lecture_10.wav`.
- Processing completed successfully: 5 speech chunks, 18 ASR segments, detected language English (p=0.999).
- Verified that `extracted_information` was populated:
  - Topic: Signals And Systems
  - Glossary matches included Fourier transform, Fourier series, causality, linearity, and systems theory.
  - Suspected terminology correction: "imaging processing" → "image processing" (88.24 similarity).
- Keyword extraction returned some generic words alongside relevant terms. This is a known quality limitation; Member B's NLP implementation was reviewed without modifying its code during the Buddy Check.

Result: The unseen-lecture integration check succeeded. NLP output is populated, with keyword precision identified as an area for improvement.
## Conclusion

The conditional SNR gate is implemented and operational, and the 20-clip ASR benchmark completed successfully. However, none of the 20 clips triggered spectral denoising, indicating that the current SNR estimator may not adequately identify overlapping speech.

The isolated 80 Hz HPF evaluation across all five noisy English recordings showed slightly worse aggregate WER and CER with filtering. Therefore, HPF remains disabled in the main preprocessing pipeline.

The next focus is validating the SNR estimator and proceeding with the Week 3 reliability and human-in-the-loop implementation tasks.

## 32-Clip Raw vs Conditional Preprocessing Benchmark
**Date:** 2026-12-28

### Dataset
- Total recordings: 32
- Clean English: 22
- Noisy English: 5
- Clean Hindi: 5
- All 32 recordings had matching labels and successful evaluation status.

### Results

| Group | n | Raw WER | Conditional WER | WER change | Raw CER | Conditional CER | CER change |
|---|---:|---:|---:|---:|---:|---:|---:|
| English clean | 22 | 1.14% | 0.95% | -0.19 pp | 0.61% | 0.56% | -0.05 pp |
| English noisy | 5 | 2.37% | 2.03% | -0.34 pp | 1.95% | 1.79% | -0.16 pp |
| Hindi clean | 5 | 71.98% | 76.94% | +4.96 pp | 41.80% | 55.24% | +13.45 pp |
| Overall | 32 | 12.40% | 12.99% | +0.59 pp | 7.26% | 9.30% | +2.04 pp |

### Paired recording comparison
- Conditional WER improved: 5 recordings.
- Conditional WER worsened: 2 recordings.
- No WER change: 25 recordings.
- All 32 recordings matched between raw and conditional reports.

### Interpretation and tradeoffs
The conditional path produced small improvements for English clean and English noisy recordings, but degraded Hindi results. Overall WER and CER increased because of the Hindi regression.

The SNR gate threshold was 10 dB. All 32 recordings were above the threshold, so spectral denoising was skipped for every recording. This benchmark therefore evaluates the conditional preprocessing path, including its normalization and VAD behavior, and does not establish the effectiveness of spectral denoising.

The current recommendation is to retain the English results as evidence of a modest improvement, avoid applying the same preprocessing settings indiscriminately to Hindi, and preserve raw Hindi processing as the current fallback. Hindi-specific VAD/timing behavior remains a limitation for future investigation.

### Reproducibility
Raw evaluation:
`outputs/eval_raw_32.csv`

Conditional evaluation:
`outputs/eval_conditional_32.csv`

Conditional predictions were mapped to label filename stems in:
`outputs/conditional_denoised_32_eval/`

Evaluation status: 32/32 successful; 0 missing or failed predictions.
