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
5. **High-pass filter:** The 80 Hz high-pass filter remains disabled in the main preprocessing pipeline. Its isolated A/B test must be evaluated separately before enabling it.

## 5. Next Steps

- Investigate why overlapped speech receives relatively high estimated SNR values.
- Validate the SNR estimator and threshold using representative clean and overlapped recordings. Do not lower the threshold merely to force denoising.
- Complete the isolated 80 Hz high-pass filter comparison before changing the main pipeline.
- Continue testing short segments, pure silence, clipped audio, invalid segment boundaries, and audio-slicer bounds.
- Preserve the Week 1 benchmark CSV files for reproducible comparisons.

## Conclusion

The conditional SNR gate is implemented and operational, and the 20-clip ASR benchmark completed successfully. However, none of the current clips triggered spectral denoising. The next DSP improvement should focus on validating the SNR estimator and independently evaluating the high-pass filter.
