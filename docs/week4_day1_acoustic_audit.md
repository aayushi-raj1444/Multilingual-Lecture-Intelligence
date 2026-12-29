# Week 4 - Day 1: Acoustic Audit and DSP Benchmark

## 1. Dataset audit

- Total recordings: 32
- Clean recordings: 27
- Noise-added recordings: 5
- English recordings: 27
- Hindi recordings: 5
- Manifest path and duration validation: PASS
- Acoustic metric extraction: 32/32 successful

Acoustic metrics saved to:
`outputs/day1_acoustic_metrics.csv`

## 2. Acoustic quality-score implementation

The current provisional quality score uses:

- SNR component: 50%
- RMS component: 25%
- Clipping component: 25%

The score is normalised to a 0-100 range.

The preferred RMS range is 0.05-0.20.
Clipping ratios of 1% or higher receive zero clipping points.

## 3. Clean versus noise-added comparison

| Metric | Clean (27) | Noise-added (5) |
|---|---:|---:|
| Mean SNR | 29.91 dB | 26.98 dB |
| Mean RMS | 0.11867 | 0.11998 |
| Mean clipping ratio | 0.00015 | 0.00000 |
| Mean quality score | 95.67 | 94.83 |

The score distributions overlap substantially.
The current quality score is not validated as a classifier for noise conditions or overlapping speech. No simultaneous-speech clips were verified in this 32-recording dataset.

## 4. Language-specific WER analysis

| Metric | English (27) | Hindi (5) |
|---|---:|---:|
| Mean SNR | 27.31 dB | 41.02 dB |
| Mean quality score | 95.09 | 97.96 |
| Mean raw WER | 1.365% | 71.978% |
| Mean raw CER | 0.859% | 41.796% |

English-only Pearson correlations:

- SNR vs WER: 0.0595
- RMS vs WER: 0.2790
- Quality score vs WER: 0.0041

The combined-dataset SNR/WER correlation is confounded by
language-specific recognition performance.

High Hindi WER despite high acoustic quality indicates that
acoustic quality alone does not explain transcription errors.

## 5. English clean versus noise-added

| Metric | Clean English (22) | Noise-added English (5) |
|---|---:|---:|
| Mean SNR | 27.38 dB | 26.98 dB |
| Mean quality | 95.15 | 94.83 |
| Mean WER | 1.136% | 2.370% |
| Mean CER | 0.612% | 1.948% |

The noise-added subset has higher average WER and CER.
However, the subset contains only five recordings, so this is
preliminary evidence rather than a validated threshold.

## 6. Conditional denoising benchmark

Previously recorded 32-clip benchmark:

| Dataset group | Raw WER | Conditional WER | Raw CER | Conditional CER |
|---|---:|---:|---:|---:|
| English clean | 1.14% | 0.95% | 0.61% | 0.56% |
| English noisy | 2.37% | 2.03% | 1.95% | 1.79% |
| Hindi clean | 71.98% | 76.94% | 41.80% | 55.24% |
| Overall | 12.40% | 12.99% | 7.26% | 9.30% |

All 32 clips had estimated SNR above 10 dB.
Consequently, spectral denoising was skipped for all 32 clips.

This benchmark verifies the conditional path on the current dataset,
but does not demonstrate denoising efficacy on genuinely low-SNR audio.

Hindi performance regressed and requires separate investigation.

## 7. Decisions and limitations

1. Retain the current provisional quality-score formula.
2. Do not use the score as a WER predictor, noise classifier, or overlap detector.
3. Do not tune acoustic thresholds using mixed-language WER correlations.
4. Investigate Hindi ASR performance separately.
5. Add genuinely low-SNR test recordings before claiming denoising efficacy.
6. Add verified simultaneous-speech recordings before calibrating overlap-detection thresholds.
7. Preserve the existing DSP implementation until additional evidence supports changes.

## 8. Output artifacts

- `outputs/day1_acoustic_metrics.csv`
- `outputs/eval_raw_32.csv`
- `outputs/eval_conditional_32.csv`

## Conclusion

The 32-recording acoustic audit and manifest validation are complete.
The current quality-score implementation is operational but not validated
as a speech-recognition error predictor or noise-condition classifier.

The conditional benchmark shows no degradation in the English clean
subset, while highlighting Hindi regression and the need for genuine
low-SNR validation.
