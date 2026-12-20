# Day 5: Preprocessed Pipeline A/B Benchmark (Raw vs. Preprocessed)

**Pipeline:** `pipeline.py` (`--no-preprocess` A/B flag) connecting `src/audio/preprocess.py` (FFmpeg 16 kHz mono WAV, RMS loudness normalization, `noisereduce` `prop_decrease=0.3`, custom `SileroVAD` silence stripping, acoustic metrics) to `faster-whisper` (`small`, `cpu`, `int8`, `language=None`).  
**Dataset:** 20 clips (10 clean `en`, 5 noisy overlapped `en`, 5 clean `hi` with English ECE terms) scored against `data/labels/` via `src/eval/evaluate.py` (`TOTAL FILES: 20 | FAILED/MISSING: 0`).

## 1. Baseline vs. Preprocessed Summary (Negative Delta = Improvement)
| Category | Samples | Baseline Avg WER / CER | Preprocessed Avg WER / CER | Delta (WER / CER) |
| :--- | :---: | :---: | :---: | :---: |
| English (`en` — all) | 15 | 1.31% / 0.88% | 1.62% / 1.02% | +0.31 pp / +0.14 pp |
| Clean English (`en/clean`) | 10 | 1.15% / 0.54% | 1.37% / 0.65% | +0.22 pp / +0.11 pp |
| Noisy English (`en/noisy`) | 5 | 1.63% / 1.54% | 2.11% / 1.76% | +0.48 pp / +0.22 pp |
| Hindi (`hi/clean`) | 5 | 81.64% / 54.70% | 82.96% / 46.59% | +1.32 pp / **-8.12 pp** |
| Clean (all) | 15 | 27.98% / 18.60% | 28.57% / 15.96% | +0.59 pp / **-2.63 pp** |
| **Overall** | **20** | **21.39% / 14.33%** | **21.95% / 12.41%** | **+0.56 pp / -1.92 pp** |

## 2. Biggest Per-File WER Changes
| Clip ID | Category | Baseline WER | Preprocessed WER | Delta (pp) |
| :--- | :---: | :---: | :---: | :---: |
| `sample_4` | `hi/clean` | 100.00% | 52.94% | **-47.06 pp** |
| `sample_5` | `hi/clean` | 74.19% | 48.39% | **-25.80 pp** |
| `overlapped_lecture_01` | `en/noisy` | 0.73% | 0.00% | **-0.73 pp** |
| `lecture_06` | `en/clean` | 3.41% | 2.68% | **-0.73 pp** |
| `overlapped_lecture_02` | `en/noisy` | 6.44% | 6.06% | **-0.38 pp** |
| `overlapped_lecture_05` | `en/noisy` | 0.34% | 2.02% | +1.68 pp |
| `sample_1` | `hi/clean` | 51.61% | 58.06% | +6.45 pp |
| `sample_2` | `hi/clean` | 89.29% | 107.14% | +17.85 pp |
| `sample_3` | `hi/clean` | 93.10% | 148.28% | +55.18 pp |

## 3. Key A/B Observations
1. **Strong Character-Level Gains on Hindi, Offset by Insertions on Two Clips:** Overall CER improved by `-1.92 pp` (`-8.12 pp` on Hindi), with `sample_4` (`-47.06 pp`) and `sample_5` (`-25.80 pp`) showing major accuracy gains. However, WER exceeded `100%` on `sample_3` (`148.28%`) and `sample_2` (`107.14%`), indicating extra inserted/hallucinated tokens after silence concatenation and denoising—pushing overall WER up slightly (`+0.56 pp`).
2. **Spectral Denoising vs. Overlapped Speech:** English remained accurate overall (`1.62%` avg WER), with `overlapped_lecture_01` dropping to `0.00%` and `overlapped_lecture_02` improving slightly (`-0.38 pp`). Small regressions on `overlapped_lecture_03–05` (`+0.91` to `+1.68 pp`) confirm that spectral gating (`noisereduce`) targets stationary noise rather than overlapping speakers.
3. **Actionable Next Steps:** Keep `--no-preprocess` available for controlled A/B testing, inspect `sample_2` and `sample_3` preprocessed outputs for VAD concatenation or repetition triggers, and use Week 3 reliability rules (`avg_logprob`, `compression_ratio`, `acoustic_stats`) to flag high-insertion segments automatically.
