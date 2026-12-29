# Week 4: 32-Sample Evaluation, Reliability Metrics & Threshold Calibration

## 1. Benchmark Summary (Baseline `--no-preprocess` vs. Preprocessed)
Evaluated via `src/eval/evaluate.py` against 32 UTF-8 ground-truth JSONs in `data/labels/` (`TOTAL FILES: 32 | FAILED/MISSING: 0`). Missing, failed, and corrupted predictions remain penalized at `100.00%` error (`test_evaluate_penalizes_missing_failed_and_corrupted_as_100_percent` PASSED).

| Category | n | Baseline (WER / CER) | Preprocessed (WER / CER) | Delta (WER / CER) |
| :--- | :---: | :---: | :---: | :---: |
| `en/clean` (`lecture_01`–`10`) | 10 | 0.44% / 0.23% | 1.14% / 0.68% | +0.70 pp / +0.45 pp |
| `en/clean` (`new_sample01`–`12`) | 12 | 0.36% / 0.32% | 0.74% / 0.47% | +0.38 pp / +0.15 pp |
| `en/clean` (all) | 22 | 0.40% / 0.28% | 0.92% / 0.57% | +0.53 pp / +0.29 pp |
| `en/noisy` (`overlapped_01`–`05`) | 5 | 2.21% / 2.08% | 3.08% / 2.37% | +0.87 pp / +0.29 pp |
| **English (`en` — all)** | **27** | **0.73% / 0.61%** | **1.32% / 0.90%** | **+0.59 pp / +0.29 pp** |
| **Hindi (`hi/clean`, `sample_1`–`5`)** | **5** | **62.84% / 32.57%** | **62.24% / 31.17%** | **-0.60 pp / -1.40 pp** |
| **Overall** | **32** | **10.44% / 5.61%** | **10.84% / 5.63%** | **+0.40 pp / +0.02 pp** |

*Key observation:* Preprocessing slightly improved Hindi overall (`sample_2` `-25.00 pp`, `sample_3` `-41.38 pp`, offset by regressions on `sample_1` and `sample_5`), while clean English regression was inflated by a false null on `lecture_01` segment 20 (`0.00% -> 2.94%`, dropping the spoken tail `"On the other hand, the nuclear imaging."`).

## 2. Reliability Engine Evaluation (`scikit-learn` 1.10.0, `outputs/w4_checked`)
`21/408` segments routed to `needs_review` (`suspected_term_error`: 19, `empty_transcript`: 2).

| WER Cutoff | Flag Rule (`min_flag_ratio`) | TP | FP | FN | TN | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `>= 15%` | `0.00` (any segment) | 5 | 7 | 0 | 20 | 0.417 | 1.000 | 0.588 |
| `>= 15%` | `0.20` (>=20% segments) | 5 | 0 | 0 | 27 | 1.000 | 1.000 | 1.000 |
| `>= 5%` | `0.00` (any segment) | 5 | 7 | 1 | 19 | 0.417 | 0.833 | 0.556 |

*Caveats:*
- **`ratio=0.20` `F1=1.000` is a length-imbalance caveat:** All 5 high-WER positives are short Hindi clips (`1–3` segments, flagged `33%–100%`), whereas the highest-flagged English clip is `lecture_09` (`6/35 = 17.1%`). It should not be read as a general production rate.
- **Overlapped-speech blind spot (`WER >= 5%`):** `overlapped_lecture_02` (`8.33%` WER) passed `0/15` flagged.

## 3. Calibration Findings & Targeted Fixes
- **Active `DEFAULT_THRESHOLDS` retained** (`min_snr_db=7.0`, `min_rms=0.01`, `max_clipping_ratio=0.01`, `min_avg_logprob=-1.0`, `max_no_speech_prob=0.6`, `max_compression_ratio_en=1.9`, `max_compression_ratio_hi=2.4`): zero spurious acoustic/uncertainty FPs across 27 English clips; `cr_hi=2.2` was rejected to avoid flagging valid Devanagari (~2.22).
- **Root cause of English FPs:** All 12 English terminology flags came from `'system theory' -> 'systems theory'` (7×), `'image domain' -> 'time domain'` (2×, valid term falsely fuzzy-matched at `86.96`), `'sync function' -> 'sinc function'` (1×, true catch at `92.31`), `'computer tomography' -> 'computed tomography'` (1×), and `'imaging processing' -> 'image processing'` (1×).
- **Hindi Devanagari skeleton note:** All `100.0` matches were accurate; both `80.0` matches (`'त्रास्पिटर' -> 'tracer'`, `'पुच्ट्र' -> 'spectrum'`) flagged genuinely corrupted clips with imprecise replacement terms. Low-score (`< 90`) Devanagari suggestions should be treated as review cues rather than direct substitutions.
- **Fixes queued/applied:** Add `"image domain"` (and `"system theory"` alias) to `data/glossary.json`; add `rescue_min_rms`/`rescue_min_logprob` guard in `src/reliability/confidence.py` to preserve loud trailing speech; preserve existing `null_reason` in `src/reliability/check.py` instead of overwriting with `empty_transcript`.

## 4. Glossary-Disabled Ablation & `avg_logprob` Sweep
With glossary matching disabled (`min_term_score > 100`) and defaults fixed (`nsp=0.6`, `cr_en=1.9`, `cr_hi=2.4`, `conf=off`), varying `min_avg_logprob` gave:

| `min_avg_logprob` | `ratio=0.0` (TP / FP / FN / TN) | `ratio=0.0` P / R / F1 | `ratio=0.2` (TP / FP / FN / TN) | `ratio=0.2` P / R / F1 |
| :---: | :---: | :---: | :---: | :---: |
| `-1.00` (active) | 0 / 2 / 5 / 25 | 0.000 / 0.000 / 0.000 | 0 / 0 / 5 / 27 | 0.000 / 0.000 / 0.000 |
| `-0.60` | 0 / 2 / 5 / 25 | 0.000 / 0.000 / 0.000 | 0 / 0 / 5 / 27 | 0.000 / 0.000 / 0.000 |
| `-0.50` | 3 / 2 / 2 / 25 | 0.600 / 0.600 / 0.600 | 3 / 0 / 2 / 27 | 1.000 / 0.600 / 0.750 |
| `-0.45` | 5 / 3 / 0 / 24 | 0.625 / 1.000 / 0.769 | 5 / 0 / 0 / 27 | 1.000 / 1.000 / 1.000 |

*(The `FP=2` at `lp=-1.00` / `-0.60` with `ratio=0.0` come from the pre-existing `seg[20]` false nulls on `lecture_01` and `overlapped_lecture_01`.)*

| Clip | Segs | `avg_logprob` Range | `no_speech_prob` Max | `compression_ratio` Max | `estimated_snr_db` Min |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `overlapped_lecture_02` (`en/noisy`, 8.33% WER) | 15 | `[-0.22, -0.06]` | `0.04` | `1.79` | `19.9` |
| `sample_1` (`hi/clean`) | 3 | `[-0.46, -0.46]` | `0.01` | `2.07` | `31.2` |
| `sample_2` (`hi/clean`) | 2 | `[-0.51, -0.51]` | `0.00` | `2.10` | `30.2` |
| `sample_3` (`hi/clean`) | 2 | `[-0.54, -0.54]` | `0.04` | `2.14` | `41.1` |
| `sample_4` (`hi/clean`) | 2 | `[-0.49, -0.49]` | `0.05` | `2.23` | `35.9` |
| `sample_5` (`hi/clean`) | 1 | `[-0.54, -0.54]` | `0.00` | `2.09` | `41.6` |

- **Why `min_avg_logprob = -1.0` stays active:**
  1. **Language confounding:** All 5 high-WER positives are Hindi and all 27 clean clips are English; without low-WER Hindi controls, `-0.45` risks acting as a Hindi detector rather than an error detector.
  2. **Model-size sensitivity:** On `outputs/medium/hi/sample_3.json`, `sample_3` still had `51.72%` WER at `avg_logprob = -0.3211`, which bypasses `-0.45`.
  3. **Tight clean-English margin:** Trailing speech like `lecture_01` `seg[20]` (`-0.4248`) sits only `0.0252` above `-0.45`.
- **Decision:** Keep `DEFAULT_THRESHOLDS` unchanged (`min_snr_db=7.0`, `min_rms=0.01`, `max_clipping_ratio=0.01`, `min_avg_logprob=-1.0`, `max_no_speech_prob=0.6`, `max_compression_ratio_en=1.9`, `max_compression_ratio_hi=2.4`). Domain glossary + phonetic-skeleton matching carries `5/5` Hindi detections without overfitting `avg_logprob` to 5 short clips; revisit `-0.50` as a soft warning only after adding low-WER Hindi clips.
