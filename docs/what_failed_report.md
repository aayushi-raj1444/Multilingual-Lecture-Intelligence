# NEBULA — "What Failed" Report (1-Page Summary)

## Failure 1: Hindi Technical Lecture Recognition (Script & Phonetic Drift)
- **What we tried:** Ran `faster-whisper` (`small`, `cpu`, `int8`, auto language detection) on 5 clean Hindi ECE lecture clips (`sample_1`–`sample_5`).
- **Expected:** Accurate Devanagari/English transcript (<15% WER) matching English baselines (1.31% avg WER across 15 English clips).
- **Actual (with numbers):** Hindi averaged **81.64% WER / 54.70% CER** (`sample_1`: 51.61%, `sample_2`: 89.29%, `sample_3`: 93.10%, `sample_4`: 100.00%, `sample_5`: 74.19%), pulling the overall clean average up to **27.98% WER**.
- **Why it failed:** Code-switched English ECE terms inside Hindi speech (`transmitter`, `receiver`, `modulation`, `Gaussian channel`) were phonetically distorted in Devanagari (e.g., `ट्रास्मिटर्स`, `मौडिलेशिन`, `गौषिन`, `चानल`).
- **What changed:** Added Devanagari phonetic aliases and RapidFuzz matching in `src/nlp/extract.py` and expanded `data/glossary.json` (lifting keyword recall to **70.1%**), plus flagged suspected term errors into `HUMAN_REVIEW`.

## Failure 2: High-Confidence Misrecognitions Bypassing Model Score
- **What we tried:** Used Whisper's segment probability outputs (`avg_logprob`, `no_speech_prob`) as the primary acceptance signal.
- **Expected:** Wrong technical phrases (e.g., `"frequency dome"` instead of `"frequency domain"`) would receive low confidence scores and auto-flag.
- **Actual (with numbers):** Confident wrong outputs still scored in the HIGH band (`>= 0.75`), while passing through naive confidence checks undetected.
- **Why it failed:** Whisper's log-probabilities are not calibrated probabilities of correctness; acoustically fluent errors look "confident" to the model.
- **What changed:** Decoupled **confidence** from **validation status** in `src/reliability/check.py` and `app/streamlit_app.py`, adding glossary/conflict checks (`detect_all_conflicts`) and routing any rule failure, conflict, or null field straight to `HUMAN_REVIEW` in `pipeline.py`.

## Failure 3: Preprocessing / Overlapped Speech Outlier (`overlapped_lecture_02`)
- **What we tried:** Ran baseline + preprocessing pipeline across 5 noisy overlapped English clips (`overlapped_lecture_01`–`overlapped_lecture_05`).
- **Expected:** Uniformly low WER (<2%) across all English overlapped clips.
- **Actual (with numbers):** Most overlapped clips scored near 0–0.73% WER, but `overlapped_lecture_02` spiked to **6.44% WER / 6.24% CER** (vs. **1.63% avg WER** for noisy overall).
- **Why it failed:** Simultaneous overlapping speech caused dropped/merged words during single-channel ASR decoding.
- **What changed:** Added multi-pass raw-vs-preprocessed conflict detection (`--compare-raw` in `pipeline.py`) so disagreements between passes are preserved side-by-side with evidence in the Streamlit Review Queue.

## Unsolved Problem
- **True Multi-Speaker Separation on Overlapped Audio:** Current preprocessing (80 Hz HPF + SNR-gated denoising) cannot separate two simultaneous speakers in a single-channel recording. Segments with heavy crosstalk still require `HUMAN_REVIEW` rather than automatic separation.
