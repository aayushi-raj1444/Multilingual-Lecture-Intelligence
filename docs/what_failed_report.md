# NEBULA — Honest "What Failed" Report (Week 4)

This report documents real failure modes observed across Week 1–4 benchmarking (`32` labelled clips: `27` English, `5` Hindi/Hinglish). All metrics below reflect unedited pipeline outputs rather than cherry-picked subsets.

---

## 1. High-Confidence Wrong Outputs (Single-Pass Blind Spots)

Whisper's internal probabilities (`avg_logprob`, `no_speech_prob`) and acoustic metrics (`estimated_snr_db`) are **not calibrated accuracy percentages**. Several genuine errors looked clean to single-pass heuristics:

* **Overlapped Speech Blind Spot (`overlapped_lecture_02`):**
  * **Observed WER:** `8.33%` (Week 4 preprocessed; `6.44%` in Week 1 raw baseline).
  * **Signals:** `avg_logprob` stayed in `[-0.22, -0.06]` and minimum `estimated_snr_db` was `19.9 dB`, passing `0/15` segments flagged.
  * **Why it failed:** Background speech overlap was loud and clear enough that neither the acoustic proxy nor Whisper's decoder registered uncertainty. Tightening single-pass thresholds (`min_avg_logprob=-0.45`) still misses this clip while creating false positives on clean English endings (e.g., `lecture_04` seg `[44]` at `-0.4824`).
* **Plausible Technical Term Corruptions (Confidence vs. Validation):**
  * Errors like `"frequency dome"` (for `"frequency domain"`), `"sync function"` (for `"sinc function"`, matched at `92.31`), and `"computer tomography"` (for `"computed tomography"`) can occur with high decoder probability. NEBULA separates `confidence_score` from `status` so terminology validation can still route these to `needs_review`.
* **Loud Trailing Speech Falsely Nulled (`lecture_01` & `overlapped_lecture_01`, seg `[20]`):**
  * Pre-fix, segment 20 (`"On the other hand, the nuclear imaging."`) was replaced with `null` because `no_speech_prob` hit `0.97–0.98` (> `0.60`), inflating `lecture_01` WER from `0.00%` to `2.94%` (~42% of the total `lecture_01–10` regression).
  * **Mitigation applied:** Added `rescue_min_rms=0.015` / `rescue_min_logprob=-0.7` in `src/reliability/confidence.py` to keep the text while still flagging `high_no_speech_prob`, dropping `lecture_01` to `0.37%` WER and `overlapped_lecture_01` to `0.73%` WER.

---

## 2. Hindi / Devanagari Script Drift, Hallucinations & Glossary Mismatch

Code-switched Hindi explanations containing English ECE terms (`sample_1`–`sample_5`) were the single largest error source:

* **Quantized `small` (`int8`) Instability:**
  * Week 1 baseline (`language=None`): **81.64% avg WER / 54.70% avg CER** (`sample_4` hit `100.00%` WER / `89.78%` CER with Hebrew `למ`, Hangul `습`, French `défin`, `ौlement`, and `` garbage).
  * Task/translation drift: `sample_3` flipped from transcription to English translation (`"then what impact do we have on that..."`) even without prompting.
* **Negative Result — Prompting & Hotwords Backfired on Quantized Models:**
  * `small` + `hotwords_only`: **104.67% WER / 99.62% CER** — triggered Urdu loops (`ژ ژ ژ`), danda/matra loops (`।।।।`, `ँँँँ`), and invented English phrases.
  * `small` + `prompt_plus_hotwords`: **108.14% WER / 92.39% CER**.
  * `medium` + `short_prompt`: **110.71% WER / 104.76% CER** — literal prompt echoes and Bengali loop `ব৷` on `sample_3`.
  * **Decision:** Disabled `initial_prompt` and `hotwords` by default; switched Hindi accuracy preset to `--model medium --language hi --no-condition-prev`, cutting Hindi WER to **51.50%** (probe) / **61.31%** (CLI).
* **UTF-8 Devanagari `compression_ratio` Artifact:**
  * Normal Devanagari clips scored `2.16–2.23` (vs. `1.47` on Latin-heavy `sample_4`) because Devanagari characters use 3 UTF-8 bytes with repeating leading patterns. Using an English cutoff (`1.9`) falsely flagged clean Hindi segments; fixed via script-aware `max_compression_ratio_hi=2.4`.
* **Glossary Script Mismatch & Low-Score Skeleton Cue Noise:**
  * Ground-truth `expected_keywords` in `sample_1–5` were written in Devanagari while `match_glossary()` emits canonical English terms, yielding `1/19 (5.3%)` exact recall on Week 2 `small` runs.
  * Devanagari phonetic-skeleton matches at score `80.0` (e.g., `'त्रास्पिटर' -> 'tracer'`, `'पुच्ट्र' -> 'spectrum'`) correctly flagged corrupted clips but suggested imprecise replacements; matches `< 90` must be treated as human-review cues rather than auto-substitutions.
* **Trailing Boundary Garble (`sample_2`):**
  * Minor FFmpeg decoding differences (`f32le` probe vs. `s16le / 32768.0` CLI) pushed borderline clip `sample_2` (`avg_logprob=-0.5567`) to emit 6 extra trailing tokens past `प्रोपगेट`, jumping WER from `60.71%` to `103.57%`.

---

## 3. Multi-Pass Conflict, DSP & Calibration Edge Cases

* **Uniform Spectral Denoising Trade-off:**
  * Running `noisereduce` (`prop_decrease=0.3`) uniformly lowered Hindi CER by `-8.12 pp` in Week 1, but slightly worsened overall WER (`21.39% -> 21.95%`, `+0.56 pp`) due to extra insertions on `sample_2/3` and mild smearing on clean/overlapped English.
  * On Week 4's 32-clip run, preprocessed vs. baseline moved overall WER from `10.44% -> 10.84%` (`+0.40 pp` before the `seg[20]` null rescue).
* **Overly Tight Moving-Average SNR Proxy:**
  * Clean English (`median 10.63 dB`) and noisy overlapped English (`median 10.54 dB`) overlapped almost completely under the 5-sample moving-average SNR estimator, limiting SNR-gated denoising separation (`SNR_DENOISING_THRESHOLD_DB=10.0` skipped denoising on high-SNR clips).
* **Glossary False-Positive Flagging (Pre-Fix):**
  * Before updating `data/glossary.json`, all 12 English terminology flags came from harmless phrasing or valid terms: `'system theory' -> 'systems theory'` (7×), `'image domain' -> 'time domain'` (2× at `86.96`), `'sync function' -> 'sinc function'` (1×), `'computer tomography' -> 'computed tomography'` (1×), and `'imaging processing' -> 'image processing'` (1×).
* **Stale Extracted JSON Cache in `check.py`:**
  * `src/reliability/check.py` reuses `extracted_information` saved inside input JSONs; updating `data/glossary.json` does not remove old false-positive flags unless `match_glossary()` is re-run on the existing JSONs or `pipeline.py` is re-invoked.
* **Calibration Length-Imbalance Caveat:**
  * At `min_flag_ratio=0.20`, `calibrate_thresholds.py` reported `F1=1.000` (`TP=5, FP=0, FN=0, TN=27`). This is an artifact of clip-length imbalance: all 5 high-WER positives are short Hindi clips (`1–3` segments, flagged `33%–100%`), whereas longer English clips dilute 1–6 flagged segments below `20%`. It should **not** be presented as a general production rate.
* **Unmeasured Language Scope (Gujarati):**
  * `faster-whisper` supports Gujarati, and the schema accommodates `'gu'`, but **v1 is only benchmarked on English (`27`) and Hindi (`5`)**. Gujarati recordings remain out of scope until labelled test clips are added.
