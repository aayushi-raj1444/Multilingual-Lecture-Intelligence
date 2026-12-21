# Layer 1: ASR Model & Prompting A/B Probe (Hindi Code-Switched Clips)

**Dataset:** 5 clean Hindi communication-systems clips (`data/raw/hi/sample_1`–`sample_5`) containing English ECE terms.

## 1. Controlled Comparison (`src.eval.evaluate.normalize_text`, `cpu`, `int8`, `vad_filter=True`, `beam_size=5`)
| Model | Flags / Config | Hindi Avg WER | Hindi Avg CER | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `small` | Day 4 baseline (`language=None`, `condition_on_previous_text=True`) | 81.64% | 54.70% | Script mismatch, `ौlement`/`ौữngs` garbage, dropped speech |
| `small` | Day 5 preprocessed (`language=None`, `noisereduce` `prop_decrease=0.3`) | 82.96% | 46.59% | Large gains on `sample_4`/`5`, insertions >100% on `sample_2`/`3` |
| `small` | Control (`task="transcribe"`, `language="hi"`, `condition_on_previous_text=False`) | 86.80% | 59.49% | Still looped/hallucinated (`Pepper S`, `मजब लेड`, `late jogar`); `sample_5` improved to 38.71% |
| `medium` | **Winner** (`task="transcribe"`, `language="hi"`, `condition_on_previous_text=False`) | **51.50%** | **30.60%** | **-35.30 pp WER / -28.89 pp CER vs. `small` with identical flags**; no foreign-script junk or English-sentence drift |
| `medium` | `short_prompt` (same flags + short English prompt) | 110.71% | 104.76% | Prompt echoes (`sample_1`, `4`, `5`), replacement char + gibberish (`sample_2`), Bengali loop (`sample_3`) |

## 2. Earlier `small` Prompt/Hotwords Probe (`scripts/asr_prompt_ab.py`)
*Note: running `python scripts/asr_prompt_ab.py` directly skipped `src.eval.evaluate.normalize_text` and left punctuation attached, inflating raw WER slightly vs. Section 1. Trends remain clear:*

| Config (`small`, `int8`, `language=None`) | Hindi Avg WER | Hindi Avg CER | Notes |
| :--- | :---: | :---: | :--- |
| `baseline` | 89.50% | 63.47% | Multilingual junk (`sample_4`); `sample_3` translated to English |
| `generic_prompt` | 93.05% | 74.75% | Helped `sample_4`/`5` Latin terms; CJK chars/errors on `sample_1`–`3` |
| `hotwords_only` | 104.67% | 99.62% | Severe hallucinations, Urdu `ژ` loops, translation drift |
| `prompt_plus_hotwords` | 108.14% | 92.39% | Danda (`।`) and matra (`ँ`) loops, invented text |

## 3. Isolated Effect: Model Size vs. Decoding Flags
- **Decoding flags alone (`small` Day 4 → `small` control):** `+5.16 pp` WER / `+4.79 pp` CER (not enough on its own; `small` still entered loops on `sample_3`).
- **Model size alone (`small` control → `medium` with identical flags):** **`-35.30 pp` WER / `-28.89 pp` CER**.
- **Remaining `medium` errors:** mild phonetic Devanagari spellings (`ट्रास्मिटर्स`, `इंटर्फरेंस`, `मौडिलेशिन`, `दिग्रेडेशन`, `वार्लेज चानल`) and Devanagari-vs-Latin script mismatch on `sample_4` (`"Binary phase shift keeng..."`, +2.69 pp CER vs. `small` despite -20.59 pp WER).

## 4. Decision
1. **Do NOT enable `initial_prompt` or `hotwords` by default** — prompting destabilized both `small` and `medium` on quantized CPU decoding.
2. Keep `task="transcribe"` explicit, add optional `--language`, `--model` (defaulting to `small` for fast English CPU runs and Week 1 reproducibility, with `medium` as the Hindi/accuracy preset), and `--no-condition-prev` in `src/asr/transcribe.py`.
3. Hand remaining phonetic typos and severe edge failures to Layer 2 (phonetic skeleton + RapidFuzz) and Layer 3 (Reliability Engine).
