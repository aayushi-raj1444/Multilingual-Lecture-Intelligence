# Task 5 — Error Analysis Report (Member A)

## Dataset
- Total labelled samples: 32
- English: 27
- Hindi: 5
- All 32 samples evaluated using the same baseline pipeline.

## Baseline results
- Mean WER: 12.15%
- Mean CER: 8.45%
- English mean WER: 1.16%
- Hindi mean WER: 71.48%

## Error analysis
- Samples with recognition errors: 22
- Samples with no transcript error: 10
- Erroneous samples sent to HUMAN_REVIEW: 10
- Erroneous samples incorrectly AUTO_ACCEPTed: 12
- Sample-level catch rate: 45.45%
- Sample-level miss rate: 54.55%

## Main error category
Recognition was the dominant identified category.
Examples include:
- SPECT recognised as "inspect"
- sinc recognised as "sink"
- invariance recognised as "invariant"
- Technical terminology and Hindi speech recognition errors.

## Checks that missed errors
Twelve erroneous samples were automatically accepted despite incorrect
transcriptions. Their mean segment confidence was relatively high.
This indicates that confidence-based checks alone do not reliably detect
technical-term recognition errors.

## Other categories
- Input quality: no additional category assigned without supporting audio evidence.
- Preprocessing damage: not conclusively established.
- Template/mapping and normalisation: not applicable to the current transcript evaluation.
- False alarms: none confirmed by this baseline analysis.

## Improvement decision
No automatic transcript correction was introduced. Existing glossary terms
already include several of the incorrectly recognised technical terms.
Hindi ASR tuning was not continued. Recognition errors and missed
technical-term checks remain known limitations.

## Artifacts
- outputs/task5_before_eval.csv
- outputs/task5_error_analysis.csv
- outputs/task5_before/
