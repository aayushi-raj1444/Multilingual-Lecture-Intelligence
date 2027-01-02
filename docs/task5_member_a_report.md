# Task 5 — Error Analysis Report (Member A)

## Dataset
- Total labelled samples: 32
- English: 27
- Hindi: 5
- All 32 samples evaluated using the same baseline predictions.

## Baseline results
- Mean WER: 12.15%
- Mean CER: 8.45%
- English mean WER: 1.16%
- Hindi mean WER: 71.48%

## Baseline error analysis
- Samples with recognition errors: 22
- Samples without transcript errors: 10
- Erroneous samples sent to HUMAN_REVIEW: 10
- Erroneous samples incorrectly AUTO_ACCEPTed: 12
- Baseline catch rate: 45.45%
- Baseline miss rate: 54.55%

## Main failure category: Recognition
Recognition was the dominant identified error category.
Examples:
- SPECT recognised as "inspect"
- sinc recognised as "sink"
- invariance recognised as "invariant"
- Technical terminology and Hindi speech recognition errors.

## Missed errors
Twelve erroneous samples initially passed the checks.
Their confidence scores were relatively high, demonstrating that
confidence was not being used effectively in review routing.

## Improvement implemented
Added a minimum segment confidence review threshold of 0.82
to both reliability-check routing paths:
- evaluate_lecture_output()
- CLI reliability-check processing

Segments below 0.82 are routed to needs_review.
Existing validation and terminology checks remain active.
No automatic transcript correction was introduced.

## Before/after evaluation

| Metric | Before | After |
|---|---:|---:|
| Total samples | 32 | 32 |
| Recognition-error samples | 22 | 22 |
| Errors caught | 10 | 15 |
| Errors missed | 12 | 7 |
| Clean samples | 10 | 10 |
| False alarms | 0 | 0 |
| Catch rate | 45.45% | 68.18% |

The updated checker caught five additional erroneous samples,
improving the sample-level catch rate by 22.73 percentage points.
No false alarms were observed in this evaluation.

Threshold selection was evaluated against the available 32 samples.
The 0.82 threshold was the best tested candidate without false alarms.
It should be validated on a larger independent dataset before production use.

## Other error categories
- Input quality: no additional attribution without supporting audio evidence.
- Preprocessing damage: not conclusively established.
- Template/mapping: not applicable to this transcript evaluation.
- Normalisation: not applicable to this transcript evaluation.
- False alarms: none observed in the updated 32-sample evaluation.

## Known limitations
- Seven erroneous samples remain undetected.
- Hindi recognition remains a known limitation; no further Hindi ASR tuning was attempted.
- Confidence is not a guarantee of transcription correctness.
- Evaluation is limited to the available 32 labelled samples.

## Artifacts
- outputs/task5_before_eval.csv
- outputs/task5_error_analysis.csv
- outputs/task5_before/
- outputs/task5_after/
- outputs/task5_threshold082/
- outputs/task5_threshold082_review_queue.json
