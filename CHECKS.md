# NEBULA Buddy Check - Member A

**Date:** 2026-12-28
**Checker:** Member A
**Checked member:** Member B
**Scope:** Reliability and transcription error handling

## Automated test results

| Test file | Result |
|---|---:|
| tests/test_confidence_conflicts.py | 4 passed |
| tests/test_conflicts.py | 6 passed |
| tests/test_reliability.py | 14 passed |
| **Combined targeted run** | **24 passed in 5.48s** |
| **Full repository test suite** | **83 passed in 7.66s** |

Full-suite command: `python -m pytest --ignore=nebulagenesis-integration -q`.
The extracted integration copy was excluded to avoid duplicate test-module collection.

## Manual and automated scenario checks

| Module | Input / scenario | Expected behavior | Verification evidence | Status |
|---|---|---|---|---|
| src/asr/transcribe.py | Deliberately corrupted WAV | Return error status without crashing | Manual run returned status=error with FFmpeg decoding error | PASS |
| src/reliability/confidence.py | Silent / unreadable segment | Enforce null text and provide a reason | Automated assertions in test_c_blank_or_unreadable_returns_null_and_reason and test_null_enforced_on_empty_silent_and_unreadable_segments | PASS |
| src/reliability/conflicts.py | Conflicting raw and preprocessed transcripts | Preserve both values and flag disagreement | Automated assertions in test_d_two_pass_disagreement_preserves_both_values and test_pass_conflict_preserves_both_values_and_evidence | PASS |
| src/reliability/check.py | Invalid metrics and high-confidence incorrect transcript | Validate schema and flag unreliable output | Automated assertions in test_schema_and_type_rules_reject_invalid_metrics and test_high_confidence_wrong_output_still_fails_validation | PASS |

## Quality-score alignment verification

`score_input_quality()` in `src/reliability/confidence.py` uses the same acoustic component formulas and weights as `calculate_acoustic_metrics()` in `src/audio/preprocess.py`, with the reliability result normalized to the range 0-1.

| Metric | Recorded verification result |
|---|---:|
| Preprocessing quality score (normalized) | 0.5000 |
| Reliability input-quality score | 0.5000 |
| Absolute difference | 0.0000 |

**Status:** PASS for the recorded verification input. This is a representative numerical check, not exhaustive proof across all possible inputs or missing-metric combinations.

## 32-clip benchmark

The 32-clip raw-versus-conditional preprocessing benchmark has been completed and documented in `docs/week2_dsp_report.md`.

- 32/32 recordings matched between raw and conditional evaluation.
- English clean and noisy groups showed small WER improvements.
- Hindi results regressed; raw Hindi processing remains the recommended fallback.
- All 32 recordings exceeded the 10 dB SNR gate, so spectral denoising was skipped for all recordings. The benchmark does not establish spectral denoising effectiveness.

## Summary

- The selected repository test suite passed all 96 tests (8.85 seconds).
- Corrupted WAV handling was manually verified.
- Silent-segment and transcript-conflict behavior were covered by automated tests.
- Acoustic quality scoring matched on the recorded verification input.
- The 32-clip benchmark and its limitations are documented.

## Final integration

- Review and commit the intended source, scripts, and documentation.
- Keep generated evaluation files, temporary test data, ZIP archives, and the extracted integration copy out of the commit.
- Push the verified commit to the shared main branch.

## Day 2 - Member A additional verification (2026-12-29)

### Automated tests

- Full selected test run: 96 passed in 8.85 seconds.
- Audio slicer tests: 10 passed, including long recordings, silence, stereo downmixing, and rejection of 3D audio.
- Audio storage tests: 10 passed, including empty segments, large segment collections, Unicode transcripts, invalid review status, and missing segment updates.
- DB evidence tests: 6 passed, including idempotent initialization, invalid pass source, Unicode evidence, and conflict filtering.
- Command used:
  `python -m pytest tests scripts -v --ignore=nebulagenesis-integration`
- The integration copy was retained. Explicit exclusion avoided duplicate pytest module collection.

### Raw dataset integrity

- `git diff --quiet HEAD -- data/raw data/noisy` passed.
- No untracked, non-ignored files were found under `data/raw/` or `data/noisy/`.
- No staged raw/noisy changes were reported.
- Verification confirms the current Git-tracked files match HEAD.

### Git ignore verification

- Temporary experiment artifacts under `temp/` are ignored.
- Database files (`*.db`, `*.sqlite`, `*.sqlite3`) are ignored.
- Generated benchmark files `eval_raw_32.csv`, `eval_conditional_32.csv`, and `conditional_preprocess_gate_32.csv` are ignored.
- Integration transfer ZIP and extracted integration directory are ignored.
- `.pytest_cache/` and generated JSON outputs are ignored.
- Existing tracked evaluation reports, including `outputs/day1_acoustic_metrics.csv`, remain tracked and are not hidden by the new rules.

### Remaining notes

- `data/manifest.csv.before_day1_path_fix` remains untracked and has been preserved.
- No raw audio files or generated reports were deleted.
- No production source code was changed as part of these additional tests.

## Day 2 - Member A additional verification (2026-12-30)

### Automated tests

- Full selected test suite: **108 passed in 8.57 seconds**.
- Audio slicer tests: **18 passed**, including non-finite timestamps and NaN/Inf audio samples.
- DB evidence tests: **9 passed**, including corrupted database handling, missing segment evidence, and malformed evidence JSON.
- Command used:
  `.\.venv\Scripts\python.exe -m pytest tests scripts -v --ignore=nebulagenesis-integration`
- The extracted integration copy was excluded to avoid duplicate pytest module collection.
- No test failures were reported.

### Acoustic failure-mode documentation

- Updated `docs/day4_baseline_report.md`.
- Documented overlapping voices, heavy non-stationary noise, and soft-consonant muffling.
- Distinguished observed transcription errors from general engineering risks requiring further validation.
- Preserved the existing benchmark results and key takeaways.

### Raw dataset integrity

- `git diff --quiet HEAD -- data/raw data/noisy` passed.
- `git status --short -- data/raw data/noisy` returned no changes.
- Current tracked dataset files match HEAD.
- A current SHA256 snapshot was saved outside the repository at:
  `$env:TEMP\nebula_dataset_hashes_day2.txt`
- This snapshot records current hashes; no earlier SHA256 baseline was available for historical comparison.

### Git ignore verification

- `git check-ignore -v` successfully matched all six test paths:
  - `temp/day2_probe.tmp`
  - `temp/audio_slices/day2_probe.wav`
  - `data/nebula.db`
  - `data/nebula.sqlite`
  - `outputs/day2_probe.json`
  - `outputs/eval_raw_32.csv`
- Actual artifact inspection with `git status --short --ignored temp data outputs` confirmed that temporary files, databases, and generated outputs are ignored.
- `data/manifest.csv.before_day1_path_fix` remains untracked and has been preserved.
- No ignored artifacts were deleted.

### Remaining notes

- Slicer implementation and its edge-case tests were updated during this verification.
- DB evidence edge-case tests were added.
- The existing backup files remain preserved.
- No commit or push was performed as part of this verification.

