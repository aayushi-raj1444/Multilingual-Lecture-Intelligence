# Week 2 Day 3 — NLP Keyword Recall & Hindi ECE Note

- **English Clips (15 clips, `small`):** `135/175 (77.1%)` recall (`lecture_01`: 13/13, `overlapped_lecture_01`: 15/15). Remaining misses are mostly generic words (`input`, `output`, `system`, `signal`, `linear`, `causal`, `f(t)`).
- **Hindi Clips (`sample_1`–`sample_5`):**
  - `small` + Devanagari labels: `1/19 (5.3%)` recall (script mismatch + ASR drift).
  - `medium` + canonical English `expected_keywords`: `9/21 (42.9%)` before glossary expansion (`sample_1`: 4/4); update with Step 2's score after adding missing ECE terms & Devanagari aliases.
- **Week 3/4 Expansion Note:** Keep Hindi (`sample_1`–`sample_5`) benchmarked separately with `--model medium --language hi --no-condition-prev` and expand with more Hindi/Hinglish ECE clips.
