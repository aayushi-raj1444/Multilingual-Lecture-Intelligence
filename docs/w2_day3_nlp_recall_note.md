# Week 2 Day 3 — NLP Keyword Recall & Hindi ECE Note

- **Updated Keyword Recall (glossary + `top_k=20` + normalized, 20 clips):** `136/194 (70.1%)` overall, up from `92/194 (47.4%)` baseline (`lecture_01` 13/13, `overlapped_lecture_01` 15/15).
- **English Clips (15 clips):** `135/175 (77.1%)` recall; remaining misses are mostly generic words (`input`, `output`, `system`, `signal`, `linear`, `causal`, `f(t)`) or a few single-term gaps (`electrode`, `spect`, `sinc`, `trade off`, `mr system`, `1d system`, `2d system`).
- **Hindi ECE Clips (`sample_1`–`sample_5`):** `1/19 (5.3%)` recall due to Devanagari-vs-English label script mismatch (labels are in Devanagari while the glossary outputs canonical English terms); flagged for Week 3/4 expansion.
