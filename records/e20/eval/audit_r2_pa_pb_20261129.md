# Audit, 2026-11-29: R2·PA and R2·PB have the same held-out corpus CER on both references

Flag (ICDAR draft log, 2026-11-28): in `grid.md`, r2_traprinq·pa and ·pb show the same held-out CER (30.33 official,
29.88 Gemini) although their texts and per-page CERs differ.

Check: `tools/audit_corpus_cer.py` (this commit's parent) recounts normalized character and word edits from the text
stored in each result.json, with its own normalization and rapidfuzz Levenshtein, not `ocr_pipeline.metrics`. Run on
the E22 Colab VM (code from `git archive` d576e05 for records/data; tool sha256 prefix cb83fa9dba535f39).

| decode | reference | char edits per page 7/10/12 | sum / ref chars | stored |
|---|---|---|---|---|
| PA | official | 409 / 276 / 452 | 1137 / 3749 = 30.3281% | identical |
| PB | official | 401 / 289 / 447 | 1137 / 3749 = 30.3281% | identical |
| PA | Gemini | 418 / 274 / 444 | 1136 / 3802 = 29.8790% | identical |
| PB | Gemini | 411 / 289 / 436 | 1136 / 3802 = 29.8790% | identical |

Every per-page count and the word counts (WER 62.36 / 73.86 official, 61.45 / 71.69 Gemini) match the stored files.
The page differences PB − PA (−8, +13, −5 official; −7, +15, −8 Gemini) sum to zero on both references, which are
strongly correlated. **Verdict: a coincidence, not a scoring bug; the S1 cells stand.** The text rules of R2's config
were applied at scoring (`rules: true`), as for every non-P6 decode in E20.
