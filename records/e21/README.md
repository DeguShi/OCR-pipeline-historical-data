# E21 — the E20 system grid on the Livro de Atas (second book), everything frozen on book 1

Written before the run (2026-11-19).

**Question.** Does v6 (R1·P6) keep its lead over the best published recipe with our labels (R4·PA: TraPrInq
fine-tuned on the st_c1m lines + pyctcdecode/KenLM) on a book that no system saw, with every configuration frozen on
book 1? Until now the system comparison (E20, X02) exists only on book 1; on the Livro de Atas only v6 variants were
run (E19).

**Decision it changes.** Whether the ICDAR version can say that the system ordering repeats on a second book, or must
state the opposite as a limitation.

**Design.** `tools/run_e21.sh` (export / decode / report), `tools/e21_report.py`.
- Pages: the 20 E19 eval pages (3 6 7 9 14 15 16 18 21 23 28 33 35 37 38 43 45 47 48 50), drawn before any OCR.
  References: Gemini transcripts with line-end hyphens joined (E19).
- Images: the E19 run-2 book dir (crop v1, the book of the E19 numbers 22.50 / 21.14), not in git; its tarball
  sha256 is written by the job (`book_sha256.txt`).
- Recognizers R0–R5 with the E20 configs (v6 preprocessing). Decoders: P0; PA frozen in E20
  (`records/e20/select/frozen.json`); PA181 frozen in X02 (`records/x02/run_20261119/select/frozen_x02.json`,
  R1/R4/R5); P6 frozen in E20 (`records/e20/select/REC/p6/config.json`). Nothing is tuned on this book.
- Left out: PB (its kept classes come from book-1 tuning posteriors; never competitive in E20), PE and V0 (VLM GPU).
- Same character map, scoring, word-block bootstrap (block 10, 10k resamples, seed 42) and page tests as E20.
- Check, not a stopping rule: R1·P6 here should be close to E19's 22.50 (different code path: exported posteriors +
  P6 instead of `ocr_pipeline.run`; in E20 the same switch moved test10 from 3.41 to 3.49).

**Success criterion.** Report whatever the outcome: dWER of R1·P6 against R4·PA, R4·PA181, R4·P6, R5·PA, R5·PA181,
R1·PA, R1·PA181 and R0·P6 with block CI, page sign-flip p and page-bootstrap CI; plus the E20 decomposition.

**Cost estimate.** CPU only, free Colab account (0 units): 6 recognizers × 20 pages export, 21 decodes, ~1.5–2 h on
2 vCPU. Smoke test first (page 3, R1 and R4, P0/PA/P6) on the same VM type.

**Caveats known in advance.** Gemini reference, not a human GT. st_c1m, R4 and R5 were all trained on Gemini labels of
book 1, so absolute numbers are optimistic for every adapted recognizer, not only v6.

## 2026-11-20 — result

**Run.** Free Colab CPU VM (2 vCPU), code 4ae4422 (runner SHA checked on the VM), book tarball sha256 618bb007…
(re-packed with `COPYFILE_DISABLE=1`: the first tarball carried macOS `._*.jpg` files and the smoke test died in
page discovery). Smoke (page 3, R1/R4, P0/PA/P6) passed first; full job: export 2 h 13 min (R0 43 min, R1 31, R2 21,
R4 21, R3 9, R5 7), 21 decodes 1 h 44 min, report 30 s. Records: `run_20261120/` (report, scores, mapped lines, logs,
environments, tool SHAs); posteriors (41 MB) kept off git in `outputs/e21_colab/`.

**Check.** R1·P6 here is 22.50 WER / 7.26 CER, the same as E19's default run (22.50 / 7.26) through
`ocr_pipeline.run`: the exported-posterior path reproduces it on this book.

**Grid** (20 eval pages, Gemini reference, normalized corpus WER / CER):

| recognizer | P0 | PA | PA181 | P6 |
|---|---|---|---|---|
| R0 medium (published) | 52.65 / 14.14 | 30.34 / 9.80 | — | 25.96 / 8.58 |
| R1 st_c1m (ours) | 50.65 / 13.24 | 26.07 / 7.86 | 25.60 / 7.32 | **22.50 / 7.26** |
| R2 TraPrInq (published) | 78.94 / 33.92 | 65.61 / 31.48 | — | 60.40 / 28.78 |
| R3 McCATMuS (published) | 85.40 / 34.83 | 68.72 / 30.61 | — | 58.55 / 26.61 |
| R4 TraPrInq + our labels | 52.26 / 16.47 | 34.61 / 12.64 | 36.24 / 13.60 | 30.84 / 11.41 |
| R5 McCATMuS + our labels | 72.15 / 24.02 | 46.83 / 18.00 | 45.66 / 17.83 | 44.06 / 16.35 |

**Paired tests** (difference = first minus second; word-block bootstrap CI95, 10k, seed 42; page bootstrap CI95;
exact page sign-flip p, 2^20 sign patterns, so p < 0.0001 is printed as 0.0 in the JSON):

| pair | dWER | block CI95 | page CI95 | pages won/tied/lost |
|---|---|---|---|---|
| R1·P6 − R4·PA | −12.11 | [−13.97, −10.27] | [−14.72, −9.50] | 19/0/1 |
| R1·P6 − R4·PA181 | −13.74 | [−15.63, −11.89] | [−16.81, −10.81] | 19/0/1 |
| R1·P6 − R4·P6 | −8.34 | [−10.29, −6.40] | [−10.70, −5.95] | 19/0/1 |
| R1·P6 − R5·PA | −24.33 | [−26.56, −22.12] | [−27.48, −21.69] | 20/0/0 |
| R1·P6 − R5·PA181 | −23.16 | [−25.42, −20.92] | [−26.37, −20.53] | 20/0/0 |
| R1·P6 − R1·PA | −3.57 | [−4.77, −2.36] | [−4.65, −2.44] | 18/0/2 |
| R1·P6 − R1·PA181 | −3.10 | [−4.23, −1.99] | [−4.15, −2.03] | 17/1/2 |
| R1·P6 − R0·P6 | −3.46 | [−5.05, −1.86] | [−5.48, −1.10] | 16/0/4 (p 0.012) |
| R4·P6 − R4·PA (decoder, R4 fixed) | −3.77 | [−4.88, −2.65] | [−4.45, −3.09] | 19/1/0 |
| R1·PA − R4·PA (recognizer, PA fixed) | −8.53 | [−10.38, −6.73] | [−10.94, −6.22] | 18/0/2 |
| R1·P0 − R4·P0 (recognizer, greedy) | −1.61 | [−3.85, 0.61] | [−4.58, 1.56] | 13/0/7 (p 0.34) |

**What this shows.** On the second book the ordering of book 1 holds and the gaps are larger. R1·P6 errs 12.11
points less than R4·PA (book-1 test: 2.34) and 8.34 less than R4·P6 (book 1: 1.11, p 0.066 there); all page CIs
exclude zero. Both parts contribute: with R4 fixed, P6 errs 3.77 points less than PA (book 1: 1.24); with PA fixed,
R1 errs 8.53 less than R4. Read greedily the two adapted recognizers are not distinguishable here (−1.61, CI95 −3.85
to 0.61), where on book 1 R4 read better (+2.21 on test), so R1's advantage on this book shows up only once a
language-model decoder (PA) or P6 is applied. With the decoder fixed, R4 also errs more than the published medium
(PA: 34.61 vs 30.34; P6: 30.84 vs 25.96; these two pairs were not tested), which is consistent with TraPrInq's
fine-tuning on book-1 lines transferring less well to this clerk than the medium-based recognizers. The PA181
configuration frozen on book 1 scores 36.24 for R4 here, against 34.61 with PA's 92 configurations.

**Limits.** Gemini reference, not a human GT; all three adapted recognizers learned from Gemini labels of book 1, so
absolute numbers are optimistic for each of them. Twenty consecutive folios by one clerk; one second book.
