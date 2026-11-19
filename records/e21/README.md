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
