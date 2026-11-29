# E22 — Does swapping only the dictionary make the pipeline read Spanish?

Written before the run (2026-11-28).

**Question.** The pipeline's language-specific resources are the period lexicon and the word-trigram model ("the
dictionary"); the recognizers and P6's parameters were chosen on one Portuguese book. On historical Spanish
handwriting, with every recognizer and every P6 parameter frozen as on the Portuguese book, how much does replacing the
Portuguese dictionary by a Spanish one built by the same rule lower WER/CER, and how good is the result in absolute
terms? A request of the project's advisor: does the method work for other languages by changing the dictionary alone?

**Decision it changes.** If the swap alone gives a usable first pass (below), the paper and the repo can claim
language portability by resource swap, with numbers. If not, the next step is to adapt the recognizer (stage B:
fine-tune on the Spanish training lines) and the claim becomes "dictionary + recognizer adaptation".

**Data.** CATMuS Modern (Hugging Face `CATMuS/modern`, CC BY 4.0), Spanish handwritten lines only, official splits.
`validation` is the tuning split (used for one input-format choice, below), `test` is the evaluation split; the
`train` split is used only as text for one dictionary variant, never as images. Lines are grouped into pseudo-pages of
at most 25 consecutive lines of one document (`tools/e22_prepare_catmus.py`), so the existing scorer and the
word-block bootstrap apply unchanged. Every line image is one text line: no segmentation.

**Recognizers (all frozen).** R0, the published PP-OCRv6 medium (multilingual); R1, st_c1m (medium adapted to the
Portuguese book with Gemini labels); R3, McCATMuS (multilingual historical, 16th–21st c.). Caveat: McCATMuS was trained
on CATMuS data, so on this test split it is close to in-domain (the split itself is held out).

**Dictionaries.** Built with `tools/build_period_lexicon.py`, the same rule as the Portuguese one: Project Gutenberg,
language `es`, at least one author born 1790–1875 and alive after 1850, min count 2.
- `pt`: the Portuguese dictionary of v6 (lexicon `pt_hist_legal_w1`, LM `pt_hist_legal_w4_livro78`), as a control.
- `es`: lexicon and LM from the Spanish Gutenberg books only (`es_hist_gutenberg_w1`).
- `est`: the same lexicon, LM with the CATMuS Spanish **train** transcriptions added at weight 8, the analogue of the 78
  transcribed training pages in the Portuguese LM (`es_hist_gutenberg_catmus8`). No validation or test text.

**Decoders.** P0 (greedy) and P6 with each dictionary. P6's configuration per recognizer is the one frozen on the
Portuguese book: `configs/final_v6.json` for R1, `records/e20/select/{r0_medium,r3_mccatmus}/p6/config.json` for R0
and R3 (their accepted variants included, e.g. accent folding). `configs/e22/<rec>_<dict>.json` differ from those only
in `period_lexicon`, `context_lm` and the three Portuguese text rules (conventions, ordinals, dehyphenation), which are
off for every E22 run, P0 included. No character map is applied (E20's map restricts output to the Portuguese label
alphabet).

**Input format (the only choice made on Spanish data).** Each line image is given to the recognizer as one box
(`bbox`) or as a straight baseline at 0.75 of the height (`baseline`). Chosen per recognizer by P0 CER on the
validation split, before any test line is decoded; recorded in `line_type.json`.

**Metrics and tests.** Normalized WER/CER (`tools/score_lines.py`; NFC, lowercase, punctuation to space; long s and
other special letters are not folded). Paired word-block bootstrap (`tools/block_bootstrap.py`, blocks of 10
reference words, 10,000 resamples) for: P6-es − P0, P6-es − P6-pt and P6-est − P6-es per recognizer, and between
recognizers at P6-est.

**Reading (written now).** The swap "helps" for a recognizer if P6-es − P0 has a CI95 below zero and P6-es − P6-pt
too. It gives a "usable first pass" if the best recognizer with a Spanish dictionary reaches test CER ≤ 10%, about the
unadapted recognizer's level on the Portuguese test pages (R0·P6: CER 8.88%). Report whatever the outcome; the CER
threshold is a reading aid, not a claim.

**Cost estimate.** One free-Colab session (T4 or CPU): setup ~10 min, data ~10 min, Gutenberg download ~15–30 min,
export ~10 min, decoding ~1 h on 2 cores. Smoke first: 1 validation pseudo-page, R0, P0 and P6-pt.

**Where outputs go.** Logs, scores, lines, manifests: here (`records/e22/run_YYYYMMDD/`). Spanish lexicon/LM files: the
HF model repo under `e22/` (with sha256 in `setup_pipeline.py`), not git. Posteriors: kept in the run's output dir on
Drive if large.
