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

## Amendment, 2026-11-29 (before any Spanish line was decoded; the first smoke failed at data download)

**What the data actually is** (dataset card plus viewer checks, revision `a23ea51`): CATMuS Modern holds **one** Spanish
document, `nobs_Araucania` (Proyecto Ocupación Araucanía, UChile; letters, Chile, 1859–1877), 3,230 lines, all in the
Hub's main `train` split. The main `validation`/`test` splits hold no Spanish. The dataset's `gen_split` column (a
90/5/5 split of lines within each manuscript) gives Spanish train 2,924 / dev 153 / test 153. 65 rows are printed
archive numbers. Changes:
- Splits come from `gen_split`: **dev** is the tuning split (the input-format choice only), **test** the evaluation
  split; printed rows are dropped (`writing_type = handwritten`), leaving about 3,165 lines. dev/test lines are spread
  through the document, so a pseudo-page groups up to 25 lines in dataset order, not consecutive lines.
- **Second evaluation set, `train`.** With R0 and R1 frozen, P6 frozen and the dictionaries `pt`/`es` built from no
  CATMuS text, the gen_split train lines are untouched by every choice too. They are evaluated for R0 and R1 with P0,
  P6-pt and P6-es (about 2,860 lines against about 150 in test), with the same contrasts. `est` is not run on them (its
  LM contains them), nor R3 (below). The "helps" reading applies to each set; if test and train disagree, both are
  reported.
- **R3 is possibly trained on these lines.** McCATMuS was trained on CATMuS data; the Hub's train split contains every
  Spanish line, dev and test included, and the model card does not state which split it used. R3 rows are reported
  as an in-domain reference, not as transfer, and the R3-vs-R0/R1 contrasts are dropped from the reading.
- **Transcription conventions.** Lines are stored in NFD; references are NFC-normalized (canonical equivalence, no
  letter changes). The transcriptions mark superscripts with `^` (Comand^a, 383×), abbreviations with `~` (17×),
  supplied text with `[ ]` (38 pairs) and corrections with `⟦ ⟧` (15 pairs). The normalized metric turns these into
  spaces (Comand^a → "comand a"). **Primary** scores use the references as given (NFC). A **secondary** "visible"
  reference deletes the characters `^ ~ [ ] ⟦ ⟧` (content kept, Comand^a → comanda) and is applied identically to every
  system; pairs are run on the primary only. The `est` LM is built from the visible train text, because the
  recognizers output letters, not markup.
- Cost estimate revised: decoding the train set (~115 pseudo-pages × 4 P6 runs) adds ~1–1.5 h on 2 cores.

## Amendment 2, 2026-11-29: a second language, French (E22-fr), written before any French line is read

**Why.** The Spanish set is one document split by lines: one hand, R3 possibly trained on it, and an `est` LM that
contains neighbouring lines. CATMuS Modern also holds 19th-century French handwriting split **by document**. The Hub's
`dev` and `test` folders hold documents absent from `train` (shards `L<fra>.C<18>.T<handwritten>`, i.e. not_before in
the 1800s): dev = Montréal BAnQ P1_S3_SS1_P19, BnF GE_EE_7706 (1), BnF NAF 12303 (1); test = BnF NAF 18192, BnF NAF
24228, Smithsonian MSS 001705 B. This tests the dictionary swap on unseen documents and several hands. If McCATMuS was
trained on the Hub train split, R3 has not seen these documents either; the card does not say, so R3 is reported but
the reading rests on R0 and R1.

**Same protocol as Spanish**, with these differences:
- Splits: Hub `dev` (tuning: the input-format choice only) and Hub `test` (evaluation); no line-level split.
- Dictionaries: `pt` (control), `fr` (Gutenberg `fr`, authors born 1790–1875 and alive after 1850, min count 2), and
  `frt` (same lexicon; LM + the visible text of the Hub-train French 1800s handwritten documents at weight 8). If more
  than 400 books match the rule, 400 are drawn uniformly with seed 0 (Gutenberg's French list is several times
  Spanish's, and trigram counting must fit a free VM); the number matched and drawn is recorded.
- Contrasts and reading as for Spanish (P6-fr − P0, P6-fr − P6-pt, P6-frt − P6-fr per recognizer; R1 vs R0 at P6-frt).
- Run after the Spanish full run, on the same free VM type; cost ~1–2 h.

## Note, 2026-11-29 (before any decoding): Gutenberg outage, stages, one added contrast
- www.gutenberg.org is down for maintenance, and its PGLAF mirror serves about 6–20 KB/s. The dictionaries are built
  from the mirror's files (`--mirror`; the catalog and every book are hashed in the manifests) once they are
  downloaded. In the meantime the runs go in stages: stage `pt` (data, input-format choice, export, P0 and P6-pt),
  then stage `es` (dictionaries, P6-es/est, scoring, pairs). The stages change only the order, not the protocol.
- Added as descriptive (no reading rests on it): P6-pt − P0 per recognizer, i.e. whether the Portuguese dictionary
  harms or helps on Spanish.
- Input format (2026-11-29, smoke, one dev line, no score seen): with `bbox` lines, kraken 6's `BBoxOCRRecord.logits` is
  a list of per-character tuples, not the CTC matrix P6 needs; `baseline` lines give the full matrix (same greedy text
  on that line). The bbox option is dropped and every recognizer reads `baseline` lines (0.75 of the height); the
  `choose` part remains as a P0 check on dev.
- Descriptive (no reading rests on it): the report also gives the share of visible-reference word tokens found in each
  dictionary's lexicon, per split.

## Amendment 3, 2026-11-29: the recognizers have probably seen the Spanish document (found before the full run)
The smoke run's R0 output reproduces CATMuS markup (`Bat^n 7^o`), which a recognizer only writes if trained on such
transcriptions. R0's Zenodo record (21788410, PP-OCRv6 medium, Kiessling, Aug 2026) lists **"HTR - Araucania manuscript
XIX"** (github.com/Proyecto-Ocupacion-Araucania-UChile/HTR_Araucania_XIX, the source of CATMuS's Spanish document)
among its Spanish training data; its own test split is a random 5% of lines "without separating documents". R1 is
fine-tuned from R0. McCATMuS is trained on the McCATMuS dataset, built on CATMuS, split not stated. So **all three
recognizers have probably been trained on this hand and on most of these lines.** Consequences, fixed now:
- The Spanish arm is reported as a **seen-hand condition**: given a recognizer that probably knows the hand, does
  swapping the dictionary help? The within-recognizer contrasts (P6-es − P0, P6-es − P6-pt, P6-est − P6-es) keep
  their reading; absolute levels and the "usable first pass" threshold are not read as transfer to unseen Spanish.
- R0's training table also lists FONDUE-FR-MSS-19 and other French 19th-c. sets, and "ohg" (Oficio de Hipotecas de
  Girona, the planned second Spanish set). Before the French arm runs, each of its six documents is traced to its
  source dataset and checked against R0's list; a document found there is reported as seen.
- A clean Spanish test needs 19th-c. Spanish handwriting absent from R0's (and McCATMuS's) training data: searched
  next; candidates must be traced the same way.
- Full stage `pt` launched 2026-11-29 (code c211ac6, free T4, 2 vCPU). Estimate from the smoke: P6 ~28–39 s per
  25-line page, about 270 P6 page-runs over 2 processes, so ~1.5–2 h with export and scoring; peak RSS seen 2.3 GB
  (data) and 0.7 GB (decode).
- Book texts (2026-11-29, before any dictionary was built): the PGLAF mirror is too slow for the books, so the books
  the catalog rule selects are read from the Hugging Face dump `manu/project_gutenberg` (revision recorded; one parquet
  per language) by `tools/fill_gutenberg_cache.py` (the builder's own selection code), and the builder then runs
  `--offline` on that cache. The catalog itself comes from the mirror (sha256 in the manifests). Books absent from the
  dump are skipped and listed (`hf_fill_<lang>.json`); the rule, the cap and the counting are unchanged.
  The dump's ids are "<number>-<encoding>" (old `pgNNNN-8.txt` / `-0.txt` files, with the Gutenberg header and footer,
  which the builder strips); duplicate rows are identical. Its texts are older file versions than the live site's, a
  small difference recorded here rather than corrected.
- Catalog for both arms (2026-11-29, from the PGLAF mirror in 8 byte ranges): 21,290,329 bytes, sha256
  8c06ec1c46751dc184b640b8a8ed5842c873ae3b621d575f8e76837f12f33eb6, 79,769 rows, none malformed. The unchanged rule
  (authors born 1790–1875, alive after 1850) matches 631 Spanish and 2,923 French books (cap 400, seed 0). Dump
  revision: 164853d214065df26a630ee1ab91a0c39e461caf.

## Amendment 4, 2026-11-29: which conditions are unseen (provenance traced before any French or GERMANA line is decoded)
Source: vault note `sources/e22_data_provenance.md` (R0's full training table read from Zenodo 21788410; CATMuS
`project` column; McCATMuS release notes). Statuses: **seen** = the document or its source dataset is in the model's
training data; **not listed** = absent from the published list, but R0 also trains on private datasets and names
"CATMuS" in prose without a split, so not listed is not proof of unseen.

| set | R0 / R1 | R3 McCATMuS |
|---|---|---|
| Spanish CATMuS (Araucanía), all splits | seen (listed) | probably seen (CATMuS source; split not stated) |
| French dev: BAnQ P1 S3 SS1 P19, BnF GE EE 7706 (1) (CREMMA-MSS-19) | not listed | seen (released model trained on train + validation) |
| French dev: BnF NAF 12303 (1) (HTRomance Modern) | seen (listed) | seen |
| French test: BnF NAF 18192, NAF 24228 (CREMMA-MSS-19), Smithsonian MSS 001705 B (CREMMA-MSS-18) | not listed | unseen (test split left out of training) |
| GERMANA (1891, Spanish, one hand) | not listed | not listed |

Consequences for the reading:
- The French **test** documents are the primary French condition; French dev is reported as a seen condition (it
  selects nothing: the line format is fixed to baseline).
- **Stage A2, GERMANA**, is added as the cleanest Spanish condition, if its COPYING terms allow research use (read
  before any use; the archive is public, no registration). It is the closest public set to our book: one hand, a
  bound 1891 volume (764 pages, ~21K lines, mostly Spanish with notes and appended documents in Catalan, French and
  Latin, all kept and scored as they are). Plan, fixed now: every 10th page (pages 10, 20, …; about 2,000 lines),
  R0 and R1 × P0 / P6-pt / P6-es / P6-est, scored and tested as above (blocks within real pages). R3 is dropped there
  for cost. Same reading: the swap helps if P6-es − P0 and P6-es − P6-pt have CI95 below zero; CER ≤ 10% is the
  reading aid. Cost: ~2–3 h of the free T4 VM's 2 CPUs, after the Spanish and before the French full run.
- Not pursued: CODEA+ (no bulk download, page-level, CC BY-NC-ND forbids derived line GT); the Tenerife AGI dossier
  (images not distributed, before 1830).
- GERMANA terms read 2026-11-29: COPYING is Creative Commons Attribution-NonCommercial 3.0; evaluation only, nothing
  redistributed (line crops stay on the VM and in the git-ignored output dirs). Archive sha256 da23b332…bf49
  (1,140,676,462 bytes). Format: 1000×1700 gray GIMP xcf pages; path "Lines N" holds one straight baseline per line,
  with parasites "Transcription Line k" and "Language Line k". `tools/e22_prepare_germana.py` crops the band
  0.8 / 0.27 baseline pitches above / below each baseline (baseline at 0.75 of the height), straightened per column.
  Checked by eye on page 15 (outside the sample; 23 lines, identical to the plain-text transcription); no
  parameter is tuned on scores.
- Added before any Spanish-dictionary decode (2026-11-29), description only: per recognizer and dictionary, the reference
  words P6 fixes and breaks against that recognizer's P0 (`tools/correction_analysis.py`, in the `pairs` part;
  `report/corrections.json`). It says which way a dictionary moves words, not whether a contrast is significant.

## Results, stage pt (Spanish CATMuS, P0 and P6-pt), 2026-11-29

Run: code `5659151`, free Colab T4 VM (2 vCPU), job "full data choose export decode score pairs" with stage `pt pt`.
Record: `run_20261129_spa_pt/` (scores, lines, pairs, report, logs, tool sha256). Cost about 2.15 h of the VM:
data 201 s, choose 74 s, export 645 s, decode 6,821 s (R0 train alone 6,025 s on one core), score and pairs 6 s;
peak RSS 2.1 GB (data). Line format chosen on dev P0 CER: baseline for all three (the only option, note 3).

This is the **seen-hand condition** (amendment 3): within-recognizer contrasts keep their meaning, absolute levels are
not transfer. Normalized WER / CER (%), references as given; `report/report.md` has dev and the visible references.

| split | recognizer | P0 | P6-pt | P6-pt − P0 ΔWER [CI95] | pages won/tied/lost |
|---|---|---|---|---|---|
| test (152 lines) | R0 medium | 27.56 / 6.78 | 46.18 / 14.08 | +18.62 [15.39, 21.83] | 0/0/7 |
| test | R1 st_c1m | 50.05 / 15.29 | 49.40 / 16.00 | −0.65 [−3.33, 1.94] | 3/1/3 |
| test | R3 McCATMuS | 69.68 / 25.41 | 68.76 / 28.30 | −0.92 [−3.59, 1.74] | 5/0/2 |
| train (2,864 lines) | R0 medium | 26.27 / 6.59 | 46.63 / 14.38 | +20.36 [19.65, 21.08] | 0/0/115 |
| train | R1 st_c1m | 49.77 / 15.42 | 50.91 / 17.16 | +1.14 [0.49, 1.79] | 38/5/72 |

What this shows:
- The Portuguese dictionary makes R0 much worse on Spanish, on every page of every split. For R1 and R3 on test,
  P6-pt and P0 are not distinguishable. On the larger train set, R1 is worse with P6-pt by about one WER point.
  CER rises with P6-pt for all three recognizers, R1 and R3 included.
- R1 (R0 fine-tuned on the Portuguese book) reads this document 22–24 WER points worse than R0 at P0, on test
  and on train (point estimates; no paired test was planned for this contrast). Adapting to one Portuguese hand costs
  on a hand that R0 has probably seen.
- R3 is far worse than R0 (CER 25.4 vs 6.8 on test), although it is built on CATMuS. Its errors are misread
  letters (e.g. "Mauricis Barbores" for R0's "Mauricio Barbora-"), not markup or format. R3 also trails R0 by far on
  the Portuguese book (E20 tuning pages, P0 WER 91.70 vs 58.18), so the gap is not specific to this document. No
  input check is planned.
- The Portuguese lexicon covers 81.6% of the visible reference tokens (test). Hypothesis for the R0 loss: R0's P6
  configuration replaces aggressively (it was chosen where R0 makes many errors), so correct Spanish words outside
  the lexicon are pulled to Portuguese neighbours. Stage es and the fixed/broken description test this directly.
- The reading criterion (P6-es − P0 and P6-es − P6-pt) needs stage es; nothing about "helps" can be read yet.

## Note, 2026-11-29 (stage es smoke; before any Spanish-dictionary number is read)

- Book texts: the HF dump (`manu/project_gutenberg`, rev 164853d2) holds 499 of the 631 books the catalog rule
  selects for `es`; the other 132 are absent from its Spanish shard. The `es` dictionaries are built from those 499
  (`fill_es.log`, `hf_fill_es.json`). The gap comes from the dump, not from any choice of ours, and no book was
  added from elsewhere. All 499 texts carry the Gutenberg start/end markers, which the builder strips. Lexicon
  214,937 words from 34.5 M tokens. Some English stays inside the book bodies ("the" 11,283; "gutenberg" 514, about
  one per book, from "Produced by" lines), the same artefact as in any dictionary this builder makes.
- Run order changed: GERMANA (smoke, then full) runs before the full CATMuS stage es. GERMANA is the unseen-hand
  condition, so it answers the question; CATMuS is the seen-hand condition and costs about 3.4 h of the free VM.
  Nothing else in the plan changes.

## Spanish dictionaries built (stage es smoke, 2026-11-29; code b611a0b)

Record: `smoke_20261129_es/` (fill and build logs, manifests with per-book sha256, smoke report). Dictionary part
118 s, peak RSS 1.9 GB.
- `es` lexicon `es_hist_gutenberg_w1.txt` sha256 17ead0e4…8d12: 214,937 words, 34,494,762 tokens, 499 books
  (`hf_fill_es.json`: 631 selected, 499 written, 132 missing from the dump). LM `es_hist_gutenberg_w1.ngrams.npz`
  sha256 b3767a1a…2246 (2,063,610 bigrams, 3,237,275 trigrams).
- `est` LM `es_hist_gutenberg_catmus8.ngrams.npz` sha256 c66bc512…3812: the same books plus the CATMuS train text at
  weight 8 (34,641,090 tokens; 2,069,808 bigrams, 3,250,874 trigrams). Full hashes in `smoke_20261129_es/dict.sha256`.
- Lexicon coverage of the visible reference tokens: `es` 93.31% on test (94.16 dev, 94.19 train), `pt` 81.64%.
The smoke numbers (one pseudo-page per split) are a pipeline check only and are not reported as results.

## Note, 2026-11-29 (GERMANA smoke; before the full GERMANA decode)

- Smoke (code 0da1402, sample page 10 = source page Im0100): data 42 s for all 76 sampled pages (peak RSS 1.15 GB),
  export 22 s, decode 242 s for the six P6 runs on one page. Full decode estimate: 4–5 h on the VM's 2 cores.
- Nine sampled pages have no transcribed lines: eight blank pages (Im0160, 0180, 0310, 0540, 0570, 0730, 0750,
  0760) and Im0740, whose plain-text transcription has text but whose xcf holds no baselines (it cannot be cropped).
  An empty reference makes `block_bootstrap.py` produce an error block with no length block, so the preparer now
  skips pages without lines and lists them in the manifest (`pages_without_lines`). Page numbers stay the position
  in the sample (1 = Im0010; `page_map` in the manifest). The evaluation set is therefore 67 pages, 1,941 lines,
  19,279 words, the same lines as before the change.
- Full GERMANA (code 48b2b0e) runs on the T4 VM (`e22`). The full CATMuS stage es runs at the same time on a second
  free Colab session, a CPU runtime with 2 vCPU (`e22cpu`, code 48b2b0e, stage file "es pt es est"). Decoding is
  CPU-bound, and the first VM will reach Colab's session limit before both runs could finish one after the other.
  `e22cpu` is seeded with stage pt's posteriors and decoded lines, pulled earlier and checked against the release
  manifest, so P0 and P6-pt are not recomputed (the decoder skips runs whose `lines.json` exists). Its data part
  re-prepares CATMuS and its dictionary part rebuilds the Spanish dictionaries from the same catalog (sha256
  8c06ec1c…) and dump revision. Before anything is read, both are checked against stage pt's data manifest and
  the smoke's `dict.sha256`.
- Added before any full GERMANA result is read, description only: WER / CER per line language (GERMANA tags each
  line SP, CA, LA, FR or IT; 1,635 of 1,941 lines are SP) for P0 and each P6 dictionary, per recognizer
  (`tools/e22_by_language.py`, part `lang`). It shows whether the Spanish dictionary costs on the non-Spanish
  notes. Errors are counted line by line, so the totals can differ slightly from the page-level scores. No test.

## Results, stage es (Spanish CATMuS, P6-es and P6-est), 2026-11-29

Run: code 48b2b0e on the CPU session `e22cpu` (free Colab, 2 vCPU), stage "es pt es est", seeded with stage pt's
posteriors and decoded lines. Record: `run_20261129_spa_es/`. Cost about 3.0 h of the CPU VM: setup 98 s, data
255 s, dictionaries 159 s, decode 10,365 s, score and pairs 30 s. Checks before reading:
- data manifest byte-identical to stage pt's;
- dictionary sha256 identical to the smoke build (`dict.sha256`);
- the 32 P0 / P6-pt score files re-scored here are identical to stage pt's.

Seen-hand condition (amendment 3). Normalized WER / CER (%), references as given; `report/report.md` has dev and
the visible references.

| split | recognizer | P0 | P6-pt | P6-es | P6-est |
|---|---|---|---|---|---|
| test | R0 medium | 27.56 / 6.78 | 46.18 / 14.08 | 26.64 / 7.58 | 25.71 / 7.34 |
| test | R1 st_c1m | 50.05 / 15.29 | 49.40 / 16.00 | 32.07 / 10.68 | 31.98 / 10.56 |
| test | R3 McCATMuS | 69.68 / 25.41 | 68.76 / 28.30 | 50.23 / 20.80 | 49.49 / 20.43 |
| train | R0 medium | 26.27 / 6.59 | 46.63 / 14.38 | 25.69 / 7.60 | — |
| train | R1 st_c1m | 49.77 / 15.42 | 50.91 / 17.16 | 32.34 / 11.02 | — |

Planned contrasts (ΔWER, word-block bootstrap CI95):

| split | recognizer | P6-es − P0 | P6-es − P6-pt | P6-est − P6-es |
|---|---|---|---|---|
| test | R0 | −0.92 [−3.61, 1.82] | −19.54 [−22.71, −16.20] | −0.92 [−1.76, −0.19] |
| test | R1 | −17.97 [−20.62, −15.28] | −17.33 [−19.67, −14.96] | −0.09 [−0.47, 0.28] |
| test | R3 | −19.45 [−22.68, −16.18] | −18.53 [−21.79, −15.34] | −0.74 [−1.46, −0.09] |
| train | R0 | −0.58 [−1.25, 0.10] | −20.94 [−21.70, −20.21] | — |
| train | R1 | −17.44 [−18.09, −16.78] | −18.57 [−19.19, −17.96] | — |

Between recognizers, R1 − R0 at P6-es: test +5.44 [2.85, 8.09], train +6.65 [5.97, 7.35]. At P6-est, on test:
+6.27 [3.74, 8.88].

Reading, as written before the run:
- The swap **helps R1 and R3**: both planned contrasts have CI95 below zero, on test and, for R1, on train.
- It **does not help R0** by the criterion. P6-es and P0 are not distinguishable on test or on train. P6-es removes
  the loss that P6-pt causes, about 20 WER points. R0's CER is higher with P6-es than with P0 (7.58 vs 6.78 on
  test, 7.60 vs 6.59 on train; point estimates, CER was not tested).
- "Usable first pass" (best recognizer with a Spanish dictionary at test CER ≤ 10%): R0·P6-est reaches 7.34%. R0·P0
  is already at 6.78%, on a hand R0 has probably seen, so this set does not show that the swap transfers.
- Adding the CATMuS train text to the LM (est) changes little: −0.92 and −0.74 WER for R0 and R3, with CIs just
  below zero, and R1 not distinguishable from zero.

Description (fixed / broken reference words against the recognizer's own P0, test):
- R0·P6-es fixes 113 words and breaks 105. On train it fixes 2,123 and breaks 2,013, so its fixes and breaks nearly
  cancel.
- R1·P6-es fixes 226 and breaks 32 (train: 3,955 vs 534).
- R3·P6-es fixes 263 and breaks 50.
- With P6-pt, R0 fixes 55 and breaks 259.

Together with the Portuguese book, the pattern is that P6 with a dictionary in the right language gains most where
the recognizer errs most. R1 and R3 start at 50–70% WER here; R0, already at 27%, gains nothing. A dictionary in the
wrong language costs most where the recognizer is good. This is an association across three recognizers and one
document, not a tested dependence. GERMANA, the unseen-hand condition, is the test of transfer.
- Spanish dictionary files on the HF model repo, `e22/` (commit 0e85d84): `es_hist_gutenberg_w1.txt`,
  `es_hist_gutenberg_w1.ngrams.npz`, `es_hist_gutenberg_catmus8.ngrams.npz` and both build manifests. Their sha256
  values are registered in `setup_pipeline.py`. A rebuild from the catalog and dump revision gives the same bytes:
  two builds on two VMs matched.

## French dictionaries and data (smoke, 2026-11-29; code 0329344 on `e22cpu`)

Record: `smoke_20261129_fr/`.
- Data: dev 372 lines (3 documents, 17 pseudo-pages, 2,163 words); test 1,394 lines (3 documents, 57 pseudo-pages,
  8,453 words); train text 27,722 lines (155,072 words), used only in the `frt` LM.
- Books: the rule matches 2,923 French books and the cap draws 400 (seed 0). The HF dump holds 304 of the 400; the
  other 96 are absent from its French shards, and no book was drawn in their place. The draw stays as written, and
  the plan says "at most 400". Peak RSS of the dictionary part 5.4 GB (five dump shards).
- `fr` lexicon sha256 75647a1d…839a (122,444 words, 23,112,434 tokens); LM `fr_hist_gutenberg_w1.ngrams.npz`
  aebef9d9…4516; `frt` LM `fr_hist_gutenberg_catmus8.ngrams.npz` d023f543…80df (24,214,402 tokens). Full hashes in
  `dict.sha256`.
- Line format: baseline for all three (the only option).
- Lexicon coverage of the visible reference tokens on test: `fr` 93.80%, `pt` 80.96%.
- Smoke numbers (one dev pseudo-page) are a pipeline check only. Full French run launched right after, on `e22cpu`.
- French dictionary files on the HF model repo, `e22/` (HF commit 773c164): `fr_hist_gutenberg_w1.txt`,
  `fr_hist_gutenberg_w1.ngrams.npz`, `fr_hist_gutenberg_catmus8.ngrams.npz` and both build manifests. Uploaded at
  16:55 UTC, while the French test was still decoding; the dictionary part was already done. The sha256 values are
  registered in `setup_pipeline.py` and equal `dict.sha256` of the run. A re-download of the lexicon matched, and the
  LFS etags of both LMs matched.

## Note, 2026-11-29 (full GERMANA lost before any number; rerun planned)

- The free T4 VM `e22` was terminated by Colab at 10:58 UTC, 1 h 23 min into the GERMANA decode (job "full_gm data
  export decode score pairs", code 48b2b0e). Nothing from that run had been pulled, so no full GERMANA number exists.
  Only the smoke (page 10) is on disk, as a pipeline check.
- Both free T4 VMs today lasted about 4 h 40 min to 4 h 50 min (01:28–06:07 and 06:07–10:58 UTC). A full GERMANA run
  on one T4 VM (setup, export, then a 4–5 h decode) would not have fit in one VM lifetime anyway.
- The watcher kept polling the absent session for six hours. It now exits with "SESSION LOST" when the session is no
  longer listed.
- Rerun, same plan and code path (HEAD of this branch, which adds only the `lang` part and the report table to what
  48b2b0e ran). It runs on a fresh free CPU session after the French run releases `e22cpu`, because at 16:45 UTC a
  second CPU session and a T4 were both refused. Insurance pulls happen after `export` and then about every 90 min
  during `decode`. `decode` skips any decode whose `lines.json` exists, so a lost VM resumes from the last pull.
  Estimate: ~1.5 h export on CPU, plus a 4–5 h decode.

## Note, 2026-11-29 (French scoring; written before any French test score was printed)

- The full French job (code 0329344) finished every decode: dev and test, three recognizers × P0 / P6-pt / P6-fr /
  P6-frt, 19,260 s of decode. Then the `score` part failed on its first test file with a division by zero. Dev was
  fully scored before the failure; no test number was produced.
- Cause: four test pseudo-pages (27, 50, 51, 52; 25 lines each, 100 of the 1,394 test lines) hold only lines
  transcribed as "..". The normalized reference (punctuation → space) of those pages has no word. WER divides by
  zero there, and the block bootstrap cannot use them (the same failure GERMANA's blank pages showed).
- Rule, fixed now for every system alike: a page whose normalized reference has no word, in either reference set,
  is not scored and not resampled. It is listed in `excluded_pages_<split>.json` of the run. The French test is
  then scored on 53 pseudo-pages and 1,294 lines; the report's split header still counts all 1,394 lines.
  `tools/score_lines.py` gains `--pages`; `tools/run_e22.sh` computes the scored pages
  (`scored_pages`) for `score` and `pairs`.
- Earlier runs are unchanged by construction. The rule removes exactly the pages on which the old scorer raised,
  and the Spanish CATMuS, GERMANA smoke and French dev scorings all completed. The French dev scores re-made with
  the new code are compared to the ones written before the failure.
- `..` lines inside other pages stay in, as on dev. Their hypothesis text counts as insertions against an empty
  normalized reference.

## Results, French (CATMuS French 1800s handwriting; P0, P6-pt, P6-fr, P6-frt), 2026-11-29

Run on the free CPU session `e22cpu` (2 vCPU). Job "full_fr data dict choose export decode score pairs".
Record: `run_20261129_fra/` (posteriors left out: 32 MB, regenerable).
- Code: data through decode ran at 0329344 (`git_sha.txt`, `sha_tools.txt`). Score and pairs ran at 1b8783d, after
  the empty-page fix above. `git_sha_relaunch.txt` and `sha_tools_relaunch.txt` were rebuilt from git: the VM's
  own copies were rewritten at the relaunch, but the pull tool skipped them because their sizes were unchanged
  (it now also compares md5). The hashes of `run_e22.sh` and `score_lines.py` were checked on the VM before the
  relaunch, and they equal the rebuilt ones.
- Cost about 7.75 h of the VM: data 130 s, dictionaries 33 s, choose 1,545 s, export 6,882 s, decode 19,260 s,
  score 8 s, pairs 28 s. Peak RSS 4.8 GB (dictionaries).
- Dev was re-scored at 1b8783d: all 24 score files are byte-identical to the ones written before the fix.
- Test is scored on 53 of its 57 pseudo-pages (1,294 of 1,394 lines; pages 27, 50, 51 and 52 excluded, note
  above). The report's split header still counts all lines.

Test is the primary French condition: McCATMuS did not train on it and R0 does not list it. Dev is a seen
condition. Normalized WER / CER (%), references as given; the visible references are in `report/report.md`.

| split | recognizer | P0 | P6-pt | P6-fr | P6-frt |
|---|---|---|---|---|---|
| test | R0 medium | 37.68 / 10.85 | 49.67 / 18.27 | 29.17 / 10.20 | 29.12 / 10.21 |
| test | R1 st_c1m | 69.92 / 26.28 | 67.61 / 29.59 | 48.57 / 21.18 | 48.59 / 21.22 |
| test | R3 McCATMuS | 51.07 / 17.34 | 55.89 / 23.18 | 39.22 / 16.14 | 39.17 / 16.14 |
| dev | R0 medium | 26.99 / 8.26 | 42.35 / 15.12 | 20.81 / 7.24 | 20.81 / 7.21 |
| dev | R1 st_c1m | 65.35 / 26.26 | 64.91 / 29.03 | 43.69 / 20.59 | 43.73 / 20.65 |
| dev | R3 McCATMuS | 5.95 / 1.61 | 29.86 / 9.11 | 13.34 / 3.63 | 13.16 / 3.55 |

Planned contrasts (ΔWER, word-block bootstrap CI95):

| split | recognizer | P6-fr − P0 | P6-fr − P6-pt | P6-frt − P6-fr | P6-pt − P0 |
|---|---|---|---|---|---|
| test | R0 | −8.51 [−9.67, −7.35] | −20.51 [−21.60, −19.40] | −0.05 [−0.14, 0.04] | +12.00 [10.81, 13.16] |
| test | R1 | −21.36 [−22.48, −20.18] | −19.05 [−20.08, −18.01] | +0.02 [−0.08, 0.13] | −2.31 [−3.23, −1.37] |
| test | R3 | −11.86 [−12.95, −10.77] | −16.67 [−17.68, −15.65] | −0.05 [−0.17, 0.08] | +4.81 [3.80, 5.79] |
| dev | R0 | −6.18 [−8.34, −4.11] | −21.53 [−23.73, −19.30] | +0.00 [−0.18, 0.18] | +15.35 [13.12, 17.54] |
| dev | R1 | −21.67 [−23.96, −19.44] | −21.22 [−23.31, −19.13] | +0.04 [−0.14, 0.23] | −0.45 [−2.29, 1.40] |
| dev | R3 | +7.39 [5.73, 9.06] | −16.52 [−18.52, −14.58] | −0.18 [−0.36, −0.04] | +23.90 [21.84, 26.00] |

Between recognizers, R1 − R0 at P6-fr on test: +19.40 [18.00, 20.81].

Reading, as written before the run:
- On test the swap **helps all three recognizers**: both planned contrasts have CI95 below zero for R0, R1 and R3.
  This is the first condition where R0 gains. Its P0 WER here is 37.68, against 27.56 on Spanish CATMuS.
- "Usable first pass" (best recognizer with the French dictionary at test CER ≤ 10%) is **not reached**: R0·P6-fr
  is at 10.20% and R0·P6-frt at 10.21%, against 10.85% at P0 (point estimates; CER was not tested).
- Adding the CATMuS French train text to the LM (frt) is not distinguishable from fr on test, for any recognizer.
- The Portuguese dictionary costs R0 (+12.00) and R3 (+4.81) on test. For R1 it is 2.31 WER points better than P0,
  CI below zero. R1's P0 is the weakest reading here (69.92% WER).
- Dev, the seen condition: R3 reads it almost perfectly at P0 (5.95 / 1.61). There, P6-fr makes R3 worse by +7.39
  [5.73, 9.06].

Description (reference words P6 fixes / breaks against the recognizer's own P0, test):
- R0·P6-fr fixes 1,274 and breaks 545; with P6-pt it fixes 625 and breaks 1,660.
- R1·P6-fr fixes 2,015 and breaks 148.
- R3·P6-fr fixes 1,436 and breaks 406.
- Lexicon coverage of the visible reference tokens on test: fr 93.80%, pt 80.96%.

Across the Portuguese book, Spanish CATMuS and French, P6 with a dictionary in the right language gains where P0 errs
most and costs where P0 is already very good. R3 on French dev, at 5.95% WER, is the clearest loss, and R0 on French
test, at 37.68%, gains. This is an association across conditions that differ in more than P0's error rate (hand,
language, whether the recognizer has seen the document), not a tested dependence.

## Note, 2026-11-30 (GERMANA run 2 is invalid: lines paired with the wrong transcriptions; written before the rerun)

- Run 2 (code 1b8783d, free CPU session `e22gm`, job "full_gm data export decode score pairs lang") ended JOB_OK at
  06:40 UTC. Its report was read before the defect below was found. Its numbers are **not results**. The record is kept
  as `run_20261130_germana_invalid/` for traceability.
- How it was found: in the per-language table (part `lang`), the line-level totals were far above the page-level
  scores. For R0·P0, the line-level WER over all lines is about 68%, against 48.18% at page level. Per page (R0·P0
  only, computed on the VM):
  - 23 pages have line-level WER equal to page-level WER, at 10.2–26.6%;
  - 20 pages have line-level WER far above page-level WER;
  - 24 pages have page-level WER of 81–96%.
- Cause, read from the xcf files:
  - Each page's path "Lines N" stores its baselines (strokes) in editing order. "Transcription Line k" is the k-th line
    in reading order, the order of the page's .txt file. Examples: page 2 (Im0020) stores its strokes bottom to top;
    page 23 (Im0230) has three strokes appended at the end; pages 49 and 50 (Im0490, Im0500) are fully shuffled.
  - `e22_prepare_germana.py` paired stroke k (file order) with transcription k, so on those pages crops and references
    do not match.
  - It also estimated the baseline pitch from consecutive strokes in file order. On shuffled pages this pitch is wrong
    (Im0490 fell back to the 63 px default, while its lines are about 47 px apart), so the crop band is too tall there.
- Why the checks missed it:
  - the smoke page (Im0100) and the page checked by eye (Im0015, outside the sample) store their strokes in order;
  - `same_as_txt` compares the transcriptions with the .txt file, which they match on every page but one. It does not
    test which stroke each transcription is paired with.
- Fix, fixed from the file structure before any rerun and applied to every page alike:
  - within each path, strokes are sorted top to bottom by mean baseline height (`reading_order`);
  - transcription k goes to the k-th sorted stroke;
  - the pitch is estimated in that order.
  The rule assumes one column per page: lines side by side would be ordered wrongly.
- A check that uses no recognizer output: per page, the Pearson r between each line's baseline width and its reference
  length (`width_length_r`, written to the manifest's page checks). A right pairing gives a clearly positive r. It is
  compared before and after the fix on the VM, before the rerun, and pages with a low r after the fix are listed here.
  Unit tests: `tests/test_e22_germana_order.py`.
- Rerun: the whole GERMANA job from `data` on a fresh free CPU session, with the plan, criterion, systems and
  dictionaries unchanged and code at the commit that adds this note. Expected cost: about 10 h of the VM (run 2: export
  8,052 s, decode 26,541 s).
- Fix checked on `e22gm` before the rerun (2026-11-30, 06:51–07:00 UTC; `run_20261130_germana_invalid/diagnosis/`).
  The two changed files were laid over the VM's verified 1b8783d tree, and their git blob hashes were checked. They
  are the only changes outside `records/`. A full bundle upload was refused (HTTP 400).
  - The fixed preparer gives the same 67 pages, 1,941 lines and page map, and the same references per page.
  - 23 pages are byte-identical (crops and references); these are the 23 pages whose line and page WER agreed. The
    other 44 pages change, and their `width_length_r` goes from −0.38–0.66 to 0.05–0.99 (median about 0.94).
  - Seven pages have r < 0.5 after the fix: 11, 22, 32, 36, 41, 47 and 62. The largest baseline start is x ≤ 94 px on
    five of them, 134 px on page 22 and 196 px on page 36. Similar line widths would explain the low r, but the spread
    of the widths was not measured. Five of the seven (11, 22, 32, 36, 47) are unchanged pages, whose pairing is
    supported by equal line and page WER (R0·P0). Pages 41 and 62 were checked by eye on two
    lines each: crop and reference agree.
  - Geometry: every page has one "Lines" path, and no two baselines are closer than 0.78 pitch, so the top-to-bottom
    order is unambiguous. The pitch now lies between 46.0 and 63.0 px; before the fix, shuffled pages had up to 93.9.
  - The unit tests did not run: pytest is not installed in the VM's venv. They run in the rerun's setup.
- Run 2 record (`run_20261130_germana_invalid/`, 628 KB): manifests, logs, times, scores, pairs, the report and the
  diagnosis. It leaves out the posteriors (34 MB) and every file holding GERMANA text (decoded lines; the page `text`
  fields of the score files, removed with `jq 'del(.pages[].text)'`), since the license allows evaluation only. The
  full outputs stay in the git-ignored `outputs/e22gm_colab/`.

## How to reproduce E22 (2026-11-30)

Everything comes from committed files, pinned dependencies and files fetched with a checksum (sha256, or md5 for the Zenodo models). Nothing is copied
by hand.
- **Code:** `git archive HEAD` of this branch, uploaded as `/content/code.tgz`, plus `/content/e22_sha.txt` (the
  commit) and `/content/e22_job.txt` ("MODE PART..."). Since 2026-11-30 a single 214 MB upload is refused. Split it
  with `split -b 20m`, upload the parts, join them with `cat` on the VM and compare the md5.
- **Environment:** `records/colab_jobs/e22_launch.py` builds a uv venv with Python 3.12.12 from `requirements.txt`
  (kraken pinned to a commit) and `tools/requirements-e22.txt`. Each run writes `machine.txt`, which holds the pip
  freeze.
- **Recognizers:** fetched and checked by `setup_pipeline.py`: HF st_c1m by sha256, Zenodo 21788410 medium and Zenodo
  13788177 McCATMuS by the md5 that Zenodo publishes.
- **Dictionaries:**
  - pt: in git (`models/lexicon/pt_hist_legal_*`).
  - es and fr: HF `e22/`, sha256 in `setup_pipeline.py`.
  - They can instead be rebuilt by the `dict` part from the Gutenberg dump. Put
    `export E22_DUMP_REVISION=164853d214065df26a630ee1ab91a0c39e461caf` in `/content/e22_env.sh`; the catalog
    sha256 is recorded in the manifests.
- **Data:**
  - CATMuS Modern, pinned revision a23ea513…, read by `tools/e22_prepare_catmus.py`.
  - GERMANA, fetched and sha256-checked by `records/colab_jobs/e22_germana_prep.py`. That script also fetches the
    Spanish dictionaries; run it before the launcher.

| condition | job (`/content/e22_job.txt`) | records |
|---|---|---|
| Spanish CATMuS | `full data dict choose export decode score pairs` (with `e22_env.sh`) | `run_20261129_spa_pt/`, `run_20261129_spa_es/` |
| French CATMuS | `full_fr data dict choose export decode score pairs` (with `e22_env.sh`) | `run_20261129_fra/` |
| GERMANA | `full_gm data export decode score pairs lang` (after `e22_germana_prep.py`) | `run_20261130_germana/` (run 3; run 2 is invalid) |

The Spanish records came from two stages, `pt` and then `es`, run with a stage file at 5659151 and 48b2b0e. The single
job above runs the same parts for all three dictionaries, but it has not been rerun as one job. Run times are in each
results section. A free 2-vCPU VM took about 5 h for Spanish (both stages), 7.75 h for French and 8.8 h for GERMANA (run 3).

## Note, 2026-11-30 (corrections to the two sections above; run 3's session name lost and restored)

- Corrected in place after rechecking against `run_20261130_germana_invalid/diagnosis/`. First wordings (commits d85a4f6,
  220bc67, 453d816): the 23 agreeing pages "at 10–21%" (they span 10.2–26.6%); "every line starts at the left margin,
  x ≤ 94 px" on all seven low-r pages (false for pages 22 and 36); all recognizers "sha256-checked" (two are md5).
- What was seen before run 3: run 2's report, its contrasts included, and R0·P0's per-page WER on the 23 pages that run
  3 reproduces byte for byte. The fix follows from the file structure and does not depend on them.
- Four corrected line crops (pages 41 and 62) were downloaded to the local session scratchpad for the eye check. That
  departs from "line crops stay on the VM and in the git-ignored output dirs"; they were not shared.
- Run 3 (`e22gm3`, code 220bc67, job started 06:58 UTC): at 08:04:54 UTC the Colab CLI dropped the session's local name.
  The CLI log shows `colab usage` and `colab sessions` calls not made by this run, under a login swapped for about 13 s
  (inferred from request times and file times). Another local Claude session (`paper_writing`) later confirmed that it
  made the swap and that it re-added the name at about 08:07 UTC from the live assignment. The VM kept running and the
  job was still exporting at 08:08. Nothing had been pulled by then (the first
  insurance pull was due at about 08:20).
- Eye check, corrected: before run 3 only one line of page 41 and one of page 62 had been read against its reference.
  The other two crops were read at about 08:10 UTC, after the launch. All four agree.
- From 08:08:47 UTC two watchers pulled run 3 into the same local folder: this run's `watch_pull3.sh`, and the first
  `watch_pull.sh`, which `paper_writing` had restarted at 08:07:53. It was asked to stop its own. The manual pull at
  08:11 reported `time_export.txt` as BAD (a log still being written) and wrote no release manifest.

## Results, GERMANA (stage A2, run 3; P0, P6-pt, P6-es, P6-est), 2026-11-30

Free CPU session `e22gm3` (2 vCPU), code 220bc67, job "full_gm data export decode score pairs lang", JOB_OK at about
15:46 UTC. Record: `run_20261130_germana/` (620 KB; no posteriors, no file holding GERMANA text).
- Cost 31,614 s (8.8 h): setup 86, data 48, export 8,375, decode 23,087, score 3, pairs 14, lang 1. Peak RSS 1.4 GB.
- 67 pages, 1,941 lines, 19,279 words; no page excluded.
- Pairing check before the report was read (`diagnosis/`): line and page WER of R0·P0 agree on 66 of 67 pages (page 53:
  23.3 and 22.6); per-page WER 10.2–34.2%. On the 23 pages the fix leaves unchanged, all eight arms' decoded lines
  are identical in runs 2 and 3.
- What had been seen before this run: run 2's invalid report, and R0·P0's per-page WER on those 23 pages.
- GERMANA is **not listed** in R0's or McCATMuS's training data. That is not proof it is unseen (amendment 4: R0 also
  trains on private data).

Normalized WER / CER (%), references as given (the visible references are in `report/report.md`):

| recognizer | P0 | P6-pt | P6-es | P6-est |
|---|---|---|---|---|
| R0 medium | 20.17 / 5.85 | 37.39 / 11.24 | 19.78 / 6.18 | 19.82 / 6.18 |
| R1 st_c1m | 54.29 / 19.76 | 54.80 / 22.20 | 35.99 / 16.45 | 35.99 / 16.45 |

Planned contrasts (ΔWER, word-block bootstrap CI95):

| recognizer | P6-es − P0 | P6-es − P6-pt | P6-est − P6-es | P6-pt − P0 |
|---|---|---|---|---|
| R0 | −0.38 [−1.19, 0.42] | −17.61 [−18.35, −16.86] | +0.03 [−0.01, 0.07] | +17.22 [16.46, 17.98] |
| R1 | −18.31 [−19.10, −17.53] | −18.81 [−19.51, −18.13] | +0.01 [−0.04, 0.05] | +0.51 [−0.12, 1.15] |

Between recognizers, R1 − R0 at P6-est (the planned one): +16.18 [15.26, 17.08]; at P6-es: +16.20 [15.29, 17.11].

Reading, as written before the run:
- The swap **helps R1** (both contrasts below zero). It **does not help R0** by the criterion: P6-es and P0 are not
  distinguishable.
- "Usable first pass" (CER ≤ 10% with the target dictionary) is **reached**, by R0·P6-es at 6.18%. R0·P0 is at 5.85%
  without any dictionary (point estimates; CER was not tested), so the threshold is not evidence for the swap.
- R1, adapted to the Portuguese book, stays 16.20 WER points behind R0 even with the Spanish dictionary.
- The Portuguese dictionary costs R0 17.22 points, on all 67 pages. For R1 it is not distinguishable from P0.
- Adding the CATMuS text to the LM (est) is not distinguishable from es for either recognizer.
- By the plan, stage B (fine-tuning the recognizer) is not triggered: it was conditional on no usable first pass.

Description, no test (per line language, line-level counts; P0 → P6-es WER, %):

| language | words | R0 | R1 |
|---|---|---|---|
| SP | 16,379 | 20.23 → 15.70 | 53.65 → 31.88 |
| CA | 1,713 | 15.82 → 36.95 | 52.31 → 51.20 |
| LA | 831 | 27.08 → 51.02 | 74.25 → 75.45 |
| FR | 426 | 17.37 → 37.32 | 47.18 → 47.89 |
| IT | 136 | 36.03 → 51.47 | 69.85 → 69.85 |

- For R0, WER is lower with the Spanish dictionary on the Spanish lines and higher on every other language, and the
  two nearly cancel overall. A test on the Spanish lines alone was not planned; run now, it would be exploratory.
- Reference words fixed / broken against the recognizer's own P0: R0·P6-es 2,196 / 2,122 (P6-pt 988 / 4,345);
  R1·P6-es 4,222 / 655 (P6-pt 1,845 / 1,949). Lexicon coverage of the visible tokens: es 92.07%, pt 81.20%.
