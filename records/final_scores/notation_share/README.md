# Notation share of v6's WER against the official GT (12 GT pages), re-derived 2026-11-29

`run.sh` (Colab E22 VM, code `git archive` 3764477 + this script) on committed inputs (`inputs.sha256`):
v6 page texts `records/postcorr/method_outputs/v6_gt12.json` (corpus WER 19.40%) against `data/ground_truth`.
`tools/compare_references.py` aligns words with difflib and counts each disagreement block by its longer side, as a
share of the 2,407 official words (an attribution, not an exact edit decomposition: the categories sum to 19.6).

| category | words | % of GT words |
|---|---|---|
| different word | 241 | 10.0 |
| joined / split | 134 | 5.6 |
| modernized spelling | 45 | 1.9 |
| only in one of the two | 28 | 1.2 |
| accent | 13 | 0.5 |
| abbreviation / number | 9 | 0.4 |

Of the 134 joined/split words, 116 are ordinals (`1.º` read, normalized to `1 º`, against the GT's `1º`; also `nº`),
6 are `Dr` (`D.r`), 12 are other joins/splits (`sãocarlos`, `extra ordinarias`, ...). Counted with jq/awk over
`v6_vs_oficial.json` rows of kind "junção/separação". This record replaces the vault note E16 (01/11) as the source of
the paper's "5.6 of the 19.40 WER points"; the matching wording is "joined or split notation, almost all of it ordinals".
