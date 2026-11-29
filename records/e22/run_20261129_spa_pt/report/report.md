# E22: normalized WER / CER (%), references as given (NFC)

## dev (149 lines, 1067 raw reference words)

| recognizer | p0 | p6_pt |
|---|---|---|
| r0_medium | 27.18 / 6.94 | 47.29 / 14.56 |
| r1_st_c1m | 50.23 / 15.38 | 50.41 / 16.27 |
| r3_mccatmus | 67.95 / 26.49 | 71.44 / 29.13 |

## test (152 lines, 1059 raw reference words)

| recognizer | p0 | p6_pt |
|---|---|---|
| r0_medium | 27.56 / 6.78 | 46.18 / 14.08 |
| r1_st_c1m | 50.05 / 15.29 | 49.40 / 16.00 |
| r3_mccatmus | 69.68 / 25.41 | 68.76 / 28.30 |

## train (2864 lines, 19161 raw reference words)

| recognizer | p0 | p6_pt |
|---|---|---|
| r0_medium | 26.27 / 6.59 | 46.63 / 14.38 |
| r1_st_c1m | 49.77 / 15.42 | 50.91 / 17.16 |

# Secondary: visible references (markup ^ ~ [ ] ⟦ ⟧ deleted)

## dev (149 lines, 1067 raw reference words)

| recognizer | p0 | p6_pt |
|---|---|---|
| r0_medium | 27.91 / 6.92 | 48.40 / 14.54 |
| r1_st_c1m | 51.03 / 15.43 | 51.13 / 16.24 |
| r3_mccatmus | 67.86 / 26.36 | 71.05 / 28.97 |

## test (152 lines, 1059 raw reference words)

| recognizer | p0 | p6_pt |
|---|---|---|
| r0_medium | 28.34 / 6.73 | 47.08 / 14.05 |
| r1_st_c1m | 51.04 / 15.33 | 50.66 / 16.05 |
| r3_mccatmus | 69.59 / 25.23 | 68.55 / 28.11 |

## train (2864 lines, 19161 raw reference words)

| recognizer | p0 | p6_pt |
|---|---|---|
| r0_medium | 27.29 / 6.63 | 47.64 / 14.38 |
| r1_st_c1m | 50.89 / 15.51 | 52.01 / 17.23 |

## Paired contrasts (A minus B, word-block bootstrap CI95; pages A won/tied/lost)

| set | A | B | WER A | WER B | ΔWER | CI95 | p | pages |
|---|---|---|---|---|---|---|---|---|
| dev | r0_medium·p6_pt | r0_medium·p0 | 47.29 | 27.18 | +20.11 | [17.24, 22.98] | 0.0001 | 0/0/6 |
| dev | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 50.41 | 50.23 | +0.18 | [-2.76, 3.10] | 0.9526 | 2/0/4 |
| dev | r3_mccatmus·p6_pt | r3_mccatmus·p0 | 71.44 | 67.95 | +3.49 | [0.72, 6.23] | 0.0173 | 1/0/5 |
| test | r0_medium·p6_pt | r0_medium·p0 | 46.18 | 27.56 | +18.62 | [15.39, 21.83] | 0.0001 | 0/0/7 |
| test | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 49.40 | 50.05 | -0.65 | [-3.33, 1.94] | 0.6747 | 3/1/3 |
| test | r3_mccatmus·p6_pt | r3_mccatmus·p0 | 68.76 | 69.68 | -0.92 | [-3.59, 1.74] | 0.5417 | 5/0/2 |
| train | r0_medium·p6_pt | r0_medium·p0 | 46.63 | 26.27 | +20.36 | [19.65, 21.08] | 0.0001 | 0/0/115 |
| train | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 50.91 | 49.77 | +1.14 | [0.49, 1.79] | 0.0008 | 38/5/72 |

## Lexicon coverage of the visible reference tokens (%, description only)

| split | tokens | pt |
|---|---|---|
| dev | 1045 | 81.63 |
| test | 1046 | 81.64 |
| train | 18801 | 81.28 |
