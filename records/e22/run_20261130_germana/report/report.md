# E22: normalized WER / CER (%), references as given (NFC)

## test (1941 lines, 19279 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 20.17 / 5.85 | 37.39 / 11.24 | 19.78 / 6.18 | 19.82 / 6.18 |
| r1_st_c1m | 54.29 / 19.76 | 54.80 / 22.20 | 35.99 / 16.45 | 35.99 / 16.45 |

# Secondary: visible references (markup ^ ~ [ ] ⟦ ⟧ deleted)

## test (1941 lines, 19279 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 20.28 / 5.82 | 37.42 / 11.22 | 19.83 / 6.16 | 19.86 / 6.16 |
| r1_st_c1m | 54.32 / 19.74 | 54.80 / 22.18 | 35.96 / 16.43 | 35.96 / 16.43 |

## Paired contrasts (A minus B, word-block bootstrap CI95; pages A won/tied/lost)

| set | A | B | WER A | WER B | ΔWER | CI95 | p | pages |
|---|---|---|---|---|---|---|---|---|
| test | r0_medium·p6_es | r0_medium·p0 | 19.78 | 20.17 | -0.38 | [-1.19, 0.42] | 0.3513 | 41/1/25 |
| test | r0_medium·p6_es | r0_medium·p6_pt | 19.78 | 37.39 | -17.61 | [-18.35, -16.86] | 0.0001 | 64/1/2 |
| test | r0_medium·p6_est | r0_medium·p0 | 19.82 | 20.17 | -0.35 | [-1.16, 0.45] | 0.3910 | 41/2/24 |
| test | r0_medium·p6_est | r0_medium·p6_es | 19.82 | 19.78 | +0.03 | [-0.01, 0.07] | 0.1828 | 3/57/7 |
| test | r0_medium·p6_pt | r0_medium·p0 | 37.39 | 20.17 | +17.22 | [16.46, 17.98] | 0.0001 | 0/0/67 |
| test | r1_st_c1m·p6_es | r0_medium·p6_es | 35.99 | 19.78 | +16.20 | [15.29, 17.11] | 0.0001 | 0/0/67 |
| test | r1_st_c1m·p6_es | r1_st_c1m·p0 | 35.99 | 54.29 | -18.31 | [-19.10, -17.53] | 0.0001 | 64/1/2 |
| test | r1_st_c1m·p6_es | r1_st_c1m·p6_pt | 35.99 | 54.80 | -18.81 | [-19.51, -18.13] | 0.0001 | 67/0/0 |
| test | r1_st_c1m·p6_est | r0_medium·p6_est | 35.99 | 19.82 | +16.18 | [15.26, 17.08] | 0.0001 | 0/0/67 |
| test | r1_st_c1m·p6_est | r1_st_c1m·p0 | 35.99 | 54.29 | -18.30 | [-19.09, -17.52] | 0.0001 | 64/0/3 |
| test | r1_st_c1m·p6_est | r1_st_c1m·p6_es | 35.99 | 35.99 | +0.01 | [-0.04, 0.05] | 1.0000 | 7/51/9 |
| test | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 54.80 | 54.29 | +0.51 | [-0.12, 1.15] | 0.1274 | 32/3/32 |

## Lexicon coverage of the visible reference tokens (%, description only)

| split | tokens | es | est | pt |
|---|---|---|---|---|
| test | 19099 | 92.07 | 92.07 | 81.20 |

## What P6 changes against P0 (reference words; description only)

| set | recognizer | decoder | words | fixed | broken | kept wrong | fix rate % | break rate % | insertions P0 → P6 |
|---|---|---|---|---|---|---|---|---|---|
| test | r0_medium | p6_pt | 19485 | 988 | 4345 | 2921 | 25.28 | 27.90 | 21 → 20 |
| test | r0_medium | p6_es | 19485 | 2196 | 2122 | 1713 | 56.18 | 13.62 | 21 → 20 |
| test | r0_medium | p6_est | 19485 | 2191 | 2123 | 1718 | 56.05 | 13.63 | 21 → 20 |
| test | r1_st_c1m | p6_pt | 19485 | 1845 | 1949 | 8657 | 17.57 | 21.70 | 77 → 72 |
| test | r1_st_c1m | p6_es | 19485 | 4222 | 655 | 6280 | 40.20 | 7.29 | 77 → 77 |
| test | r1_st_c1m | p6_est | 19485 | 4219 | 653 | 6283 | 40.17 | 7.27 | 77 → 77 |

## WER / CER per line language (%, line-level counts; description only)

| set | recognizer | decoder | language | lines | words | WER | CER |
|---|---|---|---|---|---|---|---|
| test | r0_medium | p0 | CA | 155 | 1713 | 15.82 | 4.29 |
| test | r0_medium | p0 | FR | 40 | 426 | 17.37 | 4.83 |
| test | r0_medium | p0 | IT | 14 | 136 | 36.03 | 25.84 |
| test | r0_medium | p0 | LA | 97 | 831 | 27.08 | 6.34 |
| test | r0_medium | p0 | SP | 1635 | 16379 | 20.23 | 5.97 |
| test | r0_medium | p6_pt | CA | 155 | 1713 | 47.46 | 13.92 |
| test | r0_medium | p6_pt | FR | 40 | 426 | 37.56 | 11.23 |
| test | r0_medium | p6_pt | IT | 14 | 136 | 55.88 | 32.87 |
| test | r0_medium | p6_pt | LA | 97 | 831 | 48.38 | 13.09 |
| test | r0_medium | p6_pt | SP | 1635 | 16379 | 35.64 | 10.95 |
| test | r0_medium | p6_es | CA | 155 | 1713 | 36.95 | 10.60 |
| test | r0_medium | p6_es | FR | 40 | 426 | 37.32 | 11.28 |
| test | r0_medium | p6_es | IT | 14 | 136 | 51.47 | 31.65 |
| test | r0_medium | p6_es | LA | 97 | 831 | 51.02 | 14.42 |
| test | r0_medium | p6_es | SP | 1635 | 16379 | 15.70 | 5.05 |
| test | r0_medium | p6_est | CA | 155 | 1713 | 37.07 | 10.61 |
| test | r0_medium | p6_est | FR | 40 | 426 | 37.32 | 11.28 |
| test | r0_medium | p6_est | IT | 14 | 136 | 51.47 | 31.65 |
| test | r0_medium | p6_est | LA | 97 | 831 | 51.02 | 14.42 |
| test | r0_medium | p6_est | SP | 1635 | 16379 | 15.72 | 5.05 |
| test | r1_st_c1m | p0 | CA | 155 | 1713 | 52.31 | 18.42 |
| test | r1_st_c1m | p0 | FR | 40 | 426 | 47.18 | 16.19 |
| test | r1_st_c1m | p0 | IT | 14 | 136 | 69.85 | 40.98 |
| test | r1_st_c1m | p0 | LA | 97 | 831 | 74.25 | 28.76 |
| test | r1_st_c1m | p0 | SP | 1635 | 16379 | 53.65 | 19.67 |
| test | r1_st_c1m | p6_pt | CA | 155 | 1713 | 60.95 | 23.49 |
| test | r1_st_c1m | p6_pt | FR | 40 | 426 | 48.83 | 19.40 |
| test | r1_st_c1m | p6_pt | IT | 14 | 136 | 72.06 | 44.50 |
| test | r1_st_c1m | p6_pt | LA | 97 | 831 | 75.93 | 33.87 |
| test | r1_st_c1m | p6_pt | SP | 1635 | 16379 | 53.20 | 21.71 |
| test | r1_st_c1m | p6_es | CA | 155 | 1713 | 51.20 | 20.78 |
| test | r1_st_c1m | p6_es | FR | 40 | 426 | 47.89 | 18.79 |
| test | r1_st_c1m | p6_es | IT | 14 | 136 | 69.85 | 42.81 |
| test | r1_st_c1m | p6_es | LA | 97 | 831 | 75.45 | 33.87 |
| test | r1_st_c1m | p6_es | SP | 1635 | 16379 | 31.88 | 15.01 |
| test | r1_st_c1m | p6_est | CA | 155 | 1713 | 51.20 | 20.78 |
| test | r1_st_c1m | p6_est | FR | 40 | 426 | 47.89 | 18.75 |
| test | r1_st_c1m | p6_est | IT | 14 | 136 | 69.85 | 42.66 |
| test | r1_st_c1m | p6_est | LA | 97 | 831 | 75.57 | 33.91 |
| test | r1_st_c1m | p6_est | SP | 1635 | 16379 | 31.88 | 15.01 |
