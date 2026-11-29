# E22: normalized WER / CER (%), references as given (NFC)

## dev (149 lines, 1067 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 30.85 / 9.01 | 52.13 / 16.04 | 29.26 / 8.81 | 29.26 / 8.60 |
| r1_st_c1m | 49.47 / 16.67 | 51.06 / 17.92 | 35.11 / 13.00 | 35.11 / 13.00 |
| r3_mccatmus | 67.02 / 27.04 | 69.15 / 28.09 | 46.81 / 21.28 | 46.81 / 21.17 |

## train (2864 lines, 19161 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 37.98 / 9.57 | 56.59 / 17.67 | 31.78 / 10.16 | — |
| r1_st_c1m | 60.47 / 21.65 | 62.02 / 24.30 | 42.64 / 17.67 | — |

# Secondary: visible references (markup ^ ~ [ ] ⟦ ⟧ deleted)

## dev (149 lines, 1067 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 34.44 / 9.30 | 56.67 / 16.38 | 31.67 / 8.99 | 31.67 / 8.77 |
| r1_st_c1m | 53.33 / 17.34 | 54.44 / 18.29 | 38.33 / 13.32 | 38.33 / 13.32 |
| r3_mccatmus | 66.67 / 26.64 | 68.33 / 27.70 | 45.56 / 20.72 | 45.56 / 20.61 |

## train (2864 lines, 19161 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 43.09 / 9.96 | 59.35 / 17.83 | 34.96 / 10.25 | — |
| r1_st_c1m | 65.85 / 22.44 | 66.67 / 25.11 | 47.15 / 18.28 | — |

## Paired contrasts (A minus B, word-block bootstrap CI95; pages A won/tied/lost)

| set | A | B | WER A | WER B | ΔWER | CI95 | p | pages |
|---|---|---|---|---|---|---|---|---|
| dev | r0_medium·p6_es | r0_medium·p0 | 29.26 | 30.85 | -1.60 | [-6.32, 3.23] | 0.6752 | 1/0/0 |
| dev | r0_medium·p6_es | r0_medium·p6_pt | 29.26 | 52.13 | -22.87 | [-28.42, -16.67] | 0.0001 | 1/0/0 |
| dev | r0_medium·p6_est | r0_medium·p0 | 29.26 | 30.85 | -1.60 | [-6.38, 3.19] | 0.6736 | 1/0/0 |
| dev | r0_medium·p6_est | r0_medium·p6_es | 29.26 | 29.26 | +0.00 | [-2.17, 2.11] | 1.0000 | 0/1/0 |
| dev | r0_medium·p6_pt | r0_medium·p0 | 52.13 | 30.85 | +21.28 | [15.59, 26.92] | 0.0001 | 0/0/1 |
| dev | r1_st_c1m·p6_es | r0_medium·p6_es | 35.11 | 29.26 | +5.85 | [-1.63, 13.30] | 0.2015 | 0/0/1 |
| dev | r1_st_c1m·p6_es | r1_st_c1m·p0 | 35.11 | 49.47 | -14.36 | [-21.81, -6.99] | 0.0025 | 1/0/0 |
| dev | r1_st_c1m·p6_es | r1_st_c1m·p6_pt | 35.11 | 51.06 | -15.96 | [-21.28, -10.33] | 0.0001 | 1/0/0 |
| dev | r1_st_c1m·p6_est | r0_medium·p6_est | 35.11 | 29.26 | +5.85 | [-1.61, 13.16] | 0.1947 | 0/0/1 |
| dev | r1_st_c1m·p6_est | r1_st_c1m·p0 | 35.11 | 49.47 | -14.36 | [-21.81, -6.99] | 0.0025 | 1/0/0 |
| dev | r1_st_c1m·p6_est | r1_st_c1m·p6_es | 35.11 | 35.11 | +0.00 | [0.00, 0.00] | 1.0000 | 0/1/0 |
| dev | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 51.06 | 49.47 | +1.60 | [-4.74, 7.45] | 0.7461 | 0/0/1 |
| dev | r3_mccatmus·p6_es | r3_mccatmus·p0 | 46.81 | 67.02 | -20.21 | [-27.47, -13.19] | 0.0002 | 1/0/0 |
| dev | r3_mccatmus·p6_es | r3_mccatmus·p6_pt | 46.81 | 69.15 | -22.34 | [-30.32, -14.67] | 0.0001 | 1/0/0 |
| dev | r3_mccatmus·p6_est | r3_mccatmus·p0 | 46.81 | 67.02 | -20.21 | [-27.47, -13.19] | 0.0002 | 1/0/0 |
| dev | r3_mccatmus·p6_est | r3_mccatmus·p6_es | 46.81 | 46.81 | +0.00 | [0.00, 0.00] | 1.0000 | 0/1/0 |
| dev | r3_mccatmus·p6_pt | r3_mccatmus·p0 | 69.15 | 67.02 | +2.13 | [-4.30, 9.04] | 0.6677 | 0/0/1 |
| train | r0_medium·p6_es | r0_medium·p0 | 31.78 | 37.98 | -6.20 | [-13.85, 2.34] | 0.2421 | 1/0/0 |
| train | r0_medium·p6_es | r0_medium·p6_pt | 31.78 | 56.59 | -24.81 | [-34.11, -14.96] | 0.0018 | 1/0/0 |
| train | r0_medium·p6_pt | r0_medium·p0 | 56.59 | 37.98 | +18.60 | [10.85, 25.78] | 0.0031 | 0/0/1 |
| train | r1_st_c1m·p6_es | r0_medium·p6_es | 42.64 | 31.78 | +10.85 | [2.34, 19.23] | 0.0485 | 0/0/1 |
| train | r1_st_c1m·p6_es | r1_st_c1m·p0 | 42.64 | 60.47 | -17.83 | [-24.03, -10.85] | 0.0021 | 1/0/0 |
| train | r1_st_c1m·p6_es | r1_st_c1m·p6_pt | 42.64 | 62.02 | -19.38 | [-27.34, -11.54] | 0.0021 | 1/0/0 |
| train | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 62.02 | 60.47 | +1.55 | [-4.65, 7.69] | 0.8107 | 0/0/1 |

## Lexicon coverage of the visible reference tokens (%, description only)

| split | tokens | es | est | pt |
|---|---|---|---|---|
| dev | 1045 | 94.16 | 94.16 | 81.63 |
| test | 1046 | 93.31 | 93.31 | 81.64 |
| train | 18801 | 94.19 | 94.19 | 81.28 |

## What P6 changes against P0 (reference words; description only)

| set | recognizer | decoder | words | fixed | broken | kept wrong | fix rate % | break rate % | insertions P0 → P6 |
|---|---|---|---|---|---|---|---|---|---|
| dev | r0_medium | p6_pt | 188 | 8 | 48 | 45 | 15.09 | 35.56 | 5 → 5 |
| dev | r0_medium | p6_es | 188 | 20 | 17 | 33 | 37.74 | 12.59 | 5 → 5 |
| dev | r0_medium | p6_est | 188 | 21 | 18 | 32 | 39.62 | 13.33 | 5 → 5 |
| dev | r1_st_c1m | p6_pt | 188 | 16 | 19 | 73 | 17.98 | 19.19 | 4 → 4 |
| dev | r1_st_c1m | p6_es | 188 | 35 | 8 | 54 | 39.33 | 8.08 | 4 → 4 |
| dev | r1_st_c1m | p6_est | 188 | 35 | 8 | 54 | 39.33 | 8.08 | 4 → 4 |
| dev | r3_mccatmus | p6_pt | 188 | 18 | 21 | 106 | 14.52 | 32.81 | 2 → 3 |
| dev | r3_mccatmus | p6_es | 188 | 44 | 5 | 80 | 35.48 | 7.81 | 2 → 3 |
| dev | r3_mccatmus | p6_est | 188 | 45 | 6 | 79 | 36.29 | 9.38 | 2 → 3 |
| train | r0_medium | p6_pt | 129 | 6 | 30 | 43 | 12.24 | 37.50 | 0 → 0 |
| train | r0_medium | p6_es | 129 | 19 | 11 | 30 | 38.78 | 13.75 | 0 → 0 |
| train | r1_st_c1m | p6_pt | 129 | 12 | 14 | 65 | 15.58 | 26.92 | 1 → 1 |
| train | r1_st_c1m | p6_es | 129 | 24 | 1 | 53 | 31.17 | 1.92 | 1 → 1 |
