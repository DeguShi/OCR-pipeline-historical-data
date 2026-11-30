# E22: normalized WER / CER (%), references as given (NFC)

## test (1941 lines, 19279 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 48.18 / 30.55 | 59.90 / 33.54 | 47.90 / 30.50 | 47.91 / 30.50 |
| r1_st_c1m | 72.18 / 39.94 | 72.30 / 40.61 | 59.92 / 37.12 | 59.94 / 37.12 |

# Secondary: visible references (markup ^ ~ [ ] ⟦ ⟧ deleted)

## test (1941 lines, 19279 raw reference words)

| recognizer | p0 | p6_pt | p6_es | p6_est |
|---|---|---|---|---|
| r0_medium | 48.30 / 30.55 | 59.95 / 33.54 | 47.99 / 30.49 | 48.00 / 30.49 |
| r1_st_c1m | 72.24 / 39.93 | 72.34 / 40.61 | 59.94 / 37.11 | 59.97 / 37.11 |

## Paired contrasts (A minus B, word-block bootstrap CI95; pages A won/tied/lost)

| set | A | B | WER A | WER B | ΔWER | CI95 | p | pages |
|---|---|---|---|---|---|---|---|---|
| test | r0_medium·p6_es | r0_medium·p0 | 47.90 | 48.18 | -0.28 | [-1.20, 0.65] | 0.5557 | 43/2/22 |
| test | r0_medium·p6_es | r0_medium·p6_pt | 47.90 | 59.90 | -12.00 | [-12.97, -11.00] | 0.0001 | 62/2/3 |
| test | r0_medium·p6_est | r0_medium·p0 | 47.91 | 48.18 | -0.27 | [-1.19, 0.66] | 0.5708 | 43/3/21 |
| test | r0_medium·p6_est | r0_medium·p6_es | 47.91 | 47.90 | +0.01 | [-0.02, 0.04] | 0.7295 | 3/60/4 |
| test | r0_medium·p6_pt | r0_medium·p0 | 59.90 | 48.18 | +11.72 | [10.89, 12.55] | 0.0001 | 4/2/61 |
| test | r1_st_c1m·p6_es | r0_medium·p6_es | 59.92 | 47.90 | +12.02 | [10.82, 13.21] | 0.0001 | 1/2/64 |
| test | r1_st_c1m·p6_es | r1_st_c1m·p0 | 59.92 | 72.18 | -12.26 | [-13.14, -11.40] | 0.0001 | 65/2/0 |
| test | r1_st_c1m·p6_es | r1_st_c1m·p6_pt | 59.92 | 72.30 | -12.38 | [-13.20, -11.56] | 0.0001 | 66/1/0 |
| test | r1_st_c1m·p6_est | r0_medium·p6_est | 59.94 | 47.91 | +12.03 | [10.84, 13.22] | 0.0001 | 1/2/64 |
| test | r1_st_c1m·p6_est | r1_st_c1m·p0 | 59.94 | 72.18 | -12.24 | [-13.11, -11.36] | 0.0001 | 65/1/1 |
| test | r1_st_c1m·p6_est | r1_st_c1m·p6_es | 59.94 | 59.92 | +0.03 | [-0.05, 0.11] | 0.6408 | 4/55/8 |
| test | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 72.30 | 72.18 | +0.12 | [-0.49, 0.73] | 0.7230 | 30/5/32 |

## Lexicon coverage of the visible reference tokens (%, description only)

| split | tokens | es | est | pt |
|---|---|---|---|---|
| test | 19099 | 92.07 | 92.07 | 81.20 |

## What P6 changes against P0 (reference words; description only)

| set | recognizer | decoder | words | fixed | broken | kept wrong | fix rate % | break rate % | insertions P0 → P6 |
|---|---|---|---|---|---|---|---|---|---|
| test | r0_medium | p6_pt | 19485 | 755 | 3094 | 8008 | 8.62 | 28.86 | 625 → 569 |
| test | r0_medium | p6_es | 19485 | 1705 | 1489 | 7058 | 19.46 | 13.89 | 625 → 786 |
| test | r0_medium | p6_est | 19485 | 1702 | 1488 | 7061 | 19.42 | 13.88 | 625 → 786 |
| test | r1_st_c1m | p6_pt | 19485 | 1335 | 1292 | 12327 | 9.77 | 22.19 | 402 → 468 |
| test | r1_st_c1m | p6_es | 19485 | 3046 | 511 | 10616 | 22.30 | 8.78 | 402 → 548 |
| test | r1_st_c1m | p6_est | 19485 | 3042 | 510 | 10620 | 22.27 | 8.76 | 402 → 550 |

## WER / CER per line language (%, line-level counts; description only)

| set | recognizer | decoder | language | lines | words | WER | CER |
|---|---|---|---|---|---|---|---|
| test | r0_medium | p0 | CA | 155 | 1713 | 106.42 | 82.12 |
| test | r0_medium | p0 | FR | 40 | 426 | 97.42 | 76.19 |
| test | r0_medium | p0 | IT | 14 | 136 | 118.38 | 106.27 |
| test | r0_medium | p0 | LA | 97 | 831 | 74.01 | 51.30 |
| test | r0_medium | p0 | SP | 1635 | 16379 | 62.79 | 45.12 |
| test | r0_medium | p6_pt | CA | 155 | 1713 | 108.00 | 80.60 |
| test | r0_medium | p6_pt | FR | 40 | 426 | 99.06 | 75.45 |
| test | r0_medium | p6_pt | IT | 14 | 136 | 120.59 | 103.36 |
| test | r0_medium | p6_pt | LA | 97 | 831 | 81.47 | 52.76 |
| test | r0_medium | p6_pt | SP | 1635 | 16379 | 72.06 | 46.99 |
| test | r0_medium | p6_es | CA | 155 | 1713 | 107.24 | 81.15 |
| test | r0_medium | p6_es | FR | 40 | 426 | 99.53 | 76.38 |
| test | r0_medium | p6_es | IT | 14 | 136 | 119.85 | 105.50 |
| test | r0_medium | p6_es | LA | 97 | 831 | 83.15 | 53.97 |
| test | r0_medium | p6_es | SP | 1635 | 16379 | 60.96 | 44.44 |
| test | r0_medium | p6_est | CA | 155 | 1713 | 107.30 | 81.16 |
| test | r0_medium | p6_est | FR | 40 | 426 | 99.53 | 76.38 |
| test | r0_medium | p6_est | IT | 14 | 136 | 119.85 | 105.50 |
| test | r0_medium | p6_est | LA | 97 | 831 | 83.15 | 53.97 |
| test | r0_medium | p6_est | SP | 1635 | 16379 | 60.97 | 44.44 |
| test | r1_st_c1m | p0 | CA | 155 | 1713 | 108.06 | 81.52 |
| test | r1_st_c1m | p0 | FR | 40 | 426 | 100.00 | 73.97 |
| test | r1_st_c1m | p0 | IT | 14 | 136 | 121.32 | 103.21 |
| test | r1_st_c1m | p0 | LA | 97 | 831 | 93.98 | 57.70 |
| test | r1_st_c1m | p0 | SP | 1635 | 16379 | 81.99 | 51.46 |
| test | r1_st_c1m | p6_pt | CA | 155 | 1713 | 108.58 | 79.90 |
| test | r1_st_c1m | p6_pt | FR | 40 | 426 | 99.30 | 73.27 |
| test | r1_st_c1m | p6_pt | IT | 14 | 136 | 121.32 | 100.00 |
| test | r1_st_c1m | p6_pt | LA | 97 | 831 | 94.22 | 58.50 |
| test | r1_st_c1m | p6_pt | SP | 1635 | 16379 | 81.76 | 51.26 |
| test | r1_st_c1m | p6_es | CA | 155 | 1713 | 107.47 | 79.73 |
| test | r1_st_c1m | p6_es | FR | 40 | 426 | 99.30 | 72.53 |
| test | r1_st_c1m | p6_es | IT | 14 | 136 | 120.59 | 101.07 |
| test | r1_st_c1m | p6_es | LA | 97 | 831 | 93.62 | 59.24 |
| test | r1_st_c1m | p6_es | SP | 1635 | 16379 | 69.67 | 48.00 |
| test | r1_st_c1m | p6_est | CA | 155 | 1713 | 107.53 | 79.73 |
| test | r1_st_c1m | p6_est | FR | 40 | 426 | 99.30 | 72.53 |
| test | r1_st_c1m | p6_est | IT | 14 | 136 | 120.59 | 101.07 |
| test | r1_st_c1m | p6_est | LA | 97 | 831 | 93.74 | 59.28 |
| test | r1_st_c1m | p6_est | SP | 1635 | 16379 | 69.68 | 48.00 |
