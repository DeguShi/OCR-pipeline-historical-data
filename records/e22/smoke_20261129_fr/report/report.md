# E22: normalized WER / CER (%), references as given (NFC)

## dev (372 lines, 2163 raw reference words)

| recognizer | p0 | p6_pt | p6_fr | p6_frt |
|---|---|---|---|---|
| r0_medium | 55.10 / 18.27 | 61.22 / 26.15 | 33.67 / 14.23 | 33.67 / 14.23 |
| r1_st_c1m | 84.69 / 44.04 | 78.57 / 41.54 | 63.27 / 36.15 | 63.27 / 36.15 |
| r3_mccatmus | 16.33 / 7.12 | 33.67 / 13.08 | 17.35 / 7.69 | 17.35 / 7.50 |

# Secondary: visible references (markup ^ ~ [ ] ⟦ ⟧ deleted)

## dev (372 lines, 2163 raw reference words)

| recognizer | p0 | p6_pt | p6_fr | p6_frt |
|---|---|---|---|---|
| r0_medium | 55.10 / 18.27 | 61.22 / 26.15 | 33.67 / 14.23 | 33.67 / 14.23 |
| r1_st_c1m | 84.69 / 44.04 | 78.57 / 41.54 | 63.27 / 36.15 | 63.27 / 36.15 |
| r3_mccatmus | 16.33 / 7.12 | 33.67 / 13.08 | 17.35 / 7.69 | 17.35 / 7.50 |

## Paired contrasts (A minus B, word-block bootstrap CI95; pages A won/tied/lost)

| set | A | B | WER A | WER B | ΔWER | CI95 | p | pages |
|---|---|---|---|---|---|---|---|---|
| dev | r0_medium·p6_fr | r0_medium·p0 | 33.67 | 55.10 | -21.43 | [-32.29, -12.24] | 0.0050 | 1/0/0 |
| dev | r0_medium·p6_fr | r0_medium·p6_pt | 33.67 | 61.22 | -27.55 | [-36.73, -18.37] | 0.0053 | 1/0/0 |
| dev | r0_medium·p6_frt | r0_medium·p0 | 33.67 | 55.10 | -21.43 | [-32.29, -12.24] | 0.0050 | 1/0/0 |
| dev | r0_medium·p6_frt | r0_medium·p6_fr | 33.67 | 33.67 | +0.00 | [0.00, 0.00] | 1.0000 | 0/1/0 |
| dev | r0_medium·p6_pt | r0_medium·p0 | 61.22 | 55.10 | +6.12 | [-4.00, 15.00] | 0.3404 | 0/0/1 |
| dev | r1_st_c1m·p6_fr | r0_medium·p6_fr | 63.27 | 33.67 | +29.59 | [13.00, 44.68] | 0.0169 | 0/0/1 |
| dev | r1_st_c1m·p6_fr | r1_st_c1m·p0 | 63.27 | 84.69 | -21.43 | [-31.92, -12.00] | 0.0048 | 1/0/0 |
| dev | r1_st_c1m·p6_fr | r1_st_c1m·p6_pt | 63.27 | 78.57 | -15.31 | [-22.45, -9.00] | 0.0048 | 1/0/0 |
| dev | r1_st_c1m·p6_frt | r0_medium·p6_frt | 63.27 | 33.67 | +29.59 | [13.00, 44.68] | 0.0169 | 0/0/1 |
| dev | r1_st_c1m·p6_frt | r1_st_c1m·p0 | 63.27 | 84.69 | -21.43 | [-31.92, -12.00] | 0.0048 | 1/0/0 |
| dev | r1_st_c1m·p6_frt | r1_st_c1m·p6_fr | 63.27 | 63.27 | +0.00 | [0.00, 0.00] | 1.0000 | 0/1/0 |
| dev | r1_st_c1m·p6_pt | r1_st_c1m·p0 | 78.57 | 84.69 | -6.12 | [-14.29, 0.00] | 0.2497 | 1/0/0 |
| dev | r3_mccatmus·p6_fr | r3_mccatmus·p0 | 17.35 | 16.33 | +1.02 | [-6.25, 8.00] | 1.0000 | 0/0/1 |
| dev | r3_mccatmus·p6_fr | r3_mccatmus·p6_pt | 17.35 | 33.67 | -16.33 | [-24.00, -9.18] | 0.0087 | 1/0/0 |
| dev | r3_mccatmus·p6_frt | r3_mccatmus·p0 | 17.35 | 16.33 | +1.02 | [-6.25, 8.00] | 1.0000 | 0/0/1 |
| dev | r3_mccatmus·p6_frt | r3_mccatmus·p6_fr | 17.35 | 17.35 | +0.00 | [0.00, 0.00] | 1.0000 | 0/1/0 |
| dev | r3_mccatmus·p6_pt | r3_mccatmus·p0 | 33.67 | 16.33 | +17.35 | [8.33, 26.00] | 0.0161 | 0/0/1 |

## Lexicon coverage of the visible reference tokens (%, description only)

| split | tokens | fr | frt | pt |
|---|---|---|---|---|
| dev | 2206 | 93.29 | 93.29 | 80.19 |
| test | 8161 | 93.80 | 93.80 | 80.96 |

## What P6 changes against P0 (reference words; description only)

| set | recognizer | decoder | words | fixed | broken | kept wrong | fix rate % | break rate % | insertions P0 → P6 |
|---|---|---|---|---|---|---|---|---|---|
| dev | r0_medium | p6_pt | 98 | 8 | 14 | 43 | 15.69 | 29.79 | 3 → 3 |
| dev | r0_medium | p6_fr | 98 | 24 | 3 | 27 | 47.06 | 6.38 | 3 → 3 |
| dev | r0_medium | p6_frt | 98 | 24 | 3 | 27 | 47.06 | 6.38 | 3 → 3 |
| dev | r1_st_c1m | p6_pt | 98 | 10 | 4 | 73 | 12.05 | 26.67 | 0 → 0 |
| dev | r1_st_c1m | p6_fr | 98 | 24 | 1 | 59 | 28.92 | 6.67 | 0 → 2 |
| dev | r1_st_c1m | p6_frt | 98 | 24 | 1 | 59 | 28.92 | 6.67 | 0 → 2 |
| dev | r3_mccatmus | p6_pt | 98 | 4 | 21 | 11 | 26.67 | 25.30 | 1 → 1 |
| dev | r3_mccatmus | p6_fr | 98 | 8 | 9 | 7 | 53.33 | 10.84 | 1 → 1 |
| dev | r3_mccatmus | p6_frt | 98 | 8 | 9 | 7 | 53.33 | 10.84 | 1 → 1 |
