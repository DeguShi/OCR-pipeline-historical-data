# X04 — the same recognition-image treatment in training and reading

Written before the run (2026-11-19).

**Question.** Does a photometric treatment of the recognition image, applied both when the st_c1m lines are cut for
training and when pages are read, improve the recognizer? So far treatments were tested only at reading time, on
models trained on the raw image (E13; PT paper appendix): at most about 1 point with the published medium, and the
v6 search chose the raw image for the adapted recognizer. That train/read mismatch favours the raw image almost by
construction.

**Decision it changes.** If a variant wins, v7 = st_c1m retrained on the treated image. If not, one ablation line in
the paper closes the question.

**Design.** `tools/run_x04.sh` (train / tune), `configs/x04/{raw,blue_illum,illum}.json` (each differs from
`configs/final_v6.json` only in `rec.model` and `rec_ops`), `tools/rebuild_training_lines.py --override rec_ops=...`
(photometric only, so the 2,425 lines, polygons and labels are unchanged and the rebuild check still applies).
- **raw**, the control: the st_c1m recipe retrained on a T4. st_c1m itself was trained on an L4 in bf16; the T4 has
  no bf16 (16-mixed, as R4/R5 in E20). The treated variants are compared with **this control, not with st_c1m**,
  and raw − st_c1m is reported as the retrain noise (seed fixed, GPU and precision changed).
- **blue_illum**: channel b + illumination (sigma 25), the best reading-time chain of E13 with the medium (greedy WER
  54.29 vs 61.34 for no operation).
- **illum**: illumination alone (E13: 55.25). This replaces "mild contrast" in the vault plan of 2026-11-19: in
  E13, contrast 1.4 on top of illumination gave nothing (55.42), while illumination carried the gain.
- Recipe for all: medium init, lr 1e-4, 20 epochs, augment, seed 42, batch 16, best checkpoint by kraken's
  validation split (as st_c1m).
- Selection on the 9 tuning pages only, against the official GT: P0, P6 (v6 post-correction) and the 16 P6
  variants of `tools/p6_sweep.py`. Frozen before any held-out or test page is decoded.

**Success criterion.** A variant becomes v7 only if its tuning WER (P6) is below the control's by more than
|control − st_c1m| (19.64, E20 R1·P6 tuning), **and** held-out against the official GT does not get worse. Then
test10 with the paired block bootstrap and the page test against R1·P6. Report whatever the outcome.

**Cost estimate.** One T4 session per variant on the free account: st_c1m took 45 min on an L4; expect ~1.5–2 h
on a T4 per variant, plus ~30 min CPU for the tuning sweep. Smoke first (1 epoch, tuning page 6, no sweep).

**Where outputs go.** Weights to the HF model repo (`x04/`), not git; logs, select.json, scores here.

### 2026-11-19 — smoke test (no X04 result)

Free Colab T4, code d1f0a8e (+ 85f502a, the tensorboard pin; the first smoke died at `ketos train`: "tensorboard
logger needs the `tensorboard` package"). Variant raw, 1 epoch, tuning page 6, no sweep. The rebuild check passed
(2,425 of 2,532 lines kept, 78 pages, 96,248 characters, as `select_gem_r1.json`). Batch 16 ran out of memory on the
T4; the runner fell back to batch 8 with 2-step gradient accumulation (effective batch 16, as R4/R5 in E20).
Wall time: rebuild + compile ~1.5 min, **one epoch ~9.5 min**, tune 68 s. One-epoch scores on page 6 (official GT,
WER/CER): P0 65.13 / 27.46, P6 32.31 / 14.04 (a pipeline check only).

**Consequence for the plan.** 20 epochs ≈ 3.2 h per variant on a T4, ≈ 9.5 h for the three, past what one free
session reliably lasts (the recipe trains a fixed 20 epochs, no resume). st_c1m took 45 min on an L4 in bf16.
Outputs: `outputs/x04_colab_smoke/` (git-ignored; train.arrow and the 1-epoch weights left out on purpose). Deleted
locally on 2026-11-24 with `outputs/x04_colab_full/`; both are in `gdrive:OCR-backup-20261118/x04_20261124/`
(`x04_outputs_20261124.tar.gz`, md5 e799fd6669844bc4c5d6752c9e1a5e14, with a per-file sha256 manifest).

### 2026-11-19 — decision: Colab Pro L4, bf16-mixed (user approval for this job)

The three variants run in one sequential job on a Pro L4 with `--precision bf16-mixed`, the GPU and precision of
st_c1m (`tools/run_e20.sh` now takes `E20_PRECISION`, `E20_TRAIN_WORKERS`, `E20_THREADS`; the E20 default stays
16-mixed / 2 / 2). With the GPU and precision of st_c1m, raw − st_c1m measures the retrain noise alone (same
seed, lines and recipe); the treated variants are still compared with raw. Smoke again on the L4 first (1 epoch,
page 6). Expected: ~45 min per variant (st_c1m on an L4) + tune.

### 2026-11-20 — L4 smoke, then full launch

Colab Pro L4 (12 vCPU), code a7c1768, bf16-mixed, loader workers 8 / threads 12 (as st_c1m), batch 16 fits (no
fallback). One epoch: 5:12 for the first, the same warm-up as st_c1m's first epoch (5:24; its later epochs 1:55), so
~45 min per variant is expected. One-epoch page-6 scores (pipeline check only): P0 64.10 / 26.77, P6 29.23 / 12.73.
A first L4 session was lost before it ran: a Colab CLI command under the free account pruned the pro session from the
shared local `sessions.json` (the CLI prunes local sessions it cannot see under the current account), after which the
VM went unpolled and was released. Pro commands now run with a separate HOME (own token and session file).
Full job launched 2026-11-20 ~00:40: raw, blue_illum, illum in sequence, each train + tune (with the P6 sweep).

## 2026-11-20 — result

**Runs.** Colab Pro L4, bf16-mixed, batch 16, code a7c1768 (train/tune) and 2e4e77b (eval); one sequential job,
each variant ~40 min training + ~40 min tuning (P6 sweep with 2 workers), eval 10 min. Units: 13.06 (190.46 →
177.40), including the first L4 session lost before it ran. Records: `run_20261120/` (logs, environments, tool SHAs,
rebuild checks, tuning scores and sweeps, the illum eval with lines and scores). Weights not in git: HF model repo
`x04/x04_{raw,blue_illum,illum}.safetensors` (uploaded 2026-11-24; sha256 in `setup_pipeline.py` and each
`weights.sha256`), fetched by `setup_pipeline.py --config configs/x04/V.json`.

**Tuning pages** (9 pages, official GT, WER / CER; validation accuracy is kraken's best checkpoint):

| model | P0 | P6 | val. acc. |
|---|---|---|---|
| st_c1m (E16, L4 bf16) | — | 19.64 / 5.57 | — |
| raw (control, same recipe, L4 bf16) | 35.21 / 10.57 | 20.82 / 6.53 | 0.9592 |
| blue_illum | 31.38 / 8.50 | 19.70 / 5.66 | 0.9598 |
| illum | 31.32 / 8.65 | **19.53 / 5.51** | 0.9601 |

No P6 sweep variant was accepted for any model (`final_overrides.json`: chosen []).

- **Retrain noise.** The control, with the seed, lines, recipe, GPU type and precision of st_c1m, errs 1.18 WER
  points more than st_c1m on the tuning pages. One retrain gives one draw of this noise, not its spread.
- **Treatment.** Both treated variants read better greedily than the control (P0 −3.83 and −3.89 points); after P6
  the gap is 1.12 (blue_illum) and 1.29 (illum). Only illum passes the threshold of 1.18, by 0.11.
- **Frozen:** illum (`frozen.json`), before any held-out or test page was decoded with an X04 model.

**Evaluation of illum, once** (difference = illum·P6 minus R1·P6 from E20; word-block CI95; exact page sign-flip p):

| set / reference | illum·P6 | R1·P6 | difference | block CI95 | page CI95 | pages won/tied/lost |
|---|---|---|---|---|---|---|
| held-out / official (\RH) | 17.64 | 18.74 | −1.10 | [−2.21, −0.31] | [−1.66, −0.42] | 3/0/0 (p 0.25) |
| held-out / Gemini | 6.02 | 6.33 | −0.30 | [−1.35, 0.75] | [−1.60, 0.44] | 1/1/1 |
| test10 / Gemini | 3.67 | 3.49 | +0.18 | [−0.40, 0.75] | [−0.14, 0.51] | 3/3/4 (p 0.47) |

**Against the criterion.** illum meets both parts: tuning P6 below the control by more than the measured noise, and
held-out against the official GT not worse (lower by 1.10; three pages, so the page test cannot reach p < 0.25). On
test10, illum and R1·P6 are not distinguishable. By the rule written before the run, illum qualifies as v7.

**Reading.** The consistent part is greedy reading: the treated image lowers tuning P0 by about 4 points against
the control. After P6 the differences between models (st_c1m, control, treated) are of the size of the measured
retrain noise, and on the test pages illum does not differ from v6. Whether to adopt illum as the main recognizer
is left to the author: it changes the paper's main system for a gain that the test set does not show.

**Also useful elsewhere.** A retrain of the same recipe moved tuning WER by 1.18 points; differences of about one
point between single trained recognizers (e.g. R1 vs R4 on held-out in E20) are within that.
