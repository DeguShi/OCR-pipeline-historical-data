#!/bin/bash
# X04: the same photometric treatment of the recognition image in training AND reading (vault/integracao/
# X04_preprocessamento_treino_e_leitura_plan.md, records/x04/README.md). Variants (configs/x04/V.json, which differ
# from configs/final_v6.json only in rec.model and rec_ops): raw (control: the st_c1m recipe retrained on the same
# GPU type, measures the retrain noise), blue_illum (channel b + illumination), illum (illumination).
#   bash tools/run_x04.sh PART VARIANT OUT [DEVICE]
#   PART train  rebuild the 2,425 st_c1m lines with the variant's rec_ops (same polygons and labels), then the st_c1m
#               recipe (tools/run_e20.sh PART train: medium init, lr 1e-4, 20 epochs, augment, seed 42, batch 16,
#               16-mixed on a T4); weights -> models/finetuned/x04/x04_V.safetensors and OUT/V/
#   PART tune   tuning pages only (5 6 8 9 11 13 14 15 16): posteriors, P0, P6 (v6 post-correction), the 16-variant
#               P6 sweep (tools/p6_sweep.py), scored against the official GT. Nothing here reads a held-out/test page.
# Smoke: E20_EPOCHS=1 X04_TUNE=6 X04_SWEEP=0.
set -euo pipefail
PART=$1; V=$2; OUT=$3; DEV=${4:-cuda}
PY=${PY:-python}
CFG=configs/x04/$V.json; O=$OUT/$V; TUNE=${X04_TUNE:-5,6,8,9,11,13,14,15,16}
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
OPS=$($PY -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['rec_ops']))" "$CFG")
mkdir -p "$O"

case $PART in
train)
  $PY setup_pipeline.py --skip-install --config configs/e20/r0_medium.json  # medium init weights
  [ -f "$O/train/lines/select.json" ] || $PY tools/rebuild_training_lines.py --out "$O/train/lines" \
      --override "rec_ops=$OPS" 2>&1 | tee "$O/rebuild.log" | tail -3
  E20_TRAIN="x04_$V:medium:1e-4" PY=$PY bash tools/run_e20.sh train "$O" "$DEV"
  mkdir -p models/finetuned/x04
  cp "$O/train/x04_${V}_lr1e-4.safetensors" "models/finetuned/x04/x04_$V.safetensors"
  sha256sum "models/finetuned/x04/x04_$V.safetensors" | tee "$O/weights.sha256"
  ;;
tune)
  $PY setup_pipeline.py --skip-install --config "$CFG"
  /usr/bin/time -v $PY tools/export_posteriors.py --config "$CFG" --pages "$TUNE" --device "$DEV" --out "$O/tune/post" \
      2> "$O/time_export.txt" || { tail -20 "$O/time_export.txt"; exit 1; }
  $PY tools/greedy_lines.py --posteriors "$O/tune/post" --pages all --out "$O/tune/p0"
  $PY tools/score_lines.py --lines "$O/tune/p0/lines.json" --config "$CFG" --out "$O/tune/score/p0"
  $PY tools/postcorr_from_posteriors.py --config "$CFG" --posteriors "$O/tune/post" --pages all --out "$O/tune/p6"
  $PY tools/score_lines.py --lines "$O/tune/p6/lines.json" --config "$CFG" --no-rules --out "$O/tune/score/p6"
  if [ "${X04_SWEEP:-1}" = 1 ]; then
    $PY tools/p6_sweep.py --config "$CFG" --posteriors "$O/tune/post" --out "$O/tune/p6_sweep" --workers 2 --cpus 2
  fi
  $PY -c "
import json,sys
for d in ('p0','p6'):
    c=json.load(open(f'{sys.argv[1]}/tune/score/{d}/result.json'))['corpus']
    print('TUNE', sys.argv[2], d, round(100*c['wer_norm'],2), round(100*c['cer_norm'],2))" "$O" "$V"
  ;;
*) echo "unknown part $PART"; exit 1 ;;
esac
