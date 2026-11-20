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
eval)  # once, only for the variant frozen in records/x04/frozen.json: held-out (7, 10, 12; both references) and
  # test10 (Gemini), P0 and P6, scored as E20 (character map, then score_lines), then the E20 paired tests of
  # this variant's P6 against R1·P6 (records/e20/eval/score)
  sel=$($PY -c "import json; print(json.load(open('records/x04/frozen.json'))['selected'])")
  [ "$sel" = "$V" ] || { echo "variant $V is not the frozen one ($sel)"; exit 1; }
  $PY setup_pipeline.py --skip-install --config "$CFG"
  E=$O/eval; mkdir -p "$E"
  for s in heldout test10; do
    if [ $s = heldout ]; then sa=(--pages 7,10,12); else sa=(--pages all --images data/extra/teste/imagens --references data/extra/teste/referencias); fi
    $PY tools/export_posteriors.py --config "$CFG" "${sa[@]}" --device "$DEV" --out "$E/post/$s"
    $PY tools/greedy_lines.py --posteriors "$E/post/$s" --pages all --out "$E/raw/$s/p0"
    $PY tools/postcorr_from_posteriors.py --config "$CFG" --posteriors "$E/post/$s" --pages all --out "$E/raw/$s/p6"
    for d in p0 p6; do
      mkdir -p "$E/lines/$s"
      $PY tools/charmap.py --input "$(ls "$E/raw/$s/$d"/lines.json "$E/raw/$s/$d"/*/lines.json 2>/dev/null | head -1)" --out "$E/lines/$s/$d.json"
      rules=(); [ $d = p6 ] && rules=(--no-rules)
      if [ $s = heldout ]; then
        $PY tools/score_lines.py --lines "$E/lines/$s/$d.json" --config "$CFG" "${rules[@]}" --references data/ground_truth --out "$E/score/$s/x04_$V/$d/oficial"
        $PY tools/score_lines.py --lines "$E/lines/$s/$d.json" --config "$CFG" "${rules[@]}" --references data/ground_truth_gemini --out "$E/score/$s/x04_$V/$d/gemini"
      else
        $PY tools/score_lines.py --lines "$E/lines/$s/$d.json" --config "$CFG" "${rules[@]}" --images data/extra/teste/imagens --references data/extra/teste/referencias --out "$E/score/$s/x04_$V/$d/gemini"
      fi
    done
    mkdir -p "$E/score/$s/r1_st_c1m" && rm -rf "$E/score/$s/r1_st_c1m/p6" && cp -r "records/e20/eval/score/$s/r1_st_c1m/p6" "$E/score/$s/r1_st_c1m/"
  done
  $PY - "$E" "x04_$V" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, 'tools')
import e20_page_test, e20_report
ev, name = Path(sys.argv[1]), sys.argv[2]
rows = e20_report.grid(ev)
pairs = [((name, 'p6'), ('r1_st_c1m', 'p6'))]
blocks = [e20_report.paired(ev, a, b, s, r) for a, b in pairs for s, sp in e20_report.SETS.items() for r in sp['refs']]
pages = [e20_page_test.compare(ev, a, b, s, r) for a, b in pairs for s, rs in e20_page_test.SETS.items() for r in rs]
(ev / 'grid.json').write_text(json.dumps(rows, indent=1))
(ev / 'paired.json').write_text(json.dumps(blocks, indent=1))
(ev / 'paired_pages.json').write_text(json.dumps(pages, indent=1))
for k, v in rows.items():
    print('EVAL', k, json.dumps(v))
for b, p in zip(blocks, pages):
    print('PAIR', b['a'], 'vs', b['b'], b['set'], b['ref'], 'dWER', b['dwer'], 'CI95', b['ci95'], 'p_block', b['p_signflip'],
          '| pages', p['won_tied_lost'], 'p_page', p['p_signflip_pages'], 'CI95_page', p['ci95_page_bootstrap'])
EOF
  ;;
*) echo "unknown part $PART"; exit 1 ;;
esac
