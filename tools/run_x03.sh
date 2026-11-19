#!/bin/bash
# X03: score Transkribus public models (PAGE XML exports, run by the user on their account) like every other system
# (vault/integracao/X03_transkribus_plan.md): character map (tools/charmap.py), the v6 text rules
# (configs/final_v6.json, as for V0), score_lines against both references on held-out and the Gemini reference on
# test10, then the E20 paired tests against R1·P6 (records/e20/eval).
#   bash tools/run_x03.sh NAME OUT ZIP...     NAME e.g. tk330493 (system name in the grid, decoder "htr")
set -euo pipefail
NAME=$1; OUT=$2; shift 2
PY=${PY:-python}
$PY -I tools/x03_transkribus.py --zips "$@" --out "$OUT/$NAME/extract"
EV=$OUT/merged; mkdir -p "$EV/score"
for s in heldout test10; do
  mkdir -p "$EV/score/$s/r1_st_c1m" && rm -rf "$EV/score/$s/r1_st_c1m/p6" && cp -r "records/e20/eval/score/$s/r1_st_c1m/p6" "$EV/score/$s/r1_st_c1m/"
  L=$OUT/$NAME/lines_$s.json
  $PY tools/charmap.py --input "$OUT/$NAME/extract/lines_$s.json" --out "$L"
  if [ $s = heldout ]; then
    for ref in oficial gemini; do
      d=data/ground_truth; [ $ref = gemini ] && d=data/ground_truth_gemini
      $PY tools/score_lines.py --lines "$L" --config configs/final_v6.json --references $d --out "$EV/score/$s/$NAME/htr/$ref"
    done
  else
    $PY tools/score_lines.py --lines "$L" --config configs/final_v6.json --images data/extra/teste/imagens \
        --references data/extra/teste/referencias --out "$EV/score/$s/$NAME/htr/gemini"
  fi
done
$PY - "$EV" "$NAME" "$OUT/$NAME" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, 'tools')
import e20_page_test, e20_report
ev, name, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rows = {k: v for k, v in e20_report.grid(ev).items() if k.startswith(name)}
pairs = [(('r1_st_c1m', 'p6'), (name, 'htr'))]
blocks = [e20_report.paired(ev, a, b, s, r) for a, b in pairs for s, sp in e20_report.SETS.items() for r in sp['refs']]
pages = [e20_page_test.compare(ev, a, b, s, r) for a, b in pairs for s, rs in e20_page_test.SETS.items() for r in rs]
(out / 'grid.json').write_text(json.dumps(rows, indent=1))
(out / 'paired.json').write_text(json.dumps(blocks, indent=1))
(out / 'paired_pages.json').write_text(json.dumps(pages, indent=1))
print('GRID', json.dumps(rows))
for b, p in zip(blocks, pages):
    print('PAIR', b['a'], 'vs', b['b'], b['set'], b['ref'], 'dWER', b['dwer'], 'CI95', b['ci95'], 'p_page', p['p_signflip_pages'])
EOF
