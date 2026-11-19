#!/bin/bash
# E21: the E20 system grid on the Livro de Atas (second book, unseen clerk), every configuration frozen on book 1
# (vault/integracao/E21_grade_livro_atas_plan.md). Nothing is tuned on this book.
#   bash tools/run_e21.sh PART BOOK OUT [DEVICE]
#   BOOK   the E19 run-2 book dir (images/, references/, manifest.json), crop v1: the book of the E19 numbers.
#   PART export   posteriors of the 20 E19 eval pages for every recognizer in E21_RECS (configs of tools/run_e20.sh).
#   PART decode   P0, PA (records/e20/select/frozen.json), PA181 (X02 frozen, R1/R4/R5 only) and P6
#                 (records/e20/select/REC/p6/config.json), character map, score against the Gemini references.
#   PART report   grid + paired tests (tools/e21_report.py).
# Smoke: E21_PAGES=3 E21_RECS="r1_st_c1m r4_traprinq" E21_DECODERS="p0 pa p6".
set -euo pipefail
PART=$1; BOOK=$2; OUT=$3; DEV=${4:-cpu}
PY=${PY:-python}; DPY=${DPY:-python}
PAGES=${E21_PAGES:-3,6,7,9,14,15,16,18,21,23,28,33,35,37,38,43,45,47,48,50}  # E19 eval split, drawn before any OCR
RECS=${E21_RECS:-r0_medium r1_st_c1m r2_traprinq r3_mccatmus r4_traprinq r5_mccatmus}
DECODERS=${E21_DECODERS:-p0 pa pa181 p6}
declare -A CONF=([r0_medium]=configs/e20/r0_medium.json [r1_st_c1m]=configs/final_v6.json
                 [r2_traprinq]=configs/e20/r2_traprinq.json [r3_mccatmus]=configs/e20/r3_mccatmus.json
                 [r4_traprinq]=configs/e20/r4_traprinq.json [r5_mccatmus]=configs/e20/r5_mccatmus.json)
F20=records/e20/select/frozen.json; F02=records/x02/run_20261119/select/frozen_x02.json

for f in records/training/st_c1m/labels_r1/lines.jsonl "$F20" "$F02" "$BOOK/manifest.json"; do
  [ -f "$f" ] || { echo "missing input: $f"; exit 1; }
done

pa_args() {  # pa_args FROZEN REC KEY -> LM, corpus and decoder parameters, one line
  $PY -c "import json,sys; p=json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]]['params']; m={'kn3_w1':'outputs/lm/kn3_w1.bin outputs/lm/period_w1.txt','kn3_w4b8':'outputs/lm/kn3_w4b8.bin outputs/lm/period_w4_livro78.txt'}; print(m[p['lm']], p['alpha'], p['beta'], p['unk'], p['beam'], p['beam_prune_logp'], p['token_min_logp'])" "$@"
}

decode_one() {  # decode_one REC DECODER: one frozen decode of the exported posteriors, character map, score
  local r=$1 d=$2 P=$OUT/post/$1 W=$OUT/raw/$1/$2 L=$OUT/lines/$1 lm corpus a b unk beam bp tm
  mkdir -p "$L"; rm -rf "$W"
  case $d in
    p0) $PY tools/greedy_lines.py --posteriors "$P" --pages all --out "$W" ;;
    pa|pa181)
      if [ $d = pa ]; then read -r lm corpus a b unk beam bp tm < <(pa_args "$F20" "$r" PA)
      else read -r lm corpus a b unk beam bp tm < <(pa_args "$F02" "$r" PA181); fi
      $DPY -I tools/baseline_pyctcdecode.py --posteriors "$P" --pages all --lm "$lm" --corpus "$corpus" --alpha "$a" \
          --beta "$b" --unk "$unk" --beam "$beam" --beam-prune-logp "$bp" --token-min-logp "$tm" --workers 2 --out "$W" ;;
    p6) $PY tools/postcorr_from_posteriors.py --config "records/e20/select/$r/p6/config.json" --posteriors "$P" \
            --pages all --out "$W" ;;
  esac
  $PY tools/charmap.py --input "$(ls "$W"/lines.json "$W"/*/lines.json 2>/dev/null | head -1)" --out "$L/$d.json"
  local cfg=${CONF[$r]} rules=()
  [ $d = p6 ] && { cfg=records/e20/select/$r/p6/config.json; rules=(--no-rules); }
  $PY tools/score_lines.py --lines "$L/$d.json" --config "$cfg" "${rules[@]}" --images "$BOOK/images" \
      --references "$BOOK/references" --out "$OUT/score/atas/$r/$d/gemini"
  echo "DECODED $r $d"
}

case $PART in
export)
  for r in $RECS; do
    [ -f "$OUT/post/$r/done" ] && continue
    $PY setup_pipeline.py --skip-install --config "${CONF[$r]}"
    /usr/bin/time -v $PY tools/export_posteriors.py --config "${CONF[$r]}" --pages "$PAGES" --images "$BOOK/images" \
        --references "$BOOK/references" --cache "$OUT/cache" --device "$DEV" --out "$OUT/post/$r" \
        2> "$OUT/time_export_$r.txt" || { tail -20 "$OUT/time_export_$r.txt"; exit 1; }
    grep -E 'Elapsed|Maximum resident' "$OUT/time_export_$r.txt" | sed "s/^/  export $r /"
    touch "$OUT/post/$r/done"
  done
  ;;
decode)
  jobs_=()
  for r in $RECS; do for d in $DECODERS; do
    [ $d = pa181 ] && ! $PY -c "import json,sys; sys.exit(sys.argv[2] not in json.load(open(sys.argv[1])))" "$F02" "$r" && continue
    jobs_+=("$r $d")
  done; done
  for j in "${jobs_[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "${E21_WORKERS:-1}" ]; do wait -n; done
    decode_one $j > "$OUT/log_decode_$(echo $j | tr ' ' _).txt" 2>&1 &
  done
  wait
  $PY -c "
import json,sys,pathlib
for p in sorted(pathlib.Path(sys.argv[1]).glob('*/*/*/*/result.json')):
    c=json.loads(p.read_text())['corpus']; print('EVAL', *p.parts[-5:-1], round(100*c['wer_norm'],2), round(100*c['cer_norm'],2))" "$OUT/score"
  ;;
report)
  $PY tools/e21_report.py --eval "$OUT" --book "$BOOK" --out "$OUT/report"
  ;;
*) echo "unknown part $PART"; exit 1 ;;
esac
