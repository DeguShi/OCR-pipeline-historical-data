#!/bin/bash
# E22 (records/e22/README.md): Spanish handwriting (CATMuS Modern, Spanish handwritten lines) read by recognizers and
# P6 frozen on the Portuguese book, with only the dictionary swapped (configs/e22/<rec>_<dict>.json).
#   bash tools/run_e22.sh PART OUT [DEVICE]
#   PART data    download CATMuS Modern, keep Spanish handwritten lines, pseudo-pages (tools/e22_prepare_catmus.py)
#   PART dict    build the Spanish lexicon + trigram LM by the Portuguese rule (Gutenberg es, authors born
#                1790-1875, alive after 1850): es_hist_gutenberg_w1 and, with the train transcriptions at weight 8,
#                es_hist_gutenberg_catmus8 (its LM only is used)
#   PART choose  input format per recognizer (bbox / baseline) by P0 CER on the dev (validation) split only
#   PART export  posteriors of dev and test with the chosen format
#   PART decode  P0 and P6 for every dictionary (E22_JOBS parallel processes, one thread each)
#   PART score   score every decode against the split's references (no text rules: they are off in configs/e22)
#   PART pairs   word-block bootstrap of the planned contrasts, then tools/e22_report.py
#   PART lang    description: WER / CER per line language (tools/e22_by_language.py; GERMANA tags its lines)
# E22_LANG=es (default: Spanish, gen_split dev/test/train) or fr (French 1800s handwriting, Hub dev/test documents;
# README amendment 2). Dictionaries: pt, $L and ${L}t (E22_DICTS restricts them, e.g. to "pt" before the Spanish or
# French dictionary exists). A smoke run sets E22_SPLITS and E22_PAGES=1 (records/colab_jobs/e22_launch.py).
set -euo pipefail
PART=$1; OUT=$2; DEV=${3:-cpu}
PY=${PY:-python}
L=${E22_LANG:-es}
SET=${E22_SET:-$L}  # germana: GERMANA (stage A2, amendment 4), read with the Spanish dictionaries
DEF_RECS="r0_medium r1_st_c1m r3_mccatmus"
case $SET in
  es) DEF_D=data_e22/catmus_spa; DEF_SPLITS="dev test train"; PREP=(); CAP=() ;;
  fr) DEF_D=data_e22/catmus_fra; DEF_SPLITS="dev test"; CAP=(--max-books 400 --sample-seed 0)
      PREP=(--language fra --century 18 --writing handwritten --split-col '' --splits dev test --text-split train) ;;
  germana) L=es; DEF_D=data_e22/germana; DEF_SPLITS=test; CAP=(); DEF_RECS="r0_medium r1_st_c1m" ;;
  *) echo "unknown E22_SET $SET"; exit 1 ;;
esac
D=${E22_DATA:-$DEF_D}
TEXT_D=${E22_TEXT_DATA:-data_e22/catmus_$([ $L = es ] && echo spa || echo fra)}  # train_text for the ${L}t LM
RECS=${E22_RECS:-$DEF_RECS}
DICTS=${E22_DICTS:-pt $L ${L}t}
SPLITS=${E22_SPLITS:-$DEF_SPLITS}
JOBS=${E22_JOBS:-2}
PAGES=${E22_PAGES:-all}
mkdir -p "$OUT"
# GERMANA has no dev split to choose on; baseline is the only format with a CTC matrix anyway (README note 2026-11-29)
line_type() { if [ "$SET" = germana ]; then echo baseline; return; fi
              $PY -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$OUT/line_type.json" "$1"; }
# the Spanish train split is evaluated without R3 (possibly trained on it) and without est (its LM holds that text)
runs_on() { [ "$1" != train ] || { [ "$2" != r3_mccatmus ] && [ "$2" != "${L}t" ]; }; }
# pages whose normalized reference holds at least one word in both reference sets. The others cannot be scored at
# the normalized level (WER divides by zero, the block bootstrap misaligns); French test has four pseudo-pages made
# only of ".." lines (README note 2026-11-29). They are listed in $OUT/excluded_pages_SPLIT.json, for every system.
scored_pages() {
  $PY - "$D/$1" "$OUT/excluded_pages_$1.json" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
from ocr_pipeline.data import discover
from ocr_pipeline.metrics import normalize
base, out = Path(sys.argv[1]), Path(sys.argv[2])
empty = {}
for refs in ('references', 'references_visible'):
    for page in discover(base / 'images', base / refs):
        if not normalize(page.reference_text(), False).split():
            empty.setdefault(page.number, []).append(refs)
keep = [n for n in sorted(int(k) for k in json.loads((base / 'pages.json').read_text())) if n not in empty]
out.write_text(json.dumps({'excluded': {str(k): v for k, v in sorted(empty.items())}, 'scored': keep}, indent=1))
print(','.join(map(str, keep)))
EOF
}

case $PART in
data)
  if [ "$SET" = germana ]; then
    $PY tools/e22_prepare_germana.py --archive "${E22_GERMANA:?set E22_GERMANA to germana.tar.gz}" --out "$D" \
        2>&1 | tee "$OUT/prepare.log" | tail -3
  else
    $PY tools/e22_prepare_catmus.py --out "$D" "${PREP[@]}" ${E22_PREP_ARGS:-} 2>&1 | tee "$OUT/prepare.log" | tail -8
  fi
  cp "$D/manifest.json" "$OUT/data_manifest.json"
  ;;
dict)
  # built once per VM (a smoke run builds them; the full run reuses them, the sha256 below shows they are the same)
  # www.gutenberg.org was down for maintenance on 2026-11-29; gutenberg.pglaf.org serves the same /cache/epub files
  # a pre-filled download cache (catalog + pg<id>.txt fetched elsewhere, E22_SOURCES) is used as is
  M=models/lexicon/${L}_hist_gutenberg
  SRC=${E22_SOURCES:-models/lexicon/sources/gutenberg_$L}
  common=(--language $L --born-min 1790 --born-max 1875 --alive-after 1850 "${CAP[@]}"
          --sources "$SRC" --mirror "${E22_MIRROR:-https://gutenberg.pglaf.org}")
  # E22_DUMP_REVISION: fill the cache from the HF Gutenberg dump (same rule and cap), then build from the cache only
  if [ -n "${E22_DUMP_REVISION:-}" ]; then
    mkdir -p "$SRC"
    $PY tools/fill_gutenberg_cache.py "${common[@]}" --dump-revision "$E22_DUMP_REVISION" 2>&1 \
      | tee "$OUT/fill_$L.log" | grep -E 'FILL|CHECK|books in'
    cp "$SRC/hf_fill.json" "$OUT/hf_fill_$L.json"
    common+=(--offline)
  fi
  [ -f ${M}_w1.ngrams.npz ] || \
    $PY tools/build_period_lexicon.py "${common[@]}" --out ${M}_w1.txt 2>&1 | tee "$OUT/dict_$L.log" | tail -3
  [ -f ${M}_catmus8.ngrams.npz ] || \
    $PY tools/build_period_lexicon.py "${common[@]}" --book-texts "$TEXT_D/train_text" --book-weight 8 \
      --out ${M}_catmus8.txt 2>&1 | tee "$OUT/dict_${L}t.log" | tail -3
  cp ${M}_w1.manifest.json ${M}_catmus8.manifest.json "$OUT/"
  sha256sum ${M}_w1.txt ${M}_w1.ngrams.npz ${M}_catmus8.ngrams.npz | tee "$OUT/dict.sha256"
  ;;
choose)
  for r in $RECS; do
    c=configs/e22/${r}_pt.json
    $PY setup_pipeline.py --skip-install --config "$c"
    for lt in ${E22_FORMATS:-baseline}; do  # bbox: kraken gives no CTC matrix for it (README note 2026-11-29)
      W=$OUT/choose/$r/$lt
      $PY tools/export_line_posteriors.py --config "$c" --data "$D/dev" --pages "$PAGES" --line-type $lt \
          --device "$DEV" --out "$W/post"
      $PY tools/greedy_lines.py --posteriors "$W/post" --out "$W/p0"
      $PY tools/score_lines.py --lines "$W/p0/lines.json" --config "$c" --images "$D/dev/images" \
          --references "$D/dev/references" --out "$W/score"
    done
  done
  $PY - "$OUT" "${E22_FORMATS:-baseline}" $RECS <<'EOF'
import json, sys
from pathlib import Path
out, formats, recs = Path(sys.argv[1]), sys.argv[2].split(), sys.argv[3:]
cer = {r: {lt: json.loads((out / 'choose' / r / lt / 'score/result.json').read_text())['corpus']['cer_norm']
           for lt in formats} for r in recs}
choice = {r: min(c, key=c.get) for r, c in cer.items()}
(out / 'line_type.json').write_text(json.dumps(choice, indent=1))
(out / 'line_type_cer.json').write_text(json.dumps(cer, indent=1))
for r in recs:
    print('CHOOSE', r, {k: round(100 * v, 2) for k, v in cer[r].items()}, '->', choice[r])
EOF
  ;;
export)
  for r in $RECS; do
    c=configs/e22/${r}_pt.json; lt=$(line_type "$r")
    $PY setup_pipeline.py --skip-install --config "$c"
    for s in $SPLITS; do
      runs_on "$s" "$r" || continue
      $PY tools/export_line_posteriors.py --config "$c" --data "$D/$s" --pages "$PAGES" --line-type "$lt" \
          --device "$DEV" --out "$OUT/post/$s/$r"
    done
  done
  ;;
decode)
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  for s in $SPLITS; do for r in $RECS; do
    runs_on "$s" "$r" || continue
    $PY tools/greedy_lines.py --posteriors "$OUT/post/$s/$r" --out "$OUT/dec/$s/$r/p0"
  done; done
  for s in $SPLITS; do for r in $RECS; do for d in $DICTS; do
    if runs_on "$s" "$r" && runs_on "$s" "$d"; then echo "$s $r $d"; fi
  done; done; done \
    | xargs -P "$JOBS" -L1 bash -c '
      s=$0; r=$1; d=$2; W='"$OUT"'/dec/$s/$r/p6_$d
      [ -f "$W/lines.json" ] && exit 0
      SECONDS=0
      '"$PY"' tools/postcorr_from_posteriors.py --config configs/e22/${r}_$d.json --posteriors '"$OUT"'/post/$s/$r \
          --out "$W" > "$W.log" 2>&1 || { echo "FAILED $s $r $d"; tail -5 "$W.log"; exit 1; }
      echo "DECODED $s $r p6_$d ${SECONDS}s"'
  ;;
score)
  # primary: references as given (NFC); secondary: visible references (markup ^ ~ [ ] ⟦ ⟧ deleted), no pairs
  for s in $SPLITS; do sp=$(scored_pages "$s"); for r in $RECS; do
    runs_on "$s" "$r" || continue
    for ref in references:score references_visible:score_visible; do
      $PY tools/score_lines.py --lines "$OUT/dec/$s/$r/p0/lines.json" --config "configs/e22/${r}_pt.json" \
          --pages "$sp" --images "$D/$s/images" --references "$D/$s/${ref%%:*}" --out "$OUT/${ref##*:}/$s/$r/p0"
      for d in $DICTS; do
        [ -f "$OUT/dec/$s/$r/p6_$d/lines.json" ] || continue
        $PY tools/score_lines.py --lines "$OUT/dec/$s/$r/p6_$d/lines.json" --config "configs/e22/${r}_$d.json" \
            --no-rules --pages "$sp" --images "$D/$s/images" --references "$D/$s/${ref%%:*}" \
            --out "$OUT/${ref##*:}/$s/$r/p6_$d"
      done
    done
  done; done
  ;;
pairs)
  for s in $SPLITS; do
    pages=$PAGES  # a smoke run decodes a page subset
    [ "$pages" = all ] && pages=$(scored_pages "$s")
    {
      for r in $RECS; do
        echo "$r/p6_$L $r/p0"; echo "$r/p6_$L $r/p6_pt"; echo "$r/p6_${L}t $r/p6_$L"; echo "$r/p6_${L}t $r/p0"
        echo "$r/p6_pt $r/p0"
      done
      echo "r1_st_c1m/p6_${L}t r0_medium/p6_${L}t"; echo "r1_st_c1m/p6_$L r0_medium/p6_$L"
    } | while read -r a b; do
      [ -f "$OUT/score/$s/$a/result.json" ] && [ -f "$OUT/score/$s/$b/result.json" ] || continue
      name="${a//\//.}__${b//\//.}"
      $PY tools/block_bootstrap.py --a "$OUT/score/$s/$a" --b "$OUT/score/$s/$b" --pages "$pages" \
          --images "$D/$s/images" --references "$D/$s/references" --out "$OUT/pairs/$s/$name.json"
    done
    # description: reference words each dictionary's P6 fixes / breaks against the recognizer's own P0
    for r in $RECS; do
      runs=(); labels=()
      for d in pt $L ${L}t; do
        [ -f "$OUT/score/$s/$r/p6_$d/result.json" ] && { runs+=("$OUT/score/$s/$r/p6_$d"); labels+=("p6_$d"); }
      done
      [ ${#runs[@]} -gt 0 ] && [ -f "$OUT/score/$s/$r/p0/result.json" ] || continue
      mkdir -p "$OUT/corrections/$s"
      $PY tools/correction_analysis.py --raw "$OUT/score/$s/$r/p0" --runs "${runs[@]}" --labels "${labels[@]}" \
          --pages "$pages" --images "$D/$s/images" --references "$D/$s/references" --out "$OUT/corrections/$s/$r.json" \
          > /dev/null
    done
  done
  $PY tools/e22_report.py --run "$OUT" --data "$D"
  ;;
lang)
  # description: WER / CER per line language (GERMANA's tags; one group "all" where lines carry none)
  for s in $SPLITS; do for r in $RECS; do
    runs=(); labels=()
    for d in p0 p6_pt p6_$L p6_${L}t; do
      [ -f "$OUT/dec/$s/$r/$d/lines.json" ] && { runs+=("$OUT/dec/$s/$r/$d"); labels+=("$d"); }
    done
    [ ${#runs[@]} -gt 0 ] || continue
    $PY tools/e22_by_language.py --data "$D/$s" --runs "${runs[@]}" --labels "${labels[@]}" \
        --out "$OUT/by_language/$s/$r.json"
  done; done
  $PY tools/e22_report.py --run "$OUT" --data "$D"  # the report gains the per-language table
  ;;
*) echo "unknown part $PART"; exit 1 ;;
esac
