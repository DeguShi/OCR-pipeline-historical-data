#!/bin/bash
# Classify the disagreements between v6's output and the official GT on the 12 GT pages (tools/compare_references.py),
# from committed files only: the v6 page texts are records/postcorr/method_outputs/v6_gt12.json (pages[].text; its
# corpus WER is the 19.40% of the abstract). Run from the repository root: bash records/final_scores/notation_share/run.sh
set -euo pipefail
PY=${PY:-python}
OUT=records/final_scores/notation_share
T=$(mktemp -d)
$PY - "$T" <<'PY'
import json, sys, unicodedata
from pathlib import Path
out = Path(sys.argv[1])
gt = {int(unicodedata.normalize('NFC', p.name).split('.')[0]): p.name for p in Path('data/ground_truth').glob('*.txt')}
result = json.loads(Path('records/postcorr/method_outputs/v6_gt12.json').read_text(encoding='utf-8'))
print('corpus wer_norm', result['corpus']['wer_norm'])
for page in result['pages']:
    (out / gt[int(page['page'])]).write_text(page['text'], encoding='utf-8')
print('pages written', len(result['pages']))
PY
PYTHONPATH=. $PY tools/compare_references.py "$T" "$OUT/v6_vs_oficial.json" | tee "$OUT/v6_vs_oficial.txt"
sha256sum records/postcorr/method_outputs/v6_gt12.json tools/compare_references.py | tee "$OUT/inputs.sha256"
