import json, sys
from pathlib import Path
sys.path.insert(0, '/content/e22')
import os; os.chdir('/content/e22')
from ocr_pipeline.metrics import normalize
from rapidfuzz.distance import Levenshtein
D = Path('data_e22/germana/test'); O = Path('/content/e22/outputs/e22gm/dec/test/r0_medium/p0')
pages = json.loads((D / 'pages.json').read_text())
meta = {r['id']: r for r in map(json.loads, (D / 'lines.jsonl').open())}
hyp = json.loads((O / 'lines.json').read_text())
def wer(r, h):
    v = {}; a = [v.setdefault(w, len(v)) for w in r.split()]; b = [v.setdefault(w, len(v)) for w in h.split()]
    return len(Levenshtein.editops(a, b)), len(a)
rows = []
for p, ids in pages.items():
    refs = [normalize(meta[i]['reference'], False) for i in ids]; hs = [normalize(t, False) for t in hyp[p]]
    le = sum(wer(r, h)[0] for r, h in zip(refs, hs)); n = sum(len(r.split()) for r in refs)
    pe, _ = wer(' '.join(refs), ' '.join(hs))
    # shifted alignment: hyp k vs ref k+1 and k-1
    sp = sum(wer(r, h)[0] for r, h in zip(refs[1:], hs[:-1])); sm = sum(wer(r, h)[0] for r, h in zip(refs[:-1], hs[1:]))
    rows.append((int(p), len(ids), n, round(100*le/max(n,1),1), round(100*pe/max(n,1),1), sp, sm, le))
print('page lines words lineWER pageWER errs_hyp_k_vs_ref_k+1 errs_hyp_k+1_vs_ref_k errs_aligned')
for r in sorted(rows): print(*r)
raise SystemExit
p = sorted(pages, key=int)[0]
for i, t in list(zip(pages[p], hyp[p]))[:6]:
    print(repr(meta[i]['reference'][:90]), '||', repr(t[:90]), meta[i].get('language'))
print({k: v for k, v in meta[pages[p][0]].items() if k not in ('reference',)})
