import hashlib, json, re, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
NEW = Path('/content/e22fix'); OLD = Path('/content/e22/data_e22/germana/test'); FIX = Path('/content/gmfix/germana')
def blob(p): b = p.read_bytes(); return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()
print('sha prep', blob(NEW / 'tools/e22_prepare_germana.py'), 'run_e22', blob(NEW / 'tools/run_e22.sh'))
t = subprocess.run(['/content/venv/bin/python', '-m', 'pytest', '-q', 'tests/test_e22_germana_order.py'], cwd=NEW, capture_output=True, text=True)
print('pytest', t.stdout[-400:], t.stderr[-300:])
if not (FIX / 'manifest.json').exists():
    p = subprocess.run(['/content/venv/bin/python', 'tools/e22_prepare_germana.py', '--archive', '/content/germana_dl/germana.tar.gz', '--out', str(FIX)], cwd=NEW, capture_output=True, text=True)
    print('prep', p.stdout[-500:], p.stderr[-800:])
sys.path.insert(0, str(NEW / 'tools'))
import e22_prepare_germana as g
mo = json.loads((OLD.parent / 'manifest.json').read_text()); mn = json.loads((FIX / 'manifest.json').read_text())
po = json.loads((OLD / 'pages.json').read_text()); pn = json.loads((FIX / 'test/pages.json').read_text())
lo = {r['id']: r for r in map(json.loads, (OLD / 'lines.jsonl').open())}
ln = {r['id']: r for r in map(json.loads, (FIX / 'test/lines.jsonl').open())}
print('pages equal', po == pn, 'lines', len(lo), len(ln), 'map equal', mo['page_map'] == mn['page_map'])
def r_of(base, meta, ids):
    rows = [meta[i] for i in ids]; crops = [np.asarray(Image.open(base / 'lines' / f'{i}.png')) for i in ids]
    return g.width_length_r(rows, crops)
print('page src pitch_old pitch_new r_old r_new crops_identical refs_identical')
low = []; same = 0
for p in sorted(pn, key=int):
    src = mn['page_map'][p]; co = mo['page_checks'][src]; cn = mn['page_checks'][src]
    ident = all((OLD / 'lines' / f'{i}.png').read_bytes() == (FIX / 'test/lines' / f'{i}.png').read_bytes() for i in pn[p])
    refs = [lo[i]['reference'] for i in po[p]] == [ln[i]['reference'] for i in pn[p]]
    ro = r_of(OLD, lo, po[p]); rn = cn['width_length_r']
    same += ident and refs
    if rn is None or rn < 0.5: low.append((p, src, rn))
    print(p, src[-6:], co['pitch'], cn['pitch'], ro, rn, ident, refs)
print('unchanged pages', same, 'of', len(pn), '| r_new < 0.5:', low)
print('languages', mn['splits']['test']['languages'], 'differ_txt', mn['splits']['test']['pages_differing_from_txt'])
x = g.stream_members(Path('/content/germana_dl/germana.tar.gz'), re.compile(r'GERMANA\.[1-7]\.tgz'), {15}, 'xcf')
_, props = g.properties(x[15], 26)
for strokes, pars in g.line_paths(props.get(25, b'\0' * 12)):
    o = g.reading_order(strokes); print('Im0015 strokes', len(strokes), 'already in reading order', o == list(range(len(strokes))))
out = Path('/content/diag_fix'); out.mkdir(exist_ok=True)
for i in pn['49'][:3] + pn['2'][:2]:
    Image.open(FIX / 'test/lines' / f'{i}.png').save(out / f'{i}.png'); print(i, repr(ln[i]['reference'][:80]))
