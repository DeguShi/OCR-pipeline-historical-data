import json, re, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, '/content/e22fix/tools')
import e22_prepare_germana as g
FIX = Path('/content/gmfix/germana'); mn = json.loads((FIX / 'manifest.json').read_text())
srcs = {int(v[-4:]): k for k, v in mn['page_map'].items()}
x = g.stream_members(Path('/content/germana_dl/germana.tar.gz'), re.compile(r'GERMANA\.[1-7]\.tgz'), set(srcs), 'xcf')
print('page src npaths min_gap/pitch n_close(<0.5 pitch) x_starts_max r')
for s in sorted(x):
    _, props = g.properties(x[s], 26); paths = g.line_paths(props.get(25, b'\0' * 12))
    p = srcs[s]; c = mn['page_checks'][f'Mss-95_Im{s:04d}']
    ys = sorted(float(b[:, 1].mean()) for st, _ in paths for b in st if len(b))
    gaps = np.diff(ys) / c['pitch'] if len(ys) > 1 else np.array([9])
    x0 = [round(float(b[:, 0].min())) for st, _ in paths for b in st if len(b)]
    flag = '  <-' if gaps.min() < 0.5 or c['width_length_r'] is None or c['width_length_r'] < 0.5 else ''
    print(p, s, len(paths), round(float(gaps.min()), 2), int((gaps < 0.5).sum()), max(x0), c['width_length_r'], flag)
pages = json.loads((FIX / 'test/pages.json').read_text())
ln = {r['id']: r for r in map(json.loads, (FIX / 'test/lines.jsonl').open())}
out = Path('/content/view'); out.mkdir(exist_ok=True)
for p in ('41', '62'):
    for i in pages[p][:4]:
        Image.open(FIX / 'test/lines' / f'{i}.png').save(out / f'p{p}_{i}.png'); print(p, i, repr(ln[i]['reference'][:90]))
