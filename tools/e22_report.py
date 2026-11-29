"""E22 report: the grid (split x recognizer x decoder, normalized WER/CER) and the planned paired contrasts, from the
folders written by tools/run_e22.sh. Writes <run>/report/{grid.json,paired.json,report.md}.

  python tools/e22_report.py --run outputs/e22 --data data_e22/catmus_spa
"""
import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def grid(run: Path, folder: str = 'score') -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    rows: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for result in sorted((run / folder).glob('*/*/*/result.json')):
        split, rec, dec = result.parts[-4:-1]
        corpus = json.loads(result.read_text())['corpus']
        rows.setdefault(split, {}).setdefault(rec, {})[dec] = {
            'wer': round(100 * corpus['wer_norm'], 2), 'cer': round(100 * corpus['cer_norm'], 2)}
    return rows


def paired(run: Path) -> list[dict]:
    out = []
    for path in sorted((run / 'pairs').glob('*/*.json')):
        r = json.loads(path.read_text())
        a, b = path.stem.split('__')
        out.append({'set': path.parent.name, 'a': a.replace('.', '·'), 'b': b.replace('.', '·'),
                    'wer_a': round(r['wer_a'], 2), 'wer_b': round(r['wer_b'], 2), 'dwer': round(r['dwer'], 2),
                    'ci95': r['ci95'], 'p_signflip': r['p_signflip'], 'pages_won_tied_lost': r['pages_won_tied_lost'],
                    'blocks': r['blocks']})
    return out


def split_sizes(data: Path) -> dict[str, dict[str, int]]:
    sizes = {}
    for pages in sorted(data.glob('*/pages.json')):
        lines = json.loads(pages.read_text(encoding='utf-8'))
        words = sum(len(p.read_text(encoding='utf-8').split()) for p in (pages.parent / 'references').glob('*.txt'))
        sizes[pages.parent.name] = {'pages': len(lines), 'lines': sum(len(v) for v in lines.values()), 'words': words}
    return sizes


def table(title: str, rows: dict, sizes: dict) -> list[str]:
    found = {d for recs in rows.values() for cells in recs.values() for d in cells}
    decs = [d for d in ('p0', 'p6_pt') if d in found] + sorted(found - {'p0', 'p6_pt'}, key=lambda d: (len(d), d))
    out = [f'# {title}', '']
    for split, recs in rows.items():
        size = sizes.get(split, {})
        out += [f'## {split} ({size.get("lines", "?")} lines, {size.get("words", "?")} raw reference words)', '',
                '| recognizer | ' + ' | '.join(decs) + ' |', '|---|' + '---|' * len(decs)]
        for rec, cells in recs.items():
            out.append(f'| {rec} | ' + ' | '.join(
                f'{cells[d]["wer"]:.2f} / {cells[d]["cer"]:.2f}' if d in cells else '—' for d in decs) + ' |')
        out.append('')
    return out


def markdown(rows: dict, visible: dict, pairs: list[dict], sizes: dict) -> str:
    out = table('E22: normalized WER / CER (%), references as given (NFC)', rows, sizes)
    out += table('Secondary: visible references (markup ^ ~ [ ] ⟦ ⟧ deleted)', visible, sizes)
    out += ['## Paired contrasts (A minus B, word-block bootstrap CI95; pages A won/tied/lost)', '',
            '| set | A | B | WER A | WER B | ΔWER | CI95 | p | pages |', '|---|---|---|---|---|---|---|---|---|']
    for p in pairs:
        out.append(f'| {p["set"]} | {p["a"]} | {p["b"]} | {p["wer_a"]:.2f} | {p["wer_b"]:.2f} | {p["dwer"]:+.2f} | '
                   f'[{p["ci95"][0]:.2f}, {p["ci95"][1]:.2f}] | {p["p_signflip"]:.4f} | '
                   f'{"/".join(map(str, p["pages_won_tied_lost"]))} |')
    return '\n'.join(out) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    rows, visible = grid(args.run), grid(args.run, 'score_visible')
    pairs, sizes = paired(args.run), split_sizes(args.data)
    out = args.run / 'report'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'grid.json').write_text(json.dumps({'given': rows, 'visible': visible}, indent=1))
    (out / 'paired.json').write_text(json.dumps(pairs, indent=1, ensure_ascii=False))
    (out / 'report.md').write_text(markdown(rows, visible, pairs, sizes), encoding='utf-8')
    for split, recs in rows.items():
        for rec, cells in recs.items():
            logger.info('GRID %s %s %s', split, rec, json.dumps(cells))
    for p in pairs:
        logger.info('PAIR %s %s - %s dWER %+.2f CI95 %s', p['set'], p['a'], p['b'], p['dwer'], p['ci95'])


if __name__ == '__main__':
    main()
