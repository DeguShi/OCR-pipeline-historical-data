"""E22 report: the grid (split x recognizer x decoder, normalized WER/CER), the planned paired contrasts, and, as a
description, the share of reference word tokens found in each dictionary's lexicon, from the folders written by
tools/run_e22.sh. Writes <run>/report/{grid.json,paired.json,coverage.json,report.md}.

  python tools/e22_report.py --run outputs/e22 --data data_e22/catmus_spa
"""
import argparse
import json
import logging
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)
_WORD = re.compile(r'[^\W\d_]+')


def tokens(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize('NFC', text).lower())


def lexicon_path(dict_name: str) -> Path | None:
    config = Path(f'configs/e22/r1_st_c1m_{dict_name}.json')
    if not config.is_file():
        return None
    path = Path(json.loads(config.read_text(encoding='utf-8'))['post']['period_lexicon'])
    return path if path.is_file() else None


def lexicon_words(path: Path) -> set[str]:
    return {unicodedata.normalize('NFC', line.split()[0]).lower() for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()}


def coverage(data: Path, dicts: list[str]) -> dict[str, dict[str, float]]:
    """Share of reference word tokens (visible references) present in each dictionary's lexicon, per split."""
    lexica = {d: lexicon_words(p) for d in dicts if (p := lexicon_path(d))}
    out = {}
    for refs in sorted(data.glob('*/references_visible')):
        words = [w for p in refs.glob('*.txt') for w in tokens(p.read_text(encoding='utf-8'))]
        out[refs.parent.name] = {'tokens': len(words), **{d: round(100 * sum(w in lex for w in words) / max(1, len(words)), 2)
                                                         for d, lex in lexica.items()}}
    return out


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


def corrections(run: Path) -> list[dict]:
    """Per split, recognizer and dictionary: reference words P6 fixed / broke against P0 (tools/correction_analysis.py)."""
    out = []
    for path in sorted((run / 'corrections').glob('*/*.json')):
        for label, c in json.loads(path.read_text(encoding='utf-8'))['runs'].items():
            out.append({'set': path.parent.name, 'recognizer': path.stem, 'decoder': label,
                        **{k: c[k] for k in ('words', 'fixed', 'broken', 'kept_wrong', 'fix_rate', 'break_rate',
                                             'ins_raw', 'ins_run')}})
    return out


def corrections_md(rows: list[dict]) -> list[str]:
    out = ['', '## What P6 changes against P0 (reference words; description only)', '',
           '| set | recognizer | decoder | words | fixed | broken | kept wrong | fix rate % | break rate % | '
           'insertions P0 → P6 |', '|---|---|---|---|---|---|---|---|---|---|']
    out += [f'| {r["set"]} | {r["recognizer"]} | {r["decoder"]} | {r["words"]} | {r["fixed"]} | {r["broken"]} | '
            f'{r["kept_wrong"]} | {r["fix_rate"]:.2f} | {r["break_rate"]:.2f} | {r["ins_raw"]} → {r["ins_run"]} |'
            for r in rows]
    return out


def languages_md(run: Path) -> list[str]:
    """WER / CER per line language (tools/e22_by_language.py, part lang), if that part ran."""
    files = sorted((run / 'by_language').glob('*/*.json'))
    if not files:
        return []
    out = ['', '## WER / CER per line language (%, line-level counts; description only)', '',
           '| set | recognizer | decoder | language | lines | words | WER | CER |', '|---|---|---|---|---|---|---|---|']
    for path in files:
        for label, langs in json.loads(path.read_text(encoding='utf-8')).items():
            out += [f'| {path.parent.name} | {path.stem} | {label} | {lang} | {c["lines"]} | {c["words"]} | '
                    f'{c["wer"]:.2f} | {c["cer"]:.2f} |' for lang, c in langs.items()]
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
    dicts = sorted({d.removeprefix('p6_') for recs in rows.values() for cells in recs.values() for d in cells} - {'p0'})
    cover = coverage(args.data, dicts)
    (out / 'coverage.json').write_text(json.dumps(cover, indent=1))
    lines = ['', '## Lexicon coverage of the visible reference tokens (%, description only)', '',
             '| split | tokens | ' + ' | '.join(dicts) + ' |', '|---|---|' + '---|' * len(dicts)]
    lines += [f'| {s} | {c["tokens"]} | ' + ' | '.join(f'{c.get(d, float("nan")):.2f}' for d in dicts) + ' |'
              for s, c in cover.items()]
    changes = corrections(args.run)
    (out / 'corrections.json').write_text(json.dumps(changes, indent=1))
    lines += corrections_md(changes) + languages_md(args.run)
    (out / 'report.md').write_text(markdown(rows, visible, pairs, sizes) + '\n'.join(lines) + '\n', encoding='utf-8')
    logger.info('COVERAGE %s', json.dumps(cover))
    for split, recs in rows.items():
        for rec, cells in recs.items():
            logger.info('GRID %s %s %s', split, rec, json.dumps(cells))
    for p in pairs:
        logger.info('PAIR %s %s - %s dWER %+.2f CI95 %s', p['set'], p['a'], p['b'], p['dwer'], p['ci95'])


if __name__ == '__main__':
    main()
