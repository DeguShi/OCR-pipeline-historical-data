"""E21 report: the E20 grid and paired tests on the Livro de Atas (20 E19 eval pages, Gemini references).

Same tests as tools/e20_report.py (word-block bootstrap, block 10, 10k resamples, seed 42) and
tools/e20_page_test.py (exact page sign-flip + page bootstrap), on OUT/score/atas/REC/DEC/gemini of
tools/run_e21.sh. Pairs: R1·P6 against each competitor present, plus the E20 decomposition.

  python tools/e21_report.py --eval OUT --book BOOK --out OUT/report
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e20_page_test  # noqa: E402  (path set above)
import e20_report  # noqa: E402

logger = logging.getLogger(__name__)
PAGES = [3, 6, 7, 9, 14, 15, 16, 18, 21, 23, 28, 33, 35, 37, 38, 43, 45, 47, 48, 50]
OURS = ('r1_st_c1m', 'p6')
VERSUS = [('r4_traprinq', 'pa'), ('r4_traprinq', 'pa181'), ('r4_traprinq', 'p6'), ('r5_mccatmus', 'pa'),
          ('r5_mccatmus', 'pa181'), ('r1_st_c1m', 'pa'), ('r1_st_c1m', 'pa181'), ('r0_medium', 'p6')]
DECOMPOSE = [(('r4_traprinq', 'p6'), ('r4_traprinq', 'pa')), (('r1_st_c1m', 'pa'), ('r4_traprinq', 'pa')),
             (('r1_st_c1m', 'p0'), ('r4_traprinq', 'p0'))]


def pairs_present(rows: dict) -> list[tuple[tuple, tuple]]:
    pairs = [(OURS, b) for b in VERSUS] + DECOMPOSE
    return [(a, b) for a, b in pairs if '·'.join(a) in rows and '·'.join(b) in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--eval', type=Path, required=True, help='OUT of tools/run_e21.sh (holds score/atas/...)')
    parser.add_argument('--book', type=Path, required=True, help='book dir with images/ and references/')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    e20_report.SETS.clear()
    scored = e20_report.page_texts(args.eval / 'score/atas' / OURS[0] / OURS[1] / 'gemini')
    if sorted(scored) != PAGES:
        logger.warning('scored pages %s are not the 20 E19 eval pages (smoke run?)', sorted(scored))
    e20_report.SETS['atas'] = {'pages': sorted(scored), 'images': str(args.book / 'images'),
                               'refs': {'gemini': str(args.book / 'references')}}
    rows = e20_report.grid(args.eval)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'grid.json').write_text(json.dumps(rows, indent=1))
    pairs = pairs_present(rows)
    blocks = [e20_report.paired(args.eval, a, b, 'atas', 'gemini') for a, b in pairs]
    pages = [e20_page_test.compare(args.eval, a, b, 'atas', 'gemini') for a, b in pairs]
    (args.out / 'paired.json').write_text(json.dumps(blocks, indent=1))
    (args.out / 'paired_pages.json').write_text(json.dumps(pages, indent=1))
    for name, v in rows.items():
        logger.info('GRID %-22s %s', name, json.dumps(v))
    for r, p in zip(blocks, pages):
        logger.info('PAIR %-18s vs %-20s dWER %+6.2f CI95 %s p %.4f | pages %s p_page %s CI95_page %s', r['a'], r['b'],
                    r['dwer'], r['ci95'], r['p_signflip'], r['pages_won_tied_lost'], p['p_signflip_pages'],
                    p['ci95_page_bootstrap'])


if __name__ == '__main__':
    main()
