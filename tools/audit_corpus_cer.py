"""Recount normalized character and word edits of a stored result.json without ocr_pipeline.metrics (normalization
re-implemented here: NFC, lowercase, punctuation to space; Levenshtein from rapidfuzz). Counts use the text stored in
the result (after any text rules); the raw lines file is also scored, for comparison.

  python tools/audit_corpus_cer.py --lines records/e20/eval/lines/heldout/r2_traprinq/pa.json \
      --result records/e20/eval/score/heldout/r2_traprinq/pa/oficial/result.json --references data/ground_truth
"""
import argparse
import json
import logging
import re
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

logger = logging.getLogger(__name__)
_PUNCT = re.compile(r'[^\w\s]')


def norm(text: str) -> str:
    return ' '.join(_PUNCT.sub(' ', unicodedata.normalize('NFC', text).lower()).split())


def reference(folder: Path, page: str) -> str:
    found = [p for p in folder.glob('*.txt') if unicodedata.normalize('NFC', p.name).split('.')[0] == page]
    if len(found) != 1:
        raise SystemExit(f'{len(found)} reference files for page {page} in {folder}')
    return found[0].read_text(encoding='utf-8')


def word_edits(ref: list[str], hyp: list[str]) -> int:
    vocab: dict[str, int] = {}
    return Levenshtein.distance([vocab.setdefault(w, len(vocab)) for w in ref],
                                [vocab.setdefault(w, len(vocab)) for w in hyp])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lines', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    lines = json.loads(args.lines.read_text(encoding='utf-8'))
    stored = {str(p['page']): p for p in json.loads(args.result.read_text())['pages']}
    totals = [0, 0, 0, 0]
    for page in sorted(lines, key=int):
        s = stored[page]
        ref, hyp = norm(reference(args.references, page)), norm(s['text'])  # the scored text (after any text rules)
        ce, we = Levenshtein.distance(ref, hyp), word_edits(ref.split(), hyp.split())
        raw = norm('\n'.join(lines[page]))
        logger.info('PAGE %s chars %d/%d (stored %s/%s) words %d/%d (stored %s/%s) | raw lines: chars %d, equal to '
                    'scored text: %s', page, ce, len(ref), s.get('norm_ce'), s.get('norm_rc'), we, len(ref.split()),
                    s.get('norm_we'), s.get('norm_rw'), Levenshtein.distance(ref, raw), raw == hyp)
        totals = [a + b for a, b in zip(totals, (ce, len(ref), we, len(ref.split())))]
    logger.info('CORPUS CER %.4f%% (%d/%d) WER %.4f%% (%d/%d)', 100 * totals[0] / totals[1], totals[0], totals[1],
                100 * totals[2] / totals[3], totals[2], totals[3])


if __name__ == '__main__':
    main()
