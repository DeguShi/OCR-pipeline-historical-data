"""E22 description (no test): normalized WER / CER per line language, for each decoder run of one recognizer. GERMANA
lines carry a language tag (SP, CA, LA, FR, IT); a split without tags is reported as one group "all". Errors are
counted line by line (word and character edit distance after the scorer's normalization), so the totals can differ
slightly from the page-level scores, which align across line breaks.

  python tools/e22_by_language.py --data data_e22/germana/test --runs outputs/e22gm/dec/test/r0_medium/{p0,p6_es} \
      --labels p0 p6_es --out outputs/e22gm/by_language/test/r0_medium.json
"""
import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr_pipeline.metrics import normalize  # noqa: E402  (path set above)

logger = logging.getLogger(__name__)


def line_meta(data: Path) -> dict[str, dict]:
    """{line id: row of lines.jsonl} for one split folder."""
    with (data / 'lines.jsonl').open(encoding='utf-8') as stream:
        return {row['id']: row for row in map(json.loads, stream)}


def line_errors(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    """(word errors, reference words, character errors, reference characters) after normalization."""
    ref, hyp = normalize(reference, False), normalize(hypothesis, False)
    vocab: dict[str, int] = {}
    ref_ids = [vocab.setdefault(w, len(vocab)) for w in ref.split()]
    hyp_ids = [vocab.setdefault(w, len(vocab)) for w in hyp.split()]
    return len(Levenshtein.editops(ref_ids, hyp_ids)), len(ref_ids), Levenshtein.distance(ref, hyp), len(ref)


def by_language(run: Path, pages: dict[str, list[str]], meta: dict[str, dict]) -> dict[str, dict]:
    """Per language: lines, reference words / characters and normalized WER / CER (%) of one run."""
    sums: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    for page, texts in json.loads((run / 'lines.json').read_text(encoding='utf-8')).items():
        ids = pages[page]
        if len(ids) != len(texts):
            raise ValueError(f'{run}: page {page} has {len(texts)} lines, pages.json {len(ids)}')
        for line_id, text in zip(ids, texts):
            row = meta[line_id]
            cells = sums[row.get('language', 'all')]
            for i, value in enumerate((1, *line_errors(row['reference'], text))):
                cells[i] += value
    return {lang: {'lines': n, 'words': w, 'chars': c, 'wer': round(100 * we / max(1, w), 2),
                   'cer': round(100 * ce / max(1, c), 2)} for lang, (n, we, w, ce, c) in sorted(sums.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True, help='split folder with pages.json and lines.jsonl')
    parser.add_argument('--runs', type=Path, nargs='+', required=True, help='decoder folders holding lines.json')
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if len(args.runs) != len(args.labels):
        parser.error('--runs and --labels differ in length')
    pages = json.loads((args.data / 'pages.json').read_text(encoding='utf-8'))
    meta = line_meta(args.data)
    result = {label: by_language(run, pages, meta) for run, label in zip(args.runs, args.labels)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    for label, langs in result.items():
        logger.info('LANG %s %s', label, json.dumps({k: (v['lines'], v['wer'], v['cer']) for k, v in langs.items()}))


if __name__ == '__main__':
    main()
