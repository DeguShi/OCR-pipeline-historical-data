"""Pre-fill tools/build_period_lexicon.py's download cache (<sources>/pg<id>.txt) from a Hugging Face dump of Project
Gutenberg, for the books its catalog rule selects, when gutenberg.org cannot serve them (it was down for maintenance on
2026-11-29). Takes the builder's own arguments (same rule, same cap), plus the dump to read; books already cached are
kept, books absent from the dump are listed and left for the builder to fetch. Writes <sources>/hf_fill.json: dump
repo and revision, shard sha256, and the id, sha256 and size of every file written.

  python tools/fill_gutenberg_cache.py --language es --sources models/lexicon/sources/gutenberg_es \
      --dump-repo manu/project_gutenberg --dump-revision 164853d21406...
"""
import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_period_lexicon import build_parser, chosen_books  # noqa: E402

logger = logging.getLogger(__name__)


def dump_rows(repo: str, revision: str, language: str) -> tuple[dict[str, str], list[dict]]:
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type='dataset', revision=revision)
                   if re.match(rf'data/{language}-\d+-of-\d+-[0-9a-f]+\.parquet$', f))
    if not files:
        raise SystemExit(f'no data/{language}-*.parquet in {repo}@{revision}')
    texts, shards, conflicts = {}, [], 0
    for name in files:
        path = Path(hf_hub_download(repo, name, repo_type='dataset', revision=revision))
        shards.append({'file': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        table = pq.read_table(path)
        if not {'id', 'text'} <= set(table.column_names):
            raise SystemExit(f'{name}: columns {table.column_names}, expected id and text')
        for dump_id, text in zip(table['id'].to_pylist(), table['text'].to_pylist()):
            number = str(dump_id).strip().split('-')[0]  # dump ids are "<Gutenberg number>-<file encoding>", e.g. 15421-8
            if number in texts and texts[number] != text:
                conflicts += 1  # never seen in the es shard (duplicates are identical rows); keep the longer text
                text = max(texts[number], text, key=len)
            texts[number] = text
    logger.info('%d books in %d shard(s) of %s (%d conflicting duplicates)', len(texts), len(files), repo, conflicts)
    return texts, shards


def main() -> None:
    parser = build_parser()
    parser.description = __doc__
    parser.add_argument('--dump-repo', default='manu/project_gutenberg')
    parser.add_argument('--dump-revision', required=True, help='a commit sha of the dump')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    _, books, matched = chosen_books(args)
    revision = HfApi().dataset_info(args.dump_repo, revision=args.dump_revision).sha
    texts, shards = dump_rows(args.dump_repo, revision, args.language)
    written, kept, missing = [], [], []
    for book in books:
        path = args.sources / f'pg{book["id"]}.txt'
        if path.is_file():
            kept.append(book['id'])
        elif book['id'] in texts:
            raw = texts[book['id']].encode('utf-8')
            path.write_bytes(raw)
            written.append({'id': book['id'], 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
        else:
            missing.append(book['id'])
    for entry in written[:3]:  # check that the dump's id is the Gutenberg number: title against the text's start
        title = next(b['title'] for b in books if b['id'] == entry['id'])
        start = ' '.join(texts[entry['id']][:400].split())[:160]
        logger.info('CHECK %s catalog title %r | dump text %r', entry['id'], title[:60], start)
    report = {'dump_repo': args.dump_repo, 'dump_revision': revision, 'shards': shards, 'books_matched': matched,
              'books_selected': len(books), 'written': written, 'already_cached': kept, 'missing_from_dump': missing}
    (args.sources / 'hf_fill.json').write_text(json.dumps(report, indent=1))
    logger.info('FILL selected %d (matched %d): written %d, already cached %d, missing %d', len(books), matched,
                len(written), len(kept), len(missing))


if __name__ == '__main__':
    main()
