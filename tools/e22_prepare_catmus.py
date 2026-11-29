"""E22: Spanish handwritten lines of CATMuS Modern (Hugging Face `CATMuS/modern`, CC BY 4.0) as line images, references
and pseudo-pages that the existing tools read.

For every split asked for (default validation and test) it writes:
  <out>/<split>/lines/<id>.png           the line image as stored in the dataset
  <out>/<split>/lines.jsonl              id, text, document, and the kept metadata columns
  <out>/<split>/pages.json               {"<page>": [line ids]}: at most --page-lines consecutive lines of one document
  <out>/<split>/references/NN.p.txt      the page's transcriptions, one line per line image
  <out>/<split>/images/NN.p.jpg          a 1x1 placeholder: tools/score_lines.py pairs references with page images
and, for the train split, only text: <out>/train_text/<document>.txt (no image is written or read later). The
manifest records the dataset revision, the sha256 of every parquet shard read, the filters and the counts.

Rows are kept when every --filter COLUMN=VALUE holds (exact string match). Columns are named by flags so that a
schema change fails loudly instead of selecting the wrong rows.

  python tools/e22_prepare_catmus.py --out data_e22/catmus_spa
"""
import argparse
import hashlib
import io
import json
import logging
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

logger = logging.getLogger(__name__)


def shards(repo: str, revision: str, split: str) -> list[str]:
    files = HfApi().list_repo_files(repo, repo_type='dataset', revision=revision)
    pattern = re.compile(rf'(^|/)({split})[-_./]')
    chosen = sorted(f for f in files if f.endswith('.parquet') and pattern.search(f))
    if not chosen:
        raise SystemExit(f'no parquet shard for split {split!r} in {repo}@{revision}: {sorted(files)[:20]}')
    return chosen


def filtered(table: pa.Table, filters: list[tuple[str, str]]) -> pa.Table:
    mask = None
    for column, value in filters:
        test = pc.equal(table[column].cast(pa.string()), value)
        mask = test if mask is None else pc.and_(mask, test)
    return table.filter(pc.fill_null(mask, False)) if mask is not None else table


def image_bytes(cell: object) -> bytes:
    if isinstance(cell, dict) and cell.get('bytes'):
        return cell['bytes']
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise SystemExit(f'unexpected image cell type {type(cell)}; set --image-col to the image column')


def read_split(args: argparse.Namespace, split: str, with_images: bool) -> tuple[list[dict], list[dict]]:
    rows, files = [], []
    for name in shards(args.repo, args.revision, split):
        path = Path(hf_hub_download(args.repo, name, repo_type='dataset', revision=args.revision))
        files.append({'file': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        names = pq.read_schema(path).names
        wanted = {args.text_col, args.doc_col, *(c for c, _ in args.filters)} | ({args.image_col} if with_images else set())
        if wanted - set(names):
            raise SystemExit(f'columns {sorted(wanted - set(names))} not in {name}: {names}')
        columns = [c for c in names if c in wanted or c in args.meta_cols]
        rows.extend(filtered(pq.read_table(path, columns=columns), args.filters).to_pylist())
    logger.info('%s: %d rows kept from %d shard(s)', split, len(rows), len(files))
    return rows, files


def paginate(ids_by_doc: dict[str, list[str]], page_lines: int) -> dict[str, list[str]]:
    pages, number = {}, 1
    for doc in ids_by_doc:
        ids = ids_by_doc[doc]
        for start in range(0, len(ids), page_lines):
            pages[str(number)] = ids[start:start + page_lines]
            number += 1
    return pages


def write_split(args: argparse.Namespace, split: str, rows: list[dict]) -> dict:
    base = args.out / split
    for sub in ('lines', 'references', 'images'):
        (base / sub).mkdir(parents=True, exist_ok=True)
    ids_by_doc: dict[str, list[str]] = {}
    texts: dict[str, str] = {}
    with (base / 'lines.jsonl').open('w', encoding='utf-8') as meta:
        for i, row in enumerate(rows):
            line_id = f'{split}_{i:05d}'
            Image.open(io.BytesIO(image_bytes(row[args.image_col]))).save(base / 'lines' / f'{line_id}.png')
            texts[line_id] = ' '.join(str(row[args.text_col]).split())
            doc = str(row[args.doc_col])
            ids_by_doc.setdefault(doc, []).append(line_id)
            kept = {c: row.get(c) for c in args.meta_cols if c in row}
            meta.write(json.dumps({'id': line_id, 'text': texts[line_id], 'document': doc, **kept},
                                  ensure_ascii=False, default=str) + '\n')
    pages = paginate(ids_by_doc, args.page_lines)
    for number, ids in pages.items():
        (base / 'references' / f'{int(number):02d}.p.txt').write_text('\n'.join(texts[i] for i in ids) + '\n',
                                                                       encoding='utf-8')
        Image.new('L', (1, 1), 255).save(base / 'images' / f'{int(number):02d}.p.jpg')
    (base / 'pages.json').write_text(json.dumps(pages, indent=1))
    return {'lines': len(rows), 'documents': len(ids_by_doc), 'pages': len(pages),
            'words': sum(len(t.split()) for t in texts.values()),
            'chars': dict(Counter(c for t in texts.values() for c in t).most_common())}


def write_train_text(args: argparse.Namespace, rows: list[dict]) -> dict:
    folder = args.out / 'train_text'
    folder.mkdir(parents=True, exist_ok=True)
    by_doc: dict[str, list[str]] = {}
    for row in rows:
        by_doc.setdefault(str(row[args.doc_col]), []).append(' '.join(str(row[args.text_col]).split()))
    for n, (doc, lines) in enumerate(by_doc.items()):
        (folder / f'doc_{n:04d}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'lines': len(rows), 'documents': len(by_doc), 'words': sum(len(t.split()) for l in by_doc.values() for t in l)}


def parse_filter(text: str) -> tuple[str, str]:
    column, _, value = text.partition('=')
    if not value:
        raise argparse.ArgumentTypeError(f'filter {text!r} is not COLUMN=VALUE')
    return column, value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', default='CATMuS/modern')
    parser.add_argument('--revision', default='main', help='pin a commit sha for a reproducible selection')
    parser.add_argument('--splits', nargs='+', default=['validation', 'test'])
    parser.add_argument('--train-split', default='train', help="split written as text only ('' to skip)")
    parser.add_argument('--filter', dest='filters', type=parse_filter, action='append',
                        default=None, help='COLUMN=VALUE, repeatable (default: language=spa)')
    parser.add_argument('--image-col', default='im')
    parser.add_argument('--text-col', default='text')
    parser.add_argument('--doc-col', default='shelfmark')
    parser.add_argument('--meta-cols', nargs='*', default=['century', 'language', 'script_type', 'writing_type',
                                                           'project', 'genre', 'shelfmark'])
    parser.add_argument('--page-lines', type=int, default=25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.filters = args.filters or [('language', 'spa')]
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    revision = HfApi().dataset_info(args.repo, revision=args.revision).sha
    manifest = {'repo': args.repo, 'revision_asked': args.revision, 'revision': revision,
                'filters': [f'{c}={v}' for c, v in args.filters], 'page_lines': args.page_lines, 'splits': {}}
    args.revision = revision
    for split in args.splits:
        rows, files = read_split(args, split, with_images=True)
        if not rows:
            raise SystemExit(f'no row of {split} passes {manifest["filters"]}')
        manifest['splits'][split] = {'shards': files, **write_split(args, split, rows)}
    if args.train_split:
        rows, files = read_split(args, args.train_split, with_images=False)
        manifest['splits'][args.train_split] = {'shards': files, 'text_only': True, **write_train_text(args, rows)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    for split, info in manifest['splits'].items():
        logger.info('SPLIT %s lines %d documents %d words %d', split, info['lines'], info['documents'], info['words'])


if __name__ == '__main__':
    main()
