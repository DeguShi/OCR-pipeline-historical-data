"""E22: the Spanish handwritten lines of CATMuS Modern (Hugging Face `CATMuS/modern`, CC BY 4.0) as line images,
references and pseudo-pages that the existing tools read (records/e22/README.md, amendment of 2026-11-29).

Spanish: all lines sit in the Hub's `train` split (one document); the `gen_split` column (train/dev/test, 90/5/5
within each manuscript) gives E22's splits (the default). French (--split-col ''): each split is the Hub folder of the
same name, so dev and test are documents absent from train. Only shards whose file name matches L<language> (and
C<century>, T<writing> if given) are downloaded (data/<split>/L<lang>.C<NN>.T<type>.<document>.H<hash>.Part<n>.parquet),
and only rows passing every --filter are kept.

For every split in --splits it writes:
  <out>/<split>/lines/<id>.png             the line image as stored
  <out>/<split>/lines.jsonl                id, reference (NFC), visible reference, raw text, document, metadata
  <out>/<split>/pages.json                 {"<page>": [line ids]}: at most --page-lines lines of one document, in order
  <out>/<split>/references/NN.p.txt        the page's references (NFC), one line per line image
  <out>/<split>/references_visible/NN.p.txt  the same with the markup characters ^ ~ [ ] ⟦ ⟧ deleted
  <out>/<split>/images/NN.p.jpg            a 1x1 placeholder: tools/score_lines.py pairs references with page images
and <out>/<text-split>_text/doc_NNNN.txt: the visible text of --text-split, one file per document (the `est` LM).
The manifest records the dataset revision, the sha256 of every shard read, the rule and the counts.

  python tools/e22_prepare_catmus.py --out data_e22/catmus_spa
"""
import argparse
import hashlib
import io
import json
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

logger = logging.getLogger(__name__)

_SHARD = re.compile(r'^data/(?P<split>[^/]+)/L<(?P<lang>[^>]*)>\.C<(?P<century>[^>]*)>\.T<(?P<type>[^>]*)>\.'
                    r'(?P<doc>.+)\.H<[^>]*>\.Part<\d+>\.parquet$')
_MARKUP = str.maketrans('', '', '^~[]⟦⟧')


def shards(args: argparse.Namespace, hub_split: str) -> list[tuple[str, str]]:
    """(file, document) of every shard of `hub_split` whose file name says L<language> (and C<century>, T<writing>
    when those are given)."""
    files = HfApi().list_repo_files(args.repo, repo_type='dataset', revision=args.revision)
    chosen = [(name, m['doc']) for name, m in ((f, _SHARD.match(f)) for f in sorted(files))
              if m and m['split'] == hub_split and m['lang'] == args.language
              and args.century in ('', m['century']) and args.writing in ('', m['type'])]
    if not chosen:
        raise SystemExit(f'no shard L<{args.language}> C<{args.century or "*"}> T<{args.writing or "*"}> in '
                         f'{hub_split} of {args.repo}@{args.revision}')
    return chosen


def filtered(table: pa.Table, filters: list[tuple[str, str]]) -> pa.Table:
    mask = None
    for column, value in filters:
        test = pc.equal(table[column].cast(pa.string()), value)
        mask = test if mask is None else pc.and_(mask, test)
    return table.filter(pc.fill_null(mask, False)) if mask is not None else table


def image_column(schema: pa.Schema, asked: str) -> str:
    if asked in schema.names:
        return asked
    for field in schema:  # a datasets Image feature is stored as struct<bytes, path>
        if pa.types.is_struct(field.type) and field.type.get_field_index('bytes') >= 0:
            return field.name
    raise SystemExit(f'no image column ({asked!r} absent, no struct<bytes>) in {schema.names}')


def image_bytes(cell: object) -> bytes:
    if isinstance(cell, dict) and cell.get('bytes'):
        return cell['bytes']
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    raise SystemExit(f'unexpected image cell type {type(cell)}')


def read_rows(args: argparse.Namespace, hub_split: str, with_images: bool = True) -> tuple[list[dict], list[dict]]:
    rows, files = [], []
    for name, doc in shards(args, hub_split):
        path = Path(hf_hub_download(args.repo, name, repo_type='dataset', revision=args.revision))
        files.append({'file': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        schema = pq.read_schema(path)
        needed = {args.text_col, *([args.split_col] if args.split_col else []), *(c for c, _ in args.filters)}
        if needed - set(schema.names):
            raise SystemExit(f'columns {sorted(needed - set(schema.names))} missing in {name}: {schema.names}')
        image = image_column(schema, args.image_col) if with_images else None
        columns = [c for c in schema.names if c in needed | {image, *args.meta_cols}]
        for row in filtered(pq.read_table(path, columns=columns), args.filters).to_pylist():
            row['_image'], row['_document'] = row.pop(image) if image else None, doc
            rows.append(row)
    logger.info('%s: %d rows kept from %d shard(s)', hub_split, len(rows), len(files))
    return rows, files


def reference(raw: str) -> str:
    return ' '.join(unicodedata.normalize('NFC', raw).split())


def visible(ref: str) -> str:
    return ' '.join(ref.translate(_MARKUP).split())


def paginate(ids_by_doc: dict[str, list[str]], page_lines: int) -> dict[str, list[str]]:
    pages = {}
    for ids in ids_by_doc.values():
        for start in range(0, len(ids), page_lines):
            pages[str(len(pages) + 1)] = ids[start:start + page_lines]
    return pages


def write_pages(base: Path, pages: dict[str, list[str]], refs: dict[str, str], seen: dict[str, str]) -> None:
    for sub in ('references', 'references_visible', 'images'):
        (base / sub).mkdir(parents=True, exist_ok=True)
    for number, ids in pages.items():
        stem = f'{int(number):02d}.p'
        (base / 'references' / f'{stem}.txt').write_text('\n'.join(refs[i] for i in ids) + '\n', encoding='utf-8')
        (base / 'references_visible' / f'{stem}.txt').write_text('\n'.join(seen[i] for i in ids) + '\n',
                                                                 encoding='utf-8')
        Image.new('L', (1, 1), 255).save(base / 'images' / f'{stem}.jpg')
    (base / 'pages.json').write_text(json.dumps(pages, indent=1))


def write_split(args: argparse.Namespace, split: str, rows: list[dict]) -> dict:
    base = args.out / split
    (base / 'lines').mkdir(parents=True, exist_ok=True)
    ids_by_doc: dict[str, list[str]] = {}
    refs: dict[str, str] = {}
    seen: dict[str, str] = {}
    with (base / 'lines.jsonl').open('w', encoding='utf-8') as meta:
        for i, row in enumerate(rows):
            line_id = f'{split}_{i:05d}'
            Image.open(io.BytesIO(image_bytes(row['_image']))).save(base / 'lines' / f'{line_id}.png')
            refs[line_id] = reference(str(row[args.text_col]))
            seen[line_id] = visible(refs[line_id])
            ids_by_doc.setdefault(row['_document'], []).append(line_id)
            kept = {c: row.get(c) for c in args.meta_cols if c in row}
            meta.write(json.dumps({'id': line_id, 'reference': refs[line_id], 'visible': seen[line_id],
                                   'raw': row[args.text_col], 'document': row['_document'], **kept},
                                  ensure_ascii=False, default=str) + '\n')
    pages = paginate(ids_by_doc, args.page_lines)
    write_pages(base, pages, refs, seen)
    return {'lines': len(rows), 'documents': len(ids_by_doc), 'pages': len(pages),
            'words': sum(len(t.split()) for t in refs.values()),
            'lines_with_markup': sum(refs[i] != seen[i] for i in refs),
            'chars': dict(Counter(c for t in refs.values() for c in t).most_common())}


def write_text(args: argparse.Namespace, split: str, rows: list[dict]) -> dict:
    folder = args.out / f'{split}_text'
    folder.mkdir(parents=True, exist_ok=True)
    by_doc: dict[str, list[str]] = {}
    for row in rows:
        by_doc.setdefault(row['_document'], []).append(visible(reference(str(row[args.text_col]))))
    for n, lines in enumerate(by_doc.values()):
        (folder / f'doc_{n:04d}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'text_lines': len(rows), 'text_words': sum(len(t.split()) for v in by_doc.values() for t in v)}


def parse_filter(text: str) -> tuple[str, str]:
    column, _, value = text.partition('=')
    if not value:
        raise argparse.ArgumentTypeError(f'filter {text!r} is not COLUMN=VALUE')
    return column, value


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', default='CATMuS/modern')
    parser.add_argument('--revision', default='a23ea5136db7512c1d9ef08698aac8335c3e3be0')
    parser.add_argument('--hub-split', default='train', help='folder under data/ holding the language (with --split-col)')
    parser.add_argument('--language', default='spa', help='L<...> in the shard file names')
    parser.add_argument('--century', default='', help="C<...> in the shard file names ('' = any)")
    parser.add_argument('--writing', default='', help="T<...> in the shard file names ('' = any)")
    parser.add_argument('--split-col', default='gen_split',
                        help="column giving the splits; '' = every split is the Hub folder of the same name")
    parser.add_argument('--splits', nargs='+', default=['dev', 'test', 'train'])
    parser.add_argument('--text-split', default='train', help="split whose visible text is written ('' to skip)")
    parser.add_argument('--filter', dest='filters', type=parse_filter, action='append', default=None,
                        help='COLUMN=VALUE row filter, repeatable (default: writing_type=handwritten)')
    parser.add_argument('--image-col', default='im', help='falls back to the first struct<bytes> column')
    parser.add_argument('--text-col', default='text')
    parser.add_argument('--meta-cols', nargs='*', default=['language', 'writing_type', 'not_before', 'not_after',
                                                           'project', 'genre', 'shelfmark', 'line_type',
                                                           'region_type', 'gen_split'])
    parser.add_argument('--page-lines', type=int, default=25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.filters = args.filters or [('writing_type', 'handwritten')]
    return args


def main() -> None:
    args = arguments()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    revision = HfApi().dataset_info(args.repo, revision=args.revision).sha
    manifest = {'repo': args.repo, 'revision_asked': args.revision, 'revision': revision, 'hub_split': args.hub_split,
                'language': args.language, 'century': args.century, 'writing': args.writing,
                'split_col': args.split_col, 'page_lines': args.page_lines,
                'filters': [f'{c}={v}' for c, v in args.filters], 'normalization': 'NFC; visible = minus ^ ~ [ ] ⟦ ⟧'}
    args.revision = revision
    by_split: dict[str, list[dict]] = {}
    if args.split_col:  # one Hub folder, splits from a column
        rows, manifest['shards'] = read_rows(args, args.hub_split)
        for row in rows:
            by_split.setdefault(str(row[args.split_col]), []).append(row)
    else:  # every split is a Hub folder; the text split is read without images
        manifest['shards'] = []
        for split in dict.fromkeys([*args.splits, *([args.text_split] if args.text_split else [])]):
            by_split[split], files = read_rows(args, split, with_images=split in args.splits)
            manifest['shards'] += files
    manifest['rows_per_split'] = {k: len(v) for k, v in sorted(by_split.items())}
    manifest['splits'] = {}
    for split in args.splits:
        if not by_split.get(split):
            raise SystemExit(f'no kept row has {args.split_col}={split}: {manifest["rows_per_split"]}')
        manifest['splits'][split] = write_split(args, split, by_split[split])
    if args.text_split:
        manifest['splits'].setdefault(args.text_split, {}).update(write_text(args, args.text_split,
                                                                             by_split[args.text_split]))
    (args.out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    for split, info in manifest['splits'].items():
        logger.info('SPLIT %s %s', split, {k: v for k, v in info.items() if k != 'chars'})


if __name__ == '__main__':
    main()
