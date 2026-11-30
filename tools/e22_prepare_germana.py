"""E22 stage A2 data (records/e22/README.md, amendment 4): GERMANA (PRHLT, 1891 Spanish manuscript, one hand, CC BY-NC
3.0) to the layout of tools/e22_prepare_catmus.py: <out>/<split>/{lines/<id>.png, lines.jsonl, pages.json,
references/, references_visible/, images/ placeholders} + manifest.json.

The archive (mldata.org 'germana' v3, germana.tar.gz) holds GERMANA.0.tgz (plain-text transcriptions) and
GERMANA.[1-7].tgz (1000x1700 grayscale GIMP .xcf pages). Each page's line layout is stored in the xcf paths: path
"Lines N" has one stroke (baseline) per line and parasites "Transcription Line k" / "Language Line k" for its k-th
stroke. Every --every-th page is kept (pages 10, 20, ...; fixed in the plan). A line image is the band from
--above to --below times the page's median baseline pitch around its baseline, straightened column by column, so the
baseline sits at above / (above + below) = 0.75 of the height, as the recognizers' baseline mode assumes. Nothing is
extracted to disk from the archive; it is read as a stream.

  python tools/e22_prepare_germana.py --archive /content/germana_dl/germana.tar.gz --out data_e22/germana
"""
import argparse
import hashlib
import io
import json
import logging
import re
import struct
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)
_PAGE = re.compile(r'Mss-95_Im(\d{4})\.(xcf|txt)$')
_MARKUP = str.maketrans('', '', '^{}')
PROP_END, PROP_OFFSETS, PROP_COMPRESSION, PROP_VECTORS = 0, 15, 17, 25


def u32(data: bytes, pos: int) -> int:
    return struct.unpack_from('>I', data, pos)[0]


def properties(data: bytes, pos: int) -> tuple[int, dict[int, bytes]]:
    """XCF property list from pos up to PROP_END; returns the position after it and {type: payload}."""
    out = {}
    while True:
        kind, size = u32(data, pos), u32(data, pos + 4)
        out[kind] = data[pos + 8:pos + 8 + size]
        pos += 8 + size
        if kind == PROP_END:
            return pos, out


def xcf_string(data: bytes, pos: int) -> tuple[str, int]:
    n = u32(data, pos)
    return data[pos + 4:pos + 4 + max(n - 1, 0)].decode('utf-8', 'replace'), pos + 4 + n


def rle_channel(data: bytes, pos: int, n: int) -> tuple[bytes, int]:
    """One channel of an RLE tile (GIMP xcf-load.c, xcf_load_tile_rle)."""
    out = bytearray()
    while len(out) < n:
        v = data[pos]
        pos += 1
        length = 256 - v if v >= 128 else v + 1
        if length == 128:
            length, pos = (data[pos] << 8) | data[pos + 1], pos + 2
        if v >= 128:
            out += data[pos:pos + length]
            pos += length
        else:
            out += bytes([data[pos]]) * length
            pos += 1
    if len(out) != n:
        raise ValueError(f'RLE overrun: {len(out)} bytes for {n}')
    return bytes(out), pos


def layer_image(data: bytes, layer_ptr: int, compression: int, canvas: tuple[int, int]) -> np.ndarray:
    """Gray image of one layer (GRAY or GRAYA, RLE or uncompressed tiles), placed on a white canvas."""
    w, h, kind = struct.unpack_from('>III', data, layer_ptr)
    _, pos = xcf_string(data, layer_ptr + 12)
    pos, props = properties(data, pos)
    hier = u32(data, pos)
    bpp = u32(data, hier + 8)
    level = u32(data, hier + 12)
    if kind not in (2, 3) or compression not in (0, 1):
        raise ValueError(f'layer type {kind}, compression {compression}: only gray RLE/raw is handled')
    tiles_ptr, img = level + 8, np.zeros((h, w), np.uint8)
    for ty in range(0, h, 64):
        for tx in range(0, w, 64):
            tw, th = min(64, w - tx), min(64, h - ty)
            pos = u32(data, tiles_ptr)
            tiles_ptr += 4
            if compression == 1:
                gray, _ = rle_channel(data, pos, tw * th)
            else:
                gray = data[pos:pos + tw * th * bpp][::bpp]
            img[ty:ty + th, tx:tx + tw] = np.frombuffer(gray, np.uint8).reshape(th, tw)
    ox, oy = struct.unpack('>ii', props[PROP_OFFSETS]) if PROP_OFFSETS in props else (0, 0)
    page = np.full((canvas[1], canvas[0]), 255, np.uint8)
    page[max(oy, 0):oy + h, max(ox, 0):ox + w] = img[max(-oy, 0):canvas[1] - oy, max(-ox, 0):canvas[0] - ox]
    return page


def line_paths(vectors: bytes) -> list[tuple[list[np.ndarray], dict[str, str]]]:
    """[(baselines, parasites)] of every path named 'Lines ...'; a baseline is an (n, 2) array of anchor points."""
    _, _, npaths = struct.unpack_from('>III', vectors, 0)
    pos, out = 12, []
    for _ in range(npaths):
        name, pos = xcf_string(vectors, pos)
        _, _, _, npar, nstrokes = struct.unpack_from('>IIIII', vectors, pos)
        pos += 20
        pars = {}
        for _ in range(npar):
            pname, pos = xcf_string(vectors, pos)
            size = u32(vectors, pos + 4)
            pars[pname] = vectors[pos + 8:pos + 8 + size].rstrip(b'\0').decode('utf-8', 'replace')
            pos += 8 + size
        strokes = []
        for _ in range(nstrokes):
            _, _, naxes, npts = struct.unpack_from('>IIII', vectors, pos)
            pos += 16
            pts = [struct.unpack_from('>I' + 'f' * naxes, vectors, pos + i * (4 + 4 * naxes)) for i in range(npts)]
            pos += npts * (4 + 4 * naxes)
            strokes.append(np.array([p[1:3] for p in pts if p[0] == 0], float))  # anchors only
        if name.startswith('Lines'):
            out.append((strokes, pars))
    return out


def reading_order(strokes: list[np.ndarray]) -> list[int]:
    """Indices of the non-empty strokes, top to bottom by mean baseline height. 'Transcription Line k' is the k-th line
    in reading order (the order of the page's .txt file), but the strokes are stored in editing order, which on many
    pages is reversed or shuffled (found 2026-11-30 after the first full run; records/e22/README.md)."""
    return sorted((i for i, s in enumerate(strokes) if len(s)), key=lambda i: float(strokes[i][:, 1].mean()))


def parse_xcf(data: bytes) -> tuple[np.ndarray, list[tuple[np.ndarray, str, str]]]:
    """Page image and its lines [(baseline anchors, transcription, language)], in path order and, within a path, in
    reading order (reading_order)."""
    if not data.startswith(b'gimp xcf file\0'):
        raise ValueError(f'not an XCF v0 file: {data[:14]!r}')
    w, h, _ = struct.unpack_from('>III', data, 14)
    pos, props = properties(data, 26)
    layer = u32(data, pos)
    image = layer_image(data, layer, props.get(PROP_COMPRESSION, b'\x01')[0], (w, h))
    lines = []
    for strokes, pars in line_paths(props.get(PROP_VECTORS, b'\0' * 12)):
        for k, i in enumerate(reading_order(strokes), 1):
            lines.append((strokes[i], pars.get(f'Transcription Line {k}', ''), pars.get(f'Language Line {k}', '')))
    return image, lines


def width_length_r(rows: list[dict], crops: list[np.ndarray]) -> float | None:
    """Pearson r between each line's baseline width (its crop width) and its reference length: a check of the
    stroke-to-transcription pairing that uses no recognizer output (a right pairing gives a clearly positive r)."""
    if len(rows) < 3:
        return None
    widths = np.array([c.shape[1] for c in crops], float)
    lengths = np.array([len(r['reference']) for r in rows], float)
    if widths.std() == 0 or lengths.std() == 0:
        return None
    return round(float(np.corrcoef(widths, lengths)[0, 1]), 3)


def crop_line(page: np.ndarray, base: np.ndarray, pitch: float, above: float, below: float) -> np.ndarray:
    """The band [-above*pitch, +below*pitch] around the baseline, straightened column by column."""
    order = np.argsort(base[:, 0])
    xs = np.arange(int(np.floor(base[:, 0].min())), int(np.ceil(base[:, 0].max())) + 1)
    xs = xs[(xs >= 0) & (xs < page.shape[1])]
    ys = np.interp(xs, base[order, 0], base[order, 1])
    top, height = round(above * pitch), round((above + below) * pitch)
    rows = np.round(ys)[None, :].astype(int) - top + np.arange(height)[:, None]
    inside = (rows >= 0) & (rows < page.shape[0])
    band = np.full(rows.shape, 255, np.uint8)
    band[inside] = page[rows[inside], np.broadcast_to(xs, rows.shape)[inside]]
    return band


def page_pitch(lines: list[tuple[np.ndarray, str, str]], default: float) -> float:
    mids = np.array([b[:, 1].mean() for b, _, _ in lines if len(b)])
    gaps = np.diff(mids)
    gaps = gaps[(gaps > 0.5 * default) & (gaps < 2 * default)]
    return float(np.median(gaps)) if len(gaps) else default


def reference(raw: str) -> str:
    return ' '.join(unicodedata.normalize('NFC', raw).split())


def stream_members(archive: Path, inner: re.Pattern, wanted: set[int], kind: str) -> dict[int, bytes]:
    """{page number: bytes} of the wanted pages' .xcf or .txt files, read from the inner archives as streams."""
    found = {}
    with tarfile.open(archive, 'r:gz') as outer:
        for member in outer:
            if not inner.fullmatch(Path(member.name).name):
                continue
            with tarfile.open(fileobj=outer.extractfile(member), mode='r|gz') as tar:
                for item in tar:
                    m = _PAGE.search(item.name)
                    if item.isfile() and m and m.group(2) == kind and int(m.group(1)) in wanted:
                        found[int(m.group(1))] = tar.extractfile(item).read()
    return found


def write_page(base: Path, number: int, lines: list[dict], crops: list[np.ndarray]) -> None:
    stem = f'{number:02d}.p'
    for line, crop in zip(lines, crops):
        Image.fromarray(crop).save(base / 'lines' / f'{line["id"]}.png')
    (base / 'references' / f'{stem}.txt').write_text('\n'.join(l['reference'] for l in lines) + '\n', encoding='utf-8')
    (base / 'references_visible' / f'{stem}.txt').write_text('\n'.join(l['visible'] for l in lines) + '\n',
                                                             encoding='utf-8')
    Image.new('L', (1, 1), 255).save(base / 'images' / f'{stem}.jpg')


def page_lines(args: argparse.Namespace, source: int, xcf: bytes, txt: bytes | None, first: int) -> tuple[list, list, dict]:
    image, lines = parse_xcf(xcf)
    pitch = page_pitch(lines, args.default_pitch)
    rows, crops = [], []
    for i, (base, text, lang) in enumerate(lines):
        if len(base) < 2 or not text.strip():
            continue
        ref = reference(text)
        rows.append({'id': f'{args.split}_{first + len(rows):05d}', 'reference': ref, 'visible': ref.translate(_MARKUP),
                     'raw': text, 'language': lang, 'source_page': f'Mss-95_Im{source:04d}', 'stroke': i})
        crops.append(crop_line(image, base, pitch, args.above, args.below))
    txt_lines = [reference(t) for t in txt.decode('utf-8', 'replace').splitlines() if t.strip()] if txt else []
    check = {'pitch': round(pitch, 1), 'lines': len(rows), 'strokes': len(lines),
             'same_as_txt': [r['reference'] for r in rows] == txt_lines, 'width_length_r': width_length_r(rows, crops)}
    return rows, crops, check


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--archive', type=Path, required=True, help='germana.tar.gz from mldata.org (germana v3)')
    parser.add_argument('--sha256', default='da23b332fa9bc5da09516a134bcd0d12e7c90034f42149b34decb93888c0bf49')
    parser.add_argument('--every', type=int, default=10, help='keep pages whose number is a multiple of this')
    parser.add_argument('--pages', type=int, nargs='*', default=None, help='explicit page numbers (overrides --every)')
    parser.add_argument('--above', type=float, default=0.8, help='band above the baseline, in baseline pitches')
    parser.add_argument('--below', type=float, default=0.8 / 3, help='band below the baseline, in baseline pitches')
    parser.add_argument('--default-pitch', type=float, default=63.0, help='px, for pages with one line')
    parser.add_argument('--split', default='test')
    parser.add_argument('--out', type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if args.sha256 and digest != args.sha256:
        raise SystemExit(f'{args.archive}: sha256 {digest}, expected {args.sha256}')
    wanted = set(args.pages) if args.pages else set(range(args.every, 765, args.every))
    xcfs = stream_members(args.archive, re.compile(r'GERMANA\.[1-7]\.tgz'), wanted, 'xcf')
    txts = stream_members(args.archive, re.compile(r'GERMANA\.0\.tgz'), wanted, 'txt')
    base = args.out / args.split
    if (base / 'pages.json').exists():  # stale page files would be picked up by the scorer's page discovery
        raise SystemExit(f'{base} already holds a prepared split; remove it first')
    for sub in ('lines', 'references', 'references_visible', 'images'):
        (base / sub).mkdir(parents=True, exist_ok=True)
    pages, checks, all_rows, page_map, empty = {}, {}, [], {}, []
    for number, source in enumerate(sorted(xcfs), 1):  # page number = position in the sample (1 = Im0010)
        rows, crops, checks[f'Mss-95_Im{source:04d}'] = page_lines(args, source, xcfs[source], txts.get(source),
                                                                   len(all_rows))
        if not rows:  # blank page or no baselines: nothing to score (an empty reference breaks the block bootstrap)
            empty.append(f'Mss-95_Im{source:04d}')
            continue
        page_map[str(number)] = f'Mss-95_Im{source:04d}'
        write_page(base, number, rows, crops)
        pages[str(number)] = [r['id'] for r in rows]
        all_rows += rows
    with (base / 'lines.jsonl').open('w', encoding='utf-8') as meta:
        meta.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in all_rows)
    (base / 'pages.json').write_text(json.dumps(pages, indent=1))
    manifest = {'archive_sha256': digest, 'license': 'CC BY-NC 3.0 (COPYING in the archive)', 'params': {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, 'pages_wanted': len(wanted),
        'pages_found': len(xcfs), 'missing': sorted(wanted - set(xcfs)), 'pages_without_lines': empty,
        'page_map': page_map, 'page_checks': checks,
        'splits': {args.split: {'lines': len(all_rows), 'pages': len(pages),
                                'words': sum(len(r['reference'].split()) for r in all_rows),
                                'languages': dict(Counter(r['language'] for r in all_rows)),
                                'pages_differing_from_txt': sum(not c['same_as_txt'] for c in checks.values()),
                                'chars': dict(Counter(c for r in all_rows for c in r['reference']).most_common())}}}
    (args.out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    s = manifest['splits'][args.split]
    logger.info('GERMANA %d pages, %d lines, %d words, languages %s, %d pages differ from the txt files',
                s['pages'], s['lines'], s['words'], s['languages'], s['pages_differing_from_txt'])


if __name__ == '__main__':
    main()
