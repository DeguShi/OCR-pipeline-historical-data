"""X03: read Transkribus PAGE XML exports into our lines.json format (vault/integracao/X03_transkribus_plan.md).

The export zip is untrusted input: members are read in memory (nothing is extracted to disk), only *.xml members
are parsed, and any XML with a DOCTYPE is rejected (no entity expansion). Each PAGE file maps to a page number
through Page@imageFilename (the uploaded names are pagina_NN.jpg, outputs/x03_transkribus_upload/). Line order:
regions by the PAGE ReadingOrder (or Transkribus' custom readingOrder index, else document order), lines inside a
region by their custom readingOrder index, else document order. Line text is the TextLine's own TextEquiv/Unicode
(not the word level).

Writes OUT/lines_heldout.json (pages 7, 10, 12) and OUT/lines_test10.json, {"<page>": [line, ...]}, plus
OUT/extract.json (member names, page numbers, line counts, sha256 of each zip).

  python tools/x03_transkribus.py --zips export_330493.zip --out outputs/x03/tk330493
"""
import argparse
import hashlib
import json
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)
HELDOUT = {7, 10, 12}
TEST10 = {18, 22, 23, 24, 25, 31, 32, 34, 44, 55}
PAGE_NAME = re.compile(r'pagina_(\d+)\.jpe?g$', re.IGNORECASE)
ORDER = re.compile(r'readingOrder\s*\{\s*index\s*:\s*(\d+)')


@dataclass(frozen=True)
class PageText:
    number: int
    member: str
    lines: list[str]


def local(tag: str) -> str:
    return tag.rsplit('}', 1)[-1]


def children(node: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in node if local(c.tag) == name]


def custom_index(node: ET.Element, fallback: int) -> int:
    m = ORDER.search(node.get('custom', ''))
    return int(m.group(1)) if m else fallback


def region_order(page: ET.Element) -> dict[str, int]:
    """Region id -> position from <ReadingOrder> (RegionRefIndexed), empty when the file has none."""
    order = {}
    for ro in children(page, 'ReadingOrder'):
        for ref in ro.iter():
            if local(ref.tag) == 'RegionRefIndexed':
                order[ref.get('regionRef', '')] = int(ref.get('index', '0'))
    return order


def line_text(line: ET.Element) -> str:
    for eq in children(line, 'TextEquiv'):
        for u in children(eq, 'Unicode'):
            return (u.text or '').strip()
    return ''


def parse_page(data: bytes, member: str) -> PageText:
    if b'<!DOCTYPE' in data[:4096].upper():
        raise ValueError(f'{member}: DOCTYPE not allowed')
    root = ET.fromstring(data)
    page = next(n for n in root.iter() if local(n.tag) == 'Page')
    m = PAGE_NAME.search(page.get('imageFilename', ''))
    if not m:
        raise ValueError(f'{member}: imageFilename {page.get("imageFilename")!r} is not pagina_NN.jpg')
    ro = region_order(page)
    regions = [n for n in page.iter() if local(n.tag) == 'TextRegion']
    keyed = [(ro.get(r.get('id', ''), custom_index(r, i)), i, r) for i, r in enumerate(regions)]
    lines = []
    for _, _, region in sorted(keyed, key=lambda k: k[:2]):
        tl = children(region, 'TextLine')
        ordered = sorted(enumerate(tl), key=lambda k: (custom_index(k[1], k[0]), k[0]))
        lines += [t for t in (line_text(x) for _, x in ordered) if t]
    return PageText(int(m.group(1)), member, lines)


def read_zip(path: Path) -> list[PageText]:
    out = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.lower().endswith('.xml') or Path(name).name in ('mets.xml', 'doc.xml'):
                continue
            if info.file_size > 50_000_000:
                raise ValueError(f'{name}: {info.file_size} bytes, too large for a PAGE file')
            data = z.read(info)
            if b'PcGts' not in data[:4096]:
                continue  # not a PAGE file (Transkribus also exports METS and metadata XML)
            out.append(parse_page(data, f'{path.name}:{name}'))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--zips', type=Path, nargs='+', required=True, help='Transkribus PAGE XML export zip(s)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    pages: dict[int, PageText] = {}
    for z in args.zips:
        for p in read_zip(z):
            if p.number in pages:
                raise ValueError(f'page {p.number} twice: {pages[p.number].member} and {p.member}')
            pages[p.number] = p
    missing = sorted((HELDOUT | TEST10) - pages.keys())
    if missing:
        raise ValueError(f'pages missing from the export: {missing}')
    args.out.mkdir(parents=True, exist_ok=True)
    for name, wanted in (('heldout', HELDOUT), ('test10', TEST10)):
        lines = {str(n): pages[n].lines for n in sorted(wanted)}
        (args.out / f'lines_{name}.json').write_text(json.dumps(lines, ensure_ascii=False, indent=1), encoding='utf-8')
    report = {'zips': {z.name: hashlib.sha256(z.read_bytes()).hexdigest() for z in args.zips},
              'pages': {str(n): {'member': p.member, 'lines': len(p.lines)} for n, p in sorted(pages.items())}}
    (args.out / 'extract.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    for n, p in sorted(pages.items()):
        logger.info('page %d: %d lines (%s)', n, len(p.lines), p.member)


if __name__ == '__main__':
    main()
