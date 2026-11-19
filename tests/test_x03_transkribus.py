"""tools/x03_transkribus.py on a synthetic Transkribus-style export: reading order, METS skipped, DOCTYPE rejected.
Run with pytest tests/test_x03_transkribus.py"""
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import x03_transkribus as x3  # noqa: E402  (path set above)

NS = 'http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15'


def page_xml(number: int, regions: list[list[str]]) -> str:
    """Regions written in reverse document order with a ReadingOrder restoring them; lines reversed likewise."""
    ro = ''.join(f'<RegionRefIndexed index="{i}" regionRef="r{i}"/>' for i in range(len(regions)))
    body = ''
    for i in reversed(range(len(regions))):
        lines = ''.join(f'<TextLine id="r{i}l{j}" custom="readingOrder {{index:{j};}}"><TextEquiv><Unicode>{t}'
                        f'</Unicode></TextEquiv></TextLine>' for j, t in reversed(list(enumerate(regions[i]))))
        body += f'<TextRegion id="r{i}" custom="readingOrder {{index:{i};}}">{lines}</TextRegion>'
    return (f'<?xml version="1.0" encoding="UTF-8"?><PcGts xmlns="{NS}"><Page imageFilename="pagina_{number:02d}.jpg">'
            f'<ReadingOrder><OrderedGroup id="g">{ro}</OrderedGroup></ReadingOrder>{body}</Page></PcGts>')


def make_zip(path: Path, pages: list[int]) -> dict[int, list[str]]:
    expected = {}
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('doc/mets.xml', '<mets/>')
        for n in pages:
            regions = [[f'p{n} a1', f'p{n} a2'], [f'p{n} b1 ção', f'p{n} b2', f'p{n} b3']]
            expected[n] = [t for r in regions for t in r]
            z.writestr(f'doc/page/{n:04d}_pagina_{n:02d}.xml', page_xml(n, regions))
    return expected


def test_reading_order_and_split(tmp_path: Path) -> None:
    pages = sorted(x3.HELDOUT | x3.TEST10)
    expected = make_zip(tmp_path / 'export.zip', pages)
    sys.argv = ['x', '--zips', str(tmp_path / 'export.zip'), '--out', str(tmp_path / 'out')]
    x3.main()
    held = json.loads((tmp_path / 'out/lines_heldout.json').read_text(encoding='utf-8'))
    test = json.loads((tmp_path / 'out/lines_test10.json').read_text(encoding='utf-8'))
    assert sorted(map(int, held)) == sorted(x3.HELDOUT) and sorted(map(int, test)) == sorted(x3.TEST10)
    assert all(held[str(n)] == expected[n] for n in x3.HELDOUT)
    assert all(test[str(n)] == expected[n] for n in x3.TEST10)


def test_missing_page_fails(tmp_path: Path) -> None:
    make_zip(tmp_path / 'export.zip', sorted(x3.HELDOUT))
    sys.argv = ['x', '--zips', str(tmp_path / 'export.zip'), '--out', str(tmp_path / 'out')]
    with pytest.raises(ValueError, match='missing'):
        x3.main()


def test_doctype_rejected() -> None:
    data = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><PcGts><Page imageFilename="pagina_07.jpg"/></PcGts>'
    with pytest.raises(ValueError, match='DOCTYPE'):
        x3.parse_page(data, 'bad.xml')
