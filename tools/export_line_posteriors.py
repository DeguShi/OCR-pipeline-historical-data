"""E22: per-line CTC posteriors of pre-cut line images (no page segmentation), in the format of
tools/export_posteriors.py, so that tools/greedy_lines.py and tools/postcorr_from_posteriors.py run unchanged.

Input: a split folder written by tools/e22_prepare_catmus.py, holding pages.json ({"<page>": ["<line id>", ...]},
consecutive lines of one document per pseudo-page) and lines/<line id>.png. Each image is one text line. It is given
to the recognizer either as one box covering the whole image (--line-type bbox) or as a straight baseline at
--baseline-frac of the height with the image rectangle as its boundary (--line-type baseline). The recognizer, its
padding and legacy-polygon flag come from the configuration, as for page images.

Writes <out>/alphabet.json, <out>/page_NN.npz (n_lines, idx_i, val_i, greedy_i) and <out>/params.json (arguments,
line counts, empty lines, seconds).

  python tools/export_line_posteriors.py --config configs/e22/r0_medium_es.json --data data_e22/catmus_spa/test \
      --line-type bbox --device cuda:0 --out outputs/e22/post/test/r0_medium
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ocr_pipeline.config import load_config  # noqa: E402  (path set above)
from ocr_pipeline.ctc_rescore import LineLogits, compress, empty_line  # noqa: E402
from ocr_pipeline.engine import Engine, seed_everything  # noqa: E402

logger = logging.getLogger(__name__)


def line_segmentation(path: Path, width: int, height: int, line_type: str, baseline_frac: float) -> Any:
    """A kraken Segmentation holding the whole image as its single line."""
    from kraken.containers import BaselineLine, BBoxLine, Segmentation

    if line_type == 'bbox':
        line = BBoxLine(id='line_0', bbox=(0, 0, width, height))
        return Segmentation(type='bbox', imagename=str(path), text_direction='horizontal-lr',
                            script_detection=False, lines=[line])
    y = min(height - 1, max(0, round(baseline_frac * height)))
    boundary = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    line = BaselineLine(id='line_0', baseline=[(0, y), (width - 1, y)], boundary=boundary)
    return Segmentation(type='baselines', imagename=str(path), text_direction='horizontal-lr',
                        script_detection=False, lines=[line])


def read_line(recognizer: Any, rec_config: Any, path: Path, line_type: str, baseline_frac: float) -> LineLogits:
    with Image.open(path) as original:
        image = original.convert('RGB')
    segmentation = line_segmentation(path, *image.size, line_type, baseline_frac)
    records = list(recognizer.predict(image, segmentation, rec_config))
    if not records or records[0].logits is None:  # extraction failed: keep the line, empty, as the page path does
        return empty_line()
    if not hasattr(records[0].logits, 'float'):  # kraken's BBoxOCRRecord gives per-character tuples, not the matrix
        raise SystemExit(f'{line_type} records carry {type(records[0].logits).__name__} logits, not the CTC matrix; '
                         'use --line-type baseline')
    return LineLogits(records[0].prediction, *compress(records[0].logits))


def write_alphabet(engine: Engine, model: str, config_path: Path, out: Path) -> None:
    _, l2c, n_classes = engine.codec(model)
    (out / 'alphabet.json').write_text(json.dumps(
        {'l2c': {str(k): v for k, v in sorted(l2c.items())}, 'n_classes': n_classes, 'blank': 0,
         'config': str(config_path), 'model': model}, ensure_ascii=False, indent=1))


def select_pages(pages: dict[str, list[str]], wanted: str) -> dict[str, list[str]]:
    if wanted == 'all':
        return pages
    keep = {int(p) for p in wanted.split(',')}
    return {k: v for k, v in pages.items() if int(k) in keep}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True, help='split folder with pages.json and lines/')
    parser.add_argument('--pages', default='all', help="'all' or a comma list of pseudo-page numbers")
    parser.add_argument('--line-type', choices=('bbox', 'baseline'), default='bbox')
    parser.add_argument('--baseline-frac', type=float, default=0.75)
    parser.add_argument('--cache', type=Path, default=Path('outputs/cache'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    config = load_config(args.config)
    engine = Engine(args.cache, args.device, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    write_alphabet(engine, config.rec.model, args.config, args.out)
    recognizer = engine._recognizer(config.rec.model)
    rec_config = engine._rec_config_cls(**engine._common, num_line_workers=0, padding=config.rec.padding,
                                        no_legacy_polygons=config.rec.no_legacy_polygons, return_logits=True)
    seed_everything(args.seed)
    pages = select_pages(json.loads((args.data / 'pages.json').read_text(encoding='utf-8')), args.pages)
    start, n_lines, n_empty = time.time(), 0, 0
    for number, ids in sorted(pages.items(), key=lambda kv: int(kv[0])):
        logits = [read_line(recognizer, rec_config, args.data / 'lines' / f'{i}.png', args.line_type,
                            args.baseline_frac) for i in ids]
        arrays: dict[str, np.ndarray] = {}
        for i, line in enumerate(logits):
            arrays[f'idx_{i}'], arrays[f'val_{i}'] = line.top_idx, line.top_val
            arrays[f'greedy_{i}'] = np.array(line.prediction)
        np.savez_compressed(args.out / f'page_{int(number):02d}.npz', n_lines=len(logits), **arrays)
        n_lines += len(logits)
        n_empty += sum(1 for line in logits if not len(line.top_idx))
        logger.info('page %s: %d lines', number, len(logits))
    params = {**{k: str(v) for k, v in vars(args).items()}, 'model': config.rec.model, 'padding': config.rec.padding,
              'pages': len(pages), 'lines': n_lines, 'empty_lines': n_empty, 'seconds': round(time.time() - start, 1)}
    (args.out / 'params.json').write_text(json.dumps(params, indent=1))
    logger.info('%d pages, %d lines (%d empty) in %.0fs', len(pages), n_lines, n_empty, params['seconds'])


if __name__ == '__main__':
    main()
