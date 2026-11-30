"""GERMANA strokes are stored in editing order; transcriptions follow reading order (records/e22/README.md, 2026-11-30)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

from e22_prepare_germana import page_pitch, reading_order, width_length_r  # noqa: E402  (path set above)


def stroke(y: float, x0: float = 80, x1: float = 900) -> np.ndarray:
    return np.array([[x0, y], [x1, y + 2]], float)


def test_reading_order_sorts_shuffled_and_reversed_strokes() -> None:
    ys = [878, 172, 1392, 125, 601]
    assert [ys[i] for i in reading_order([stroke(y) for y in ys])] == sorted(ys)
    assert reading_order([stroke(y) for y in (300, 200, 100)]) == [2, 1, 0]


def test_reading_order_skips_empty_strokes() -> None:
    assert reading_order([stroke(200), np.zeros((0, 2)), stroke(100)]) == [2, 0]


def test_pitch_is_right_once_lines_are_in_reading_order() -> None:
    ys = [136 + 46.5 * k for k in range(10)]
    shuffled = [ys[i] for i in (7, 2, 9, 0, 5, 1, 8, 3, 6, 4)]
    lines = [(stroke(y), 't', 'SP') for y in shuffled]
    ordered = [lines[i] for i in reading_order([b for b, _, _ in lines])]
    assert abs(page_pitch(ordered, 63.0) - 46.5) < 1


def test_width_length_r_separates_right_and_wrong_pairing() -> None:
    lengths = [60, 20, 55, 10, 62, 30]
    rows = [{'reference': 'x' * n} for n in lengths]
    right = [np.zeros((10, 14 * n)) for n in lengths]
    wrong = [np.zeros((10, 14 * n)) for n in reversed(lengths)]
    assert width_length_r(rows, right) > 0.99
    assert width_length_r(rows, wrong) < 0
