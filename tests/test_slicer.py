import numpy as np

from app.config import Settings
from app.ocr.detector import Box, Detection
from app.ocr.pipeline import normalize
from app.ocr.slicer import detect_page, slice_ranges


def test_trigger_and_exact_overlap():
    cfg = Settings()
    assert list(slice_ranges(1000, 2000, cfg)) == [(0, 2000)]
    assert list(slice_ranges(800, 1760, cfg)) == [(0, 1760)]
    assert list(slice_ranges(800, 1761, cfg)) == [(0, 1400), (1240, 1761)]
    assert list(slice_ranges(800, 3600, cfg)) == [(0, 1400), (1240, 2640), (2480, 3600)]
    assert list(slice_ranges(1600, 2001, cfg)) == [(0, 1400), (1240, 2001)]


def test_seam_prefers_intact_box_then_higher_score():
    tiles = iter(
        [
            [Detection(Box(20, 1360, 200, 1400), 0.99), Detection(Box(19, 1280, 206, 1310), 0.8)],
            [
                Detection(Box(20, 120, 201, 186), 0.86, ((20, 120), (201, 186))),
                Detection(Box(20, 40, 207, 70), 0.93),
            ],
        ]
    )
    result = detect_page(np.zeros((2100, 800, 3), np.uint8), lambda _: next(tiles), Settings())
    assert result == [
        Detection(Box(20, 1360, 201, 1426), 0.86, ((20, 1360), (201, 1426))),
        Detection(Box(20, 1280, 207, 1310), 0.93),
    ]


def test_long_column_and_top_clipped_duplicate():
    tiles = iter(
        [
            [Detection(Box(20, 1010, 61, 1400), 0.93), Detection(Box(89, 1210, 150, 1300), 0.8)],
            [Detection(Box(20, 0, 62, 470), 0.86), Detection(Box(90, 1, 151, 61), 0.99)],
        ]
    )
    result = detect_page(np.zeros((2100, 800, 3), np.uint8), lambda _: next(tiles), Settings())
    assert [d.box for d in result] == [Box(20, 1010, 62, 1710), Box(89, 1210, 150, 1300)]


def test_rounding_at_bottom_right():
    assert normalize(Box(9998, 9999, 10000, 10000), 10000, 10000) == [999, 999, 1000, 1000]
    assert normalize(Box(0, 0, 800, 3600), 800, 3600) == [0, 0, 1000, 1000]
