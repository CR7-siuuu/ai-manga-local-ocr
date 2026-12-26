"""Small upright double balloons at the edge of a reader image."""

import cv2
import numpy as np
import pytest

from app.ocr import balloon_recovery as recovery
from app.ocr import balloons
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from benchmarks.balloons.train import panels


def tiny_pair():
    _, image, _ = next(row for row in panels("train") if row[0] == "3/1")
    return cv2.resize(image[:, :, ::-1], (80, 160), interpolation=cv2.INTER_AREA)


def test_recovery_requires_evidence_in_both_lobes():
    rgb = np.full((860, 700, 3), 117, np.uint8)
    rgb[150:310, 220:300] = tiny_pair()
    scans = []

    def detect(crop):
        scans.append(crop.shape)
        h, w = crop.shape[:2]
        return [
            Detection(Box(w * 5 // 10, h // 5, w * 8 // 10, h * 4 // 10), 0.9),
            Detection(Box(w // 6, h * 6 // 10, w // 2, h * 8 // 10), 0.9),
        ]

    assert recovery.recover(rgb, [], lambda _: [], "auto", "ja") == []
    result = recovery.recover(rgb, [], detect, "auto", "ja")
    assert len(scans) == 1 and 160 < scans[0][0] < 500
    assert len(result) == 2
    assert result[0].erase_box.y2 <= result[1].erase_box.y1
    for g in result:
        assert g.bubble_box and g.erase_box.union(g.box) == g.erase_box
        assert 220 < g.erase_box.x1 < g.erase_box.x2 < 300


@pytest.mark.parametrize("flip", [0, 1, 2, 3])
def test_only_page_edges_can_have_no_erase_margin(flip):
    rgb = np.full((260, 210, 3), 79, np.uint8)
    rgb[:145, :64] = 255
    rgb[10:145, 57:64] = 79
    rgb[130:145, :57] = 79
    for y in range(0, 111, 16):
        rgb[y : y + 8, 18:28] = 25
        rgb[y + 2 : y + 7, 35:42] = 12
    if flip & 1:
        rgb = rgb[:, ::-1]
    if flip & 2:
        rgb = rgb[::-1]
    rgb = np.ascontiguousarray(rgb)
    original = Box(166, 145, 194, 258) if flip == 3 else Box(16, 2, 44, 115)
    if flip == 1:
        original = Box(166, 2, 194, 115)
    if flip == 2:
        original = Box(16, 145, 44, 258)
    line = Detection(original, 0.96)
    group = Bubble(original, [line], "vertical")
    (item,) = recovery.recover(rgb, [group], lambda _: [], "auto", "ja")
    assert item.erase_box is not None
    assert item.erase_box.y2 == 260 if flip & 2 else item.erase_box.y1 == 0
    assert not np.any(item.erase_box.crop(rgb) == 79)
    assert item.bubble_box


def test_wide_blank_edges_and_unbounded_pages_are_ignored():
    edge = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0], bool)
    recovery._seal(edge, 3)
    assert edge.tolist() == [False, True, True, True, True, False, False, False, False, True, False]
    rgb = np.full((540, 380, 3), 255, np.uint8)
    rgb[100:200, 5:29] = 0
    assert not list(recovery._patches(rgb))
    assert balloons._paper(rgb, Box(0, 95, 38, 210)) is None


def top_row(pad=0):
    # Two narrow white balloons with a colored illustration in the gap.
    rgb = np.full((450, 320, 3), 255, np.uint8)
    rgb[pad : pad + 181] = 125
    for x in (45, 215):
        rgb[pad : pad + 158, x - 2 : x + 56] = 10
        rgb[pad : pad + 156, x : x + 54] = 255
        for y in range(pad + 7, pad + 139, 16):
            rgb[y : y + 9, x + 14 : x + 23] = 22
            rgb[y : y + 9, x + 30 : x + 39] = 27
    rgb[pad + 24 : pad + 120, 122:192] = (232, 190, 148)
    left = Detection(Box(40, pad, 103, pad + 163), 0.93)
    false = Detection(Box(122, pad + 24, 192, pad + 120), 0.99)
    right = Detection(Box(212, pad, 273, pad + 163), 0.95)
    return rgb, left, false, right


@pytest.mark.parametrize("pad", [0, 32])
def test_prevent_detector_join_across_illustration(pad):
    rgb, left, art, right = top_row(pad)

    def fragments(roi):
        return [Detection(Box(24, 26, 46, 48), 0.98), Detection(Box(83, 146, 107, 170), 0.97)]

    pending, singles, _ = recovery.partition(rgb, [left, art, right], fragments)
    assert pending == [] and len(singles) == 2
    for item, x in zip(sorted(singles, key=lambda g: g.box.x1), (45, 215), strict=True):
        assert item.box.x1 == x + 14 and item.box.x2 == x + 39
        for area in (item.erase_box, item.bubble_box):
            assert x < area.x1 < area.x2 < x + 54
            assert pad <= area.y1 < area.y2 <= pad + 156
        assert item.erase_box.union(item.box) == item.erase_box


def test_confirmed_text_in_gap_or_outside_edge_context_survives():
    rgb, left, text, right = top_row()

    def repeat(_):
        return [Detection(Box(13, 13, 151, 203), 0.90)]

    pending, singles, _ = recovery.partition(rgb, [left, text, right], repeat)
    assert len(singles) == 2 and pending == [text]
    assert recovery.partition(rgb, [text], lambda _: [])[0] == [text]


def test_small_reply_recovers_final_mark_only_with_detection():
    rgb = np.full((240, 320, 3), 100, np.uint8)
    rgb[88:153, 7:38] = 255
    for y in (98, 113, 132):
        rgb[y : y + 10, 18:27] = 20
    missing_end = Detection(Box(18, 98, 27, 124), 0.95)
    assert recovery.partition(rgb, [], lambda _: [])[1] == []

    def rescan(crop):
        return [Detection(Box(16, 14, 38, crop.shape[0] - 14), 0.94)]

    pending, (result,), _ = recovery.partition(rgb, [missing_end], rescan)
    assert not pending and result.box.y2 == 142
    assert 142 < result.erase_box.y2 < 153
