"""Compact columns and masks for unframed signs on complex artwork."""

import cv2
import numpy as np
import pytest

from app.ocr import artwork, contact, latin_column
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.ocr.pipeline import _visible_room, normalize
from app.ocr.recognizer_ja import complete_vertical_date


def _column(box):
    return Bubble(box, [Detection(box, 0.95)], "vertical")


def test_color_sign_preserves_stray_outline_fragments_but_removes_punctuation():
    core = np.zeros((80, 140), bool)
    core[24:51, 39:85] = True
    core[27:30, 15] = True  # a few low-contrast pixels of a rail
    core[42:45, 121] = True  # detached dark terminal mark
    core[37:39, 103] = True  # faint stroke inside the word
    contrast = np.full(core.shape, 160, np.float32)
    contrast[:, 15] = contrast[:, 103] = 90
    allowed = np.zeros_like(core)
    allowed[14:69, 15:122] = True
    mask = cv2.dilate(np.uint8(core), None, iterations=5)
    artwork._keep_art_at_edges(mask, core, allowed, contrast, 5)
    assert not mask[:, :25].any()
    assert mask[41, 121] and mask[37, 103] and mask[26, 42]


def test_cropped_ellipse_keeps_layout_on_the_side_with_the_ink():
    paper = np.zeros((315, 258), np.uint8)
    cv2.ellipse(paper, (151, 157), (151, 157), 0, 0, 360, 1, -1)
    text = Box(11, 99, 36, 201)
    room = contact._anchored_room(paper, text)
    assert room and room.crop(paper).all()
    assert room.x1 < text.x2 and room.x2 > text.x1
    assert _visible_room(room, normalize(text, 258, 315), 258, 315)
    separated = Box(36, 100, 101, 193)
    assert _visible_room(separated, normalize(text, 258, 315), 258, 315) is None
    assert _visible_room(Box(35, 100, 101, 193), normalize(text, 7000, 5000), 7000, 5000) is None


def test_standalone_columns_require_repeated_gutters():
    a, b = Box(160, 10, 187, 91), Box(161, 116, 188, 182)
    joined = _column(a.union(b))
    joined.lines = [Detection(a, 0.98), Detection(b, 0.99)]
    peers = [_column(Box(36, 15, 51, 95)), _column(Box(33, 119, 54, 188))]
    assert contact._label_rows(joined, [joined]) is None
    assert contact._label_rows(joined, [joined, peers[0]]) is None
    assert [g.box for g in contact._label_rows(joined, [joined, *peers])] == [a, b]
    joined.bubble_box = joined.box
    assert contact._label_rows(joined, [joined, *peers]) is None


def test_vertical_date_requires_both_readings_and_correct_position():
    rgb = np.zeros((255, 190, 3), np.uint8)
    box = Box(51, 61, 93, 216)
    other = _column(Box(59, 20, 86, 52))

    def run(name, read):
        return complete_vertical_date(rgb, box, name, [(1, other)], read)

    assert run("月７日", lambda _: ("７月７日", 0.97))[:3] == (1, box.union(other.box), "７月７日")
    assert run("月７日", lambda _: ("１４月７日", 0.97)) is None
    assert run("月が綺麗", lambda _: pytest.fail("not a date")) is None
    answers = iter([("７月７日", 0.98), ("８月７日", 0.96)])
    assert run("月７日", lambda _: next(answers)) is None
    other.bubble_box = other.box
    assert run("月７日", lambda _: pytest.fail("different balloon")) is None


def test_word_from_upright_capitals_uses_letter_order():
    rgb = np.full((204, 90, 3), 254, np.uint8)
    for j, ch in enumerate("CLICK"):
        cv2.putText(rgb, ch, (30, 35 + 31 * j), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    group = _column(Box(24, 9, 59, 166))
    choices = []

    def read(row, model):
        assert row.shape[1] > 2 * row.shape[0]
        choices.append(model)
        return "CLICK", 0.93

    assert latin_column.reread(rgb, group, "LJ", 0.45, read) == ("CLICK", 0.93, True)
    assert choices == ["latin"]
    assert latin_column.reread(rgb, group, "HELLO", 0.97, read) is None
    assert latin_column.reread(rgb, group, "??", 0.31, lambda *_: ("HELLO", 0.99)) == (
        "HELLO",
        0.99,
        False,
    )
    for word in ("spring", "bring", "hello", "tomorrow", "tapwater", "climate"):
        assert not latin_column.sound(word)


@pytest.mark.parametrize("slant", [-0.32, 0.31])
def test_oblique_sign_keeps_border_and_uses_its_own_paper(slant):
    # Ground truth for true text over a tilted plaque on another color.
    h, w = 256, 354
    base = np.full((h, w, 3), (184, 148, 112), np.uint8)
    border = np.zeros((h, w), np.uint8)
    cv2.rectangle(border, (85, 91), (272, 160), 255, 2)
    cv2.rectangle(base, (85, 91), (272, 160), (50, 28, 17), 2)
    truth = base.copy()
    cv2.putText(base, "NORTH", (108, 143), cv2.FONT_HERSHEY_DUPLEX, 1.2, (9, 9, 8), 3, cv2.LINE_AA)
    affine = np.float32([[1, 0, 0], [slant, 1, -w * slant / 2]])

    def warp(a):
        return cv2.warpAffine(a, affine, (w, h), borderMode=cv2.BORDER_REPLICATE)

    layer = warp(base)
    blank = warp(truth)
    rail = warp(border)
    polygon = cv2.transform(
        np.array([[[98, 110], [264, 110], [264, 150], [98, 150]]], np.float32), affine
    )[0]
    x, y, fw, fh = cv2.boundingRect(polygon)
    b = Box(x, y, x + fw, y + fh)
    area = b.pad(9, w, h)
    window = Box(0, 0, w, h)
    group = Bubble(b, [Detection(b, 0.98, tuple(map(tuple, polygon.astype(int))))], "horizontal")
    allowed = np.ones((h, w), bool)
    area.crop(allowed)[:] = False
    assert artwork.needs_repair(area.crop(layer), area.crop(layer))
    alpha, colors = artwork.repair(layer, area, group, np.zeros_like(border), window, allowed)
    repaired = layer.copy()
    area.crop(repaired)[alpha > 0] = colors[alpha > 0]
    foreground = cv2.absdiff(layer, blank).max(axis=2) > 95
    assert np.mean(cv2.absdiff(repaired, blank).max(axis=2)[foreground] > 36) < 0.08
    assert np.array_equal(repaired[rail == 255], blank[rail == 255])


def test_screen_transfer_does_not_replace_a_pattern_by_a_flat_strip():
    y, x = np.indices((86, 250))
    gray = (158 + (0.12 * x).astype(int) - 65 * ((x % 5 < 2) & (y % 4 < 2))).astype(np.uint8)
    cover = (y >= 29) & (y < 57) & (x > 32) & (x < 229)
    touched = gray.copy()
    touched[cover] = 0
    safe = cv2.dilate(cover.astype("uint8"), None, iterations=5) == 0
    out = artwork._tone_transfer(touched, cover, safe, False, 28)
    assert np.mean(np.abs(out[cover] - gray[cover])) < 10
    assert np.std(out[cover]) > 22
