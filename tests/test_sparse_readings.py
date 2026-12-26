"""Small endings, tilted notes and labels that partly share a speech outline."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.ocr import balloon_recovery, paper
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.ocr.recognizer_ja import reread_japanese
from app.ocr.recognizer_ml import MultilingualRecognizer


def test_long_reply_at_a_faint_border_needs_two_aligned_high_confidence_glyphs():
    rgb = np.full((360, 420, 3), 255, np.uint8)
    cv2.ellipse(rgb, (184, 170), (45, 82), 0, 0, 360, (237, 237, 237), 2)
    for y in (108, 171):
        cv2.rectangle(rgb, (176, y), (191, y + 14), (0, 0, 0), 2)
    rgb[125:169, 183:185] = 0
    for y in range(195, 234, 7):
        rgb[y : y + 3, 183:186] = 0
    neighbors = [
        Bubble(Box(40, 42, 69, 175), [], "vertical"),
        Bubble(Box(300, 154, 323, 289), [], "vertical"),
    ]

    def run(score, offset=0):
        def detect(tile):
            h, w = tile.shape[:2]
            assert 150 < w < 205 and 290 < h < 340
            return [
                Detection(Box(w // 2 - 14, 40, w // 2 + 14, 69), 0.96),
                Detection(Box(w // 2 - 14 + offset, 167, w // 2 + 14 + offset, 194), score),
            ]

        return balloon_recovery.short_replies(rgb, neighbors, detect, "auto", "ja")

    assert run(0.72) == neighbors
    assert run(0.96, offset=24) == neighbors
    restored = run(0.97)
    assert len(restored) == 3
    recovered = next(b for b in restored if b.bubble_box)
    assert recovered.erase_box.y2 > 230
    assert recovered.bubble_box.x1 < 180 < recovered.bubble_box.x2


def _message():
    rgb = np.full((260, 280, 3), 96, np.uint8)
    rgb[20:230, 40:183] = 255
    for x in (77, 116):
        for y in (44, 73, 103):
            cv2.rectangle(rgb, (x, y), (x + 15, y + 17), (0, 0, 0), 2)
        rgb[120:175, x + 6 : x + 9] = 0
        cv2.rectangle(rgb, (x, 178), (x + 14, 195), (0, 0, 0), 2)
    groups = [
        Bubble(
            Box(75, 42, 134, 151),
            [Detection(Box(x, 42, x + 20, 151), 0.95) for x in (75, 114)],
            "vertical",
        ),
        Bubble(Box(77, 176, 92, 196), [Detection(Box(77, 176, 92, 196), 0.91)], "vertical"),
        Bubble(Box(116, 176, 131, 196), [Detection(Box(116, 176, 131, 196), 0.89)], "horizontal"),
    ]
    return rgb, groups


def test_fragments_after_long_marks_share_one_verified_eraser_and_reread_in_column_order():
    rgb, groups = _message()
    (merged,) = paper.refine_groups(rgb, groups, {}, vertical=True)
    assert len(merged.lines) == 4
    room, info = paper.typeset(rgb, merged)
    assert room and info and info.ink.y2 >= 196
    assert info.mask[181 - info.y, 116 - info.x] == 1
    replies = iter([("もしもし", 0.93), ("わたしです", 0.95)])
    text, score = reread_japanese(rgb, merged, "???", 0.45, lambda image: next(replies))
    assert text == "もしもしわたしです" and score > 0.92
    assert reread_japanese(rgb, merged, "OK", 0.97, None) == ("OK", 0.97)


@pytest.mark.parametrize("separator", [255, 0])
def test_break_or_outline_prevents_stealing_a_detached_reply(separator):
    rgb, groups = _message()
    rgb[145:173, 40:183] = separator
    assert paper.refine_groups(rgb, groups, {}, vertical=True) == groups


def test_aligned_note_uses_the_polygons_only_with_clear_improvement():
    rgb = np.full((225, 250, 3), 255, np.uint8)
    lines = [
        Detection(
            Box(28, y, 204, y + 51), 0.96, ((28, y + 32), (204, y), (204, y + 19), (28, y + 51))
        )
        for y in (22, 57, 92)
    ]
    group = Bubble(Box(28, 22, 204, 143), lines[::-1], "horizontal")
    values = iter(["いつも", "大変", "ありがとう"])

    def read(strip):
        assert strip.shape[1] > 5 * strip.shape[0]
        return next(values), 0.93

    assert reread_japanese(rgb, group, "?", 0.4, read)[0] == "いつも大変ありがとう"
    assert reread_japanese(rgb, group, "原文", 0.4, lambda _: ("なんだ", 0.55)) == ("原文", 0.4)
    group.lines[0] = Detection(Box(28, 22, 204, 48), 0.99)
    assert reread_japanese(rgb, group, "原文", 0.4, None) == ("原文", 0.4)


def test_dark_multiline_label_excludes_foreground_bubble_and_requires_a_real_plate():
    rgb = np.full((340, 320, 3), 153, np.uint8)
    rgb[123:263, 142:275] = 6
    mask = np.zeros((219, 192), np.uint8)
    cv2.ellipse(mask, (95, 106), (91, 102), 0, 0, 360, 1, -1)
    surface = Box(12, 18, 204, 237)
    surface.crop(rgb)[mask > 0] = 255
    for y in (154, 180, 209, 244):
        cv2.putText(rgb, "TOP", (201, y), 0, 0.93, (250, 250, 250), 2)
    # A tiny detached stroke lies close to the curve but is still
    # completely surrounded by the black of the plate.
    before = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    ys, xs = np.nonzero((before > 4.2) & (before <= 4.9))
    x, y = next(
        (u + surface.x1, v + surface.y1)
        for u, v in zip(xs, ys, strict=True)
        if 163 <= u + surface.x1 <= 189 and 142 < v + surface.y1 < 201
    )
    rgb[y - 1 : y + 2, x : x + 3] = 251
    region = Box(158, 127, 270, 256)
    text = Box(163, 132, 265, 251)
    rect, alpha, color = paper.dark_sign(rgb, region, text, [(surface, mask)])
    assert np.all(color == 6) and rect.x1 > 192
    assert alpha[154 - 127, 207 - 158] == 255
    assert alpha[y - region.y1, x - region.x1] == 255
    assert not alpha[5:19, :26].any()
    assert np.all(alpha[:2] == 0)
    rgb[region.y1 : region.y2, region.x1 : region.x2] = 120
    assert paper.dark_sign(rgb, region, text, [(surface, mask)]) is None


def test_header_above_a_pictogram_leaves_the_drawing_and_slope_intact():
    img = np.full((300, 340, 3), 93, np.uint8)
    cv2.fillConvexPoly(img, np.array([[48, 58], [272, 37], [272, 268], [48, 288]]), (255,) * 3)
    for x in range(58, 261, 31):
        cv2.putText(img, "A", (x, 97 - (x - 58) // 10), 0, 0.91, (0, 0, 0), 3)
    cv2.circle(img, (155, 144), 22, (0, 0, 0), 2)
    b = Box(56, 52, 266, 101)
    rect, data = paper.typeset(img, Bubble(b, [Detection(b, 0.97)], "horizontal"))
    assert rect and data and rect.y2 < 120 and data.ink.y2 < 115
    alpha, _ = paper.eraser(data, Box(43, 36, 280, 170), True)
    assert not alpha[120 - 36 :].any()
    assert not alpha[:7].any()


def test_digit_cannot_move_between_words_without_two_other_voters():
    rgb = np.full((25, 141, 3), 255, np.uint8)
    line = Detection(Box(0, 0, 141, 25), 0.95)

    def result(a, b, text="AT2081S"):
        reads = {"latin": (a, 0.98), "zh-CN": (b, 0.91)}
        reader = SimpleNamespace(_line=lambda _, language: reads[language])
        return MultilingualRecognizer._latin_number_boundary(reader, rgb, line, text, 0.85)

    assert result("AT 208 IS", "AT 208 IS") == ("AT 208 IS", 0.98)
    assert result("AT 208 IS", "AT 2081S") == ("AT2081S", 0.85)
    assert result("AT 308 IS", "AT 308 IS") == ("AT2081S", 0.85)
    assert result("AT 208 IS", "AT 208 IS", "AT 2081") == ("AT 2081", 0.85)


@pytest.mark.parametrize("vertical", [True, False])
def test_detached_single_row_is_read_with_its_lobe_only(vertical):
    page = np.full((245, 275, 3), 70, np.uint8)
    for center, axes in [((90, 62), (51, 30)), ((128, 119), (67, 48))]:
        cv2.ellipse(page, center, axes, 0, 0, 360, (255,) * 3, -1)
    a, b = Box(62, 46, 116, 78), Box(83, 120, 171, 148)
    glyph = Box(121, 97, 134, 115)
    for box in (a, b):
        cv2.rectangle(page, (box.x1 + 4, box.y1 + 5), (box.x2 - 4, box.y2 - 7), (0,) * 3, 2)
    cv2.rectangle(page, (123, 98), (132, 112), (0,) * 3, 2)
    phrase = Bubble(a.union(b), [Detection(a, 0.97), Detection(b, 0.96)], "horizontal")
    single = Bubble(glyph, [Detection(glyph, 0.94)], "vertical")
    groups = [phrase, single]
    first, last = paper.refine_groups(page, groups, {}, vertical=vertical)
    assert first.box == a and last.box.y1 <= glyph.y1 and last.box.y2 == b.y2
    assert last.orientation == "horizontal" and len(last.lines) == 2
    assert last.lines[0].box.union(glyph) == last.lines[0].box
    assert first.paper_slice and last.paper_slice
    a1, a2 = (paper.typeset(page, x)[0] for x in (first, last))
    assert a1.y2 <= a2.y1
    # A printed band is owned by the document reader. Do not consume it.
    assert single in paper.refine_groups(page, groups, {glyph: 2}, vertical=vertical)
    page[96:116, 120:136] = 255
    cv2.rectangle(page, (95, 98), (104, 112), (0,) * 3, 2)
    assert single in paper.refine_groups(page, groups, {}, vertical=vertical)


def test_colored_halo_does_not_expand_white_balloon_or_shrink_a_tinted_one():
    pixels = np.full((125, 244, 3), 255, np.uint8)
    pixels[:, 174:] = (221, 244, 253)
    mask = np.ones(pixels.shape[:2], np.uint8)
    ink = np.zeros_like(mask, dtype=bool)
    text = Box(35, 31, 157, 94)
    for i in range(3):
        y = 46 + 20 * i
        cv2.putText(pixels, "GO!", (62, y), 0, 0.52, (0,) * 3, 1)
    ink[:] = pixels[:, :, 1] < 170
    lines = [Detection(text, 0.96)]
    speech = Bubble(text, lines, "horizontal", paper_slice=(mask, ink, 0, 0))
    room, _ = paper.typeset(pixels, speech)
    assert room.x2 <= 174 and room.x1 < 35
    pixels[:, :174] = (220, 244, 254)
    same, _ = paper.typeset(pixels, speech)
    assert same == paper._inscribe(mask, text)
