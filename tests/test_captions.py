import base64
from functools import reduce

import cv2
import numpy as np
import pytest

from app.ocr import bg_blender, captions
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble, split_columns
from app.ocr.recognizer_ml import MultilingualRecognizer


def line(x, y, w=86, h=24):
    return Detection(
        Box(x, y, x + w, y + h), 0.99, ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    )


def group(lines):
    return Bubble(reduce(Box.union, (d.box for d in lines)), lines, "horizontal")


def test_offset_stacks_share_only_a_corner():
    above = [line(126, 12), line(124, 40), line(127, 68)]
    below = [line(62, 83), line(60, 111), line(62, 139)]
    pair = group(above + below)
    top, bottom = split_columns(pair)
    assert top.lines == above and bottom.lines == below
    # A wide paragraph with indented lines still covers the same column.
    paragraph = group([line(x, y, 172) for x, y in [(32, 0), (32, 27), (84, 55), (84, 82)]])
    assert split_columns(paragraph) == [paragraph]
    one = group(above + below[:1])
    assert split_columns(one) == [one]


def test_corner_does_not_paint_previous_text_back():
    rgb = np.full((100, 100, 3), 120, np.uint8)
    first = Box(48, 4, 92, 52)
    second = Box(8, 43, 58, 96)
    rgb[45:49, 51:56] = 12
    clean = second.crop(rgb).copy()
    clean[6:9, 42:46] = 180
    alpha = bg_blender._corner_alpha(rgb, second, clean, [first])
    data = bg_blender._encode_patch(clean, True, alpha)
    raw = base64.b64decode(data.split(",")[1])
    patch = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert patch[3, 45, 3] == 0 and patch[7, 43, 3] == 255 and patch[20, 20, 3] == 255
    assert bg_blender._corner_alpha(rgb, second, clean, [second]) is None


def test_color_heading_with_separate_credits():
    lines = [
        line(5, 5, 302, 37),
        line(43, 52, 100, 20),
        line(165, 52, 140, 20),
        line(43, 80, 145, 20),
    ]
    rgb = np.full((120, 320, 3), 250, np.uint8)
    for d in lines:
        d.box.crop(rgb)[4:12, 4:-4] = 0
    g = group(lines)
    assert captions.split_heading(rgb, g) == [g]
    lines[0].box.crop(rgb)[4:12, 4:-4] = [196, 10, 100]
    assert [p.lines for p in captions.split_heading(rgb, g)] == [[d] for d in lines]


def caption_page():
    rgb = np.full((230, 156, 3), [69, 120, 181], np.uint8)
    lines = [line(35, 52 + i * 31) for i in range(5)]
    for d in lines:
        crop = d.box.crop(rgb)
        for x in [3, 18, 33, 48, 63]:
            crop[1:23, x : x + 13] = 255
            crop[3:21, x + 2 : x + 11] = [18, 45, 90]
    return rgb, lines


def test_regular_horizontal_words_over_art_join_only_with_keylines():
    rgb, lines = caption_page()
    g = group(lines)
    assert captions.horizontal_stack(g)
    parts = [group(lines[:3]), group(lines[3:])]
    assert captions.join_continuations(rgb, parts, {}) == [g]
    tail = [group(lines[:4]), group(lines[4:])]
    assert captions.join_continuations(rgb, tail, {}) == [g]
    ruled = rgb.copy()
    ruled[171:173] = 0
    assert captions.join_continuations(ruled, tail, {}) == tail
    plain = rgb.copy()
    plain[(plain == 255).all(axis=2)] = [69, 120, 181]
    assert captions.join_continuations(plain, parts, {}) == parts
    assert captions.outlined_rows(plain, g) is None
    cream = rgb.copy()
    cream[cream[:, :, 0] > 60] = [255, 243, 201]
    assert captions.outlined_rows(cream, g) is None
    lettering = captions.outlined_rows(rgb, g)
    assert lettering is not None
    data = bg_blender.make_patch(rgb, lettering.frame, lettering=lettering)
    raw = base64.b64decode(data.split(",")[1])
    clean = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    assert np.max(np.abs(clean - [69, 120, 181])) <= 1


@pytest.mark.parametrize(
    ("reading", "confidence", "expected"),
    [
        ("Isaved", 0.96, "I"),
        ("I saved", 0.95, "I"),
        ("1 saved", 0.98, None),
        ("I heard", 0.99, None),
        ("I saved", 0.61, None),
    ],
)
def test_leading_letter_must_match_existing_word(reading, confidence, expected):
    rgb, lines = caption_page()
    g = group(lines)
    assert captions.leading_glyph(rgb, g) is None
    rgb[21:44, 72:83] = 255
    rgb[23:42, 74:81] = [20, 52, 107]
    candidate = captions.leading_glyph(rgb, g)
    assert candidate.box == Box(72, 21, 83, 44)
    reader = object.__new__(MultilingualRecognizer)
    reader._line = lambda image, lang: (reading, confidence)
    assert reader.leading_letter(rgb, candidate, lines[0], "saved the world") == expected
