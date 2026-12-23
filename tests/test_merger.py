import numpy as np

from app.ocr.detector import Box, Detection
from app.ocr.merger import is_sfx, merge_detections


def page():
    return np.full((400, 400, 3), 255, np.uint8)


def line(*coords):
    return Detection(Box(*coords), 0.95)


def test_columns_ruby_and_word_fragment():
    raw = [
        line(60, 20, 90, 170),
        line(112, 30, 145, 180),
        line(149, 44, 159, 85),
        line(108, 184, 151, 213),
    ]
    (bubble,) = merge_detections(raw, page())
    assert bubble.box == Box(60, 20, 159, 213)
    assert bubble.japanese_crop() == Box(60, 20, 145, 213)
    assert bubble.orientation == "vertical" and len(bubble.lines) == 4
    assert len(merge_detections(raw, page(), merge=False)) == 4


def test_horizontal_stacks_and_left_first_with_jitter():
    raw = [line(20, 30, 100, 55), line(120, 27, 194, 55), line(32, 64, 192, 90)]
    (group,) = merge_detections(raw, page(), "en")
    assert group.lines == raw and group.orientation == "horizontal"


def test_panel_rules_stop_nearby_merges():
    img = page()
    img[:, 90:93] = 10
    img[67:70, :] = 0
    columns = [line(50, 100, 83, 205), line(104, 100, 138, 208)]
    rows = [line(20, 32, 160, 60), line(20, 76, 160, 104)]
    for raw in (columns, rows):
        assert len(merge_detections(raw, page())) == 1
        assert len(merge_detections(raw, img)) == 2


def test_curved_outline_and_reversed_text():
    raw = [line(50, 100, 83, 205), line(104, 100, 138, 208)]
    img = page()
    for y in range(100, 206):
        x = 88 + round((y - 153) ** 2 / 250)
        img[y, x : x + 2] = 0
    assert len(merge_detections(raw, img)) == 2
    assert len(merge_detections(raw, np.full_like(img, 28))) == 1


def test_reading_direction_and_bands():
    left = line(30, 12, 160, 45)
    right = line(246, 20, 384, 53)
    low = line(240, 280, 390, 310)
    for lang, direction, first in (
        ("ja", "auto", right),
        ("en", "auto", left),
        ("ja", "ltr", left),
        ("ko", "rtl", right),
    ):
        groups = merge_detections([low, right, left], page(), lang, direction)
        assert groups[0].box == first.box and groups[-1].box == low.box
        assert [g.reading_order for g in groups] == [0, 1, 2]
    verticals = [line(23, 20, 48, 157), line(305, 15, 340, 155)]
    assert merge_detections(verticals, page(), "auto")[0].box == verticals[1].box


def test_short_isolated_effect():
    (group,) = merge_detections([line(15, 20, 150, 71)], page())
    assert is_sfx(group, "ドン！", 0.9, True)
    assert not is_sfx(group, "はい", 0.9, False)
    assert not is_sfx(group, "It's time!", 0.9, True)


def test_short_questions_and_replies_survive_sfx_filter():
    (group,) = merge_detections([line(15, 20, 60, 179)], page())
    for text in ("はい", "待って", "いや", "誰？", "本当？", "왜?", "Who?"):
        assert not is_sfx(group, text, 0.95, True)
    for text in ("ガタン", "ドン！", "ざっ", "わわ", "BAM"):
        assert is_sfx(group, text, 0.95, True)
    assert is_sfx(group, "はい", 0.42, True)


def test_tall_callout_does_not_swallow_a_dialogue_stack():
    raw = [line(5, 15, 202, 90), line(212, 30, 280, 50), line(220, 54, 267, 73)]
    bubbles = merge_detections(raw, page(), "en")
    assert [b.lines for b in bubbles] == [raw[:1], raw[1:]]
