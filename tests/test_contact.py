"""Geometry, ownership and direct-client controls for artwork lettering."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ocr import contact, small_text
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble, is_sfx


def _group(*boxes):
    union = boxes[0]
    for b in boxes[1:]:
        union = union.union(b)
    return Bubble(union, [Detection(b, 0.96) for b in boxes], "horizontal")


def _panel(color=(255, 255, 255), clipped=False):
    rgb = np.full((205, 400, 3), (158, 191, 204), np.uint8)
    cv2.ellipse(rgb, (100, 100), (120 if clipped else 90, 66), 0, 0, 360, color, -1)
    cv2.ellipse(rgb, (100, 100), (120 if clipped else 90, 66), 0, 0, 360, (18, 18, 20), 3)
    ink = (12, 12, 12) if np.mean(color) > 120 else (255, 255, 255)
    edge = 220 if clipped else 190
    cv2.putText(rgb, "WAIT", (edge - 102, 111), cv2.FONT_HERSHEY_SIMPLEX, 1, ink, 3)
    cv2.putText(rgb, "BOOM!", (edge + 4, 111), cv2.FONT_HERSHEY_SIMPLEX, 1, (9, 9, 9), 3)
    return rgb, Box(edge - 106, 85, edge - 7, 116), Box(edge, 85, edge + 111, 116), edge


@pytest.mark.parametrize(
    "color", [(255, 255, 255), (255, 225, 196), (148, 120, 181), (47, 81, 127), (45, 39, 57)]
)
@pytest.mark.parametrize("clip", [False, True])
def test_speech_contact_splits_one_crossing_detector(color, clip):
    rgb, a, b, edge = _panel(color, clip)
    group = _group(a.union(b))
    talk, art = contact.separate(rgb, [group], {}, "ltr", "en")
    assert talk.bubble_box and talk.paper_slice
    assert not art.bubble_box
    assert talk.box.x2 <= edge <= art.box.x1
    assert talk.lines[0].box.x2 < edge
    assert art.lines[0].box.x1 >= edge
    assert [talk.reading_order, art.reading_order] == [0, 1]


@pytest.mark.parametrize("turn", [1, 2, 3])
def test_all_sides_and_vertical_reading(turn):
    rgb, a, b, _ = _panel()

    def rotate(box):
        x, y, r, t = box
        w, h = rgb.shape[1], rgb.shape[0]
        for _ in range(turn):
            x, y, r, t = y, w - r, t, w - x
            w, h = h, w
        return Box(x, y, r, t)

    group = _group(rotate(a), rotate(b))
    parts = contact.separate(np.rot90(rgb, turn).copy(), [group], {}, "auto", "ja")
    assert len(parts) == 2
    (talk,) = [g for g in parts if g.paper_slice]
    assert talk.orientation == ("vertical" if turn % 2 else "horizontal")
    assert sum(d.box.w * d.box.h for d in talk.lines) <= a.w * a.h


def test_separate_effect_cannot_donate_its_white_keyline_to_a_dark_reply():
    reply = _group(Box(54, 53, 110, 78))
    sound = _group(Box(112, 48, 169, 84))
    owner = Box(24, 33, 80, 58)
    ink = np.zeros((100, 90), bool)
    ink[36:54, 26:73] = True
    ink[42:47, 85:90] = True
    ink[60:62, 65:67] = True
    surface = np.ones(ink.shape, np.uint8), ink, 30, 20
    _, only, _, _ = contact._owned_surface(surface, owner, reply, [reply, sound])
    assert not only[:, 85:].any()
    assert only[60:62, 65:67].all()
    assert np.array_equal(only[:, :80], ink[:, :80])
    assert ink[42:47, 85:90].all()


def test_white_keyline_cannot_bind_an_impact_to_the_balloon():
    path = Path(__file__).parent / "fixtures" / "outlined-impact.png"
    rgb = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)[:, :, ::-1].copy()
    group = _group(Box(48, 75, 314, 106))
    talk, effect = contact.separate(rgb, [group], {}, "ltr", "en")
    assert talk.paper_slice and not effect.bubble_box
    assert talk.box.x2 <= 200 < effect.box.x1
    assert talk.box.x1 < 54 and effect.box.x2 >= 310


def test_solid_dark_balloon_protected_when_a_caption_is_already_separate():
    rgb = np.full((330, 480, 3), 199, np.uint8)
    cv2.ellipse(rgb, (240, 103), (162, 66), 0, 0, 360, (46, 81, 128), -1)
    cv2.ellipse(rgb, (240, 103), (162, 66), 0, 0, 360, (16, 17, 20), 3)
    cv2.putText(rgb, "HELLO", (172, 151), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(rgb, "LATER", (190, 199), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    inner, outer = _group(Box(169, 127, 289, 156)), _group(Box(190, 176, 289, 204))
    contact.separate(rgb, [inner, outer], {}, "auto", "en")
    assert inner.paper_slice and inner.bubble_box
    assert not outer.paper_slice and not outer.bubble_box
    assert inner.bubble_box.y2 < outer.box.y1


def test_small_tinted_column_retains_the_first_character_near_the_rim():
    path = Path(__file__).parent / "fixtures" / "compact-mint.png"
    rgb = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)[:, :, ::-1].copy()
    group = _group(Box(59, 49, 79, 120), Box(61, 38, 73, 56), Box(37, 43, 57, 143))
    group.orientation = "vertical"
    result = contact.separate(rgb, [group], {}, "auto", "ja")
    assert result == [group]
    assert result[0].box.y1 == 38


def test_duplicate_inside_fragment_cannot_replace_the_full_reading():
    rgb, a, b, edge = _panel()
    overlap = Box(edge - 24, b.y1, b.x2, b.y2)
    talk, art = contact.separate(rgb, [_group(a, overlap)], {}, "ltr", "en")
    assert len(talk.lines) == 1 and talk.lines[0].box.w > 50
    assert art.box.x1 >= edge


def test_no_split_on_bricks_or_plain_caption_and_no_rewrite_of_printed_bands():
    rgb, a, b, _ = _panel()
    group = _group(a.union(b))
    assert contact.separate(rgb, [group], {group.box: 1}, "ltr", "en") == [group]
    rgb[:] = (147, 125, 108)
    for x in range(33, 400, 138):
        cv2.line(rgb, (x, 0), (x, 204), (109, 87, 70), 3)
    for y in range(24, 205, 63):
        cv2.line(rgb, (0, y), (399, y), (109, 87, 70), 3)
    cv2.putText(rgb, "REAL WORDS", (85, 111), cv2.FONT_HERSHEY_SIMPLEX, 1, (5, 5, 5), 2)
    assert contact.separate(rgb, [group], {}, "ltr", "en") == [group]
    assert group.paper_slice is None


def test_detached_first_character_does_not_import_a_horizontal_rule():
    rgb = np.full((230, 120, 3), 250, np.uint8)
    b = Box(45, 75, 71, 202)
    cv2.rectangle(rgb, (47, 54), (68, 56), (15, 15, 15), -1)
    line = Bubble(b, [Detection(b, 0.95)], "vertical")
    contact.recover_first_stroke(rgb, line)
    assert line.box.y1 == 54 and line.lines[0].box == line.box
    cv2.line(rgb, (0, 55), (119, 55), (15, 15, 15), 3)
    line = Bubble(b, [Detection(b, 0.95)], "vertical")
    contact.recover_first_stroke(rgb, line)
    assert line.box == b


def test_trace_through_a_chart_is_not_a_caption():
    rgb = np.full((55, 300, 3), 250, np.uint8)
    pts = [(i, int(26 + 16 * np.sin(i / 7))) for i in range(300)]
    cv2.polylines(rgb, [np.int32(pts)], False, (20, 20, 20), 1)
    b = Box(0, 0, 300, 55)
    assert small_text.waveform(rgb, b)
    cv2.putText(rgb, "HEART RATE", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (9, 9, 9), 2)
    assert not small_text.waveform(rgb, b)


def test_direct_skip_hint_preserves_dialogue_and_finds_whole_effects():
    group = _group(Box(5, 11, 94, 45))
    for text in ("RAT-A-TAT!", "BOOOOM!", "ドキドキ", "ﾊﾞﾀﾝ", "쿵쾅", "두근두근", "轰隆隆", "咔嚓"):
        assert is_sfx(group, text, 0.98, False)
    for text in (
        "RUN!",
        "TO",
        "GO!",
        "入口",
        "助けて",
        "手術を",
        "２月７日",
        "가자",
        "等等",
        "Don't click",
        "BOOM was the name",
        "ドキドキした",
        "쿵 하는 소리",
        "砰的一声",
    ):
        assert not is_sfx(group, text, 0.93, True)
