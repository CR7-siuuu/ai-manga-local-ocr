import cv2
import numpy as np
import pytest

from app.ocr import balloons
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.schemas import Block


def group(*boxes):
    bounds = boxes[0]
    for box in boxes[1:]:
        bounds = bounds.union(box)
    return Bubble(bounds, [Detection(b, 0.96) for b in boxes], "vertical")


def upright(rgb, box):
    for y in range(box.y1, box.y2 - 8, 15):
        rgb[y : y + 11, box.x1 : box.x2] = 25


@pytest.mark.parametrize("joined", [True, False])
@pytest.mark.parametrize("lang", ["auto", "ja", "zh-CN", "zh-TW"])
def test_joined_lobes_read_right_first_only_when_the_outline_steps(joined, lang):
    rgb = np.zeros((208, 156, 3), np.uint8)
    cv2.ellipse(rgb, (90, 77), (38, 69), 0, 0, 360, (255,) * 3, -1)
    cv2.ellipse(rgb, (49, 128), (31, 64), 0, 0, 360, (255,) * 3, -1)
    boxes = Box(95, 34, 108, 121), Box(75, 34, 88, 121), Box(42, 81, 55, 168)
    for box in boxes:
        upright(rgb, box)
    groups = [group(*boxes)] if joined else [group(*boxes[:2]), group(boxes[2])]
    right, left = balloons.refine(rgb, groups, "auto", lang)
    assert len(right.lines) == 2 and len(left.lines) == 1
    assert left.bubble_box.x2 < right.bubble_box.x1
    assert left.bubble_box.y1 > right.bubble_box.y1
    for item in (left, right):
        assert item.bubble_box.crop(rgb).min() > 0
        assert item.box.pad(balloons.erase_margin(item.box), 156, 208).crop(rgb).min() > 0
    # The same offset in ordinary unbounded text is not a separator.
    assert balloons.refine(np.full_like(rgb, 255), groups, "auto", lang) == groups


def test_short_first_column_and_detached_punctuation_belong_to_one_oval():
    rgb = np.zeros((222, 140, 3), np.uint8)
    cv2.ellipse(rgb, (70, 110), (43, 98), 0, 0, 360, (255,) * 3, -1)
    boxes = Box(75, 39, 89, 66), Box(53, 39, 67, 126)
    for box in boxes:
        upright(rgb, box)
    rgb[135:164:10, 59:62] = 30
    rgb[166:178, 55:65] = 35
    original = group(*boxes)
    (item,) = balloons.refine(rgb, [original], "auto", "ja")
    assert item.bubble_box and item.box.y2 == 178
    assert item.bubble_box.x1 < item.box.x1 < item.box.x2 < item.bubble_box.x2
    # A wide lower caption is not punctuation.
    rgb[161:168, 47:91] = 35
    assert balloons.refine(rgb, [original], "auto", "ja") == [original]


def deep_step():
    rgb = np.full((400, 170, 3), 127, np.uint8)
    rgb[10:232, 59:153] = 255
    rgb[121:390, 12:95] = 255
    boxes = [
        Box(115, 32, 132, 126),
        Box(96, 32, 113, 199),
        Box(77, 32, 94, 162),
        Box(54, 148, 71, 316),
        Box(34, 148, 51, 373),
    ]
    for box in boxes:
        for y in range(box.y1, box.y2 - 10, 18):
            cv2.rectangle(rgb, (box.x1, y), (box.x2 - 1, y + 10), (20,) * 3, 1)
    return rgb, boxes


@pytest.mark.parametrize("scale", [1, 2])
def test_close_columns_with_two_opposing_steps_and_large_page_padding(scale):
    rgb, boxes = deep_step()
    margin = 360 * scale
    page = np.full((1120 * scale, 890 * scale, 3), 125, np.uint8)
    page[margin : margin + 400 * scale, margin : margin + 170 * scale] = cv2.resize(
        rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
    )
    columns = [Box(*(n * scale + margin for n in b)) for b in boxes]
    right, left = balloons.refine(page, [group(*columns)], "auto", "auto")
    assert [len(right.lines), len(left.lines)] == [3, 2]
    assert right.bubble_box.y2 < left.bubble_box.y1
    assert left.bubble_box.w >= 65 * scale and right.bubble_box.w >= 75 * scale
    assert left.box.x2 < right.box.x1
    for item in (left, right):
        assert set(np.unique(item.bubble_box.crop(page))) == {20, 255}
    assert right.box.x1 == columns[2].x1 and left.box.x2 == columns[3].x2


def test_narrow_gap_without_opposite_step_stays_together():
    rgb, columns = deep_step()
    rgb[232:390, 95:153] = 255
    assert len(balloons.refine(rgb, [group(*columns)], "auto", "ja")) == 1


def test_duplicate_horizontal_rows_inside_step_do_not_hide_a_neighbor():
    rgb, boxes = deep_step()
    duplicate = group(Box(75, 28, 136, 103))
    neighbor = group(Box(72, 4, 147, 27))
    duplicate.orientation = neighbor.orientation = "horizontal"
    parts = balloons.refine(rgb, [duplicate, group(*boxes), neighbor], "rtl", "ja")
    assert [b for b in parts if b.orientation == "horizontal"] == [neighbor]
    assert len(parts) == 3


def test_optional_balloon_interior_must_overlap_the_ink():
    fields = {
        "id": 0,
        "reading_order": 0,
        "confidence": 1,
        "text": "あ",
        "orientation": "vertical",
        "detected_lang": "ja",
        "is_sfx_candidate": False,
        "box_2d": [10, 20, 130, 55],
    }
    assert "bubble_box_2d" not in Block(**fields).model_dump()
    assert Block(**fields, bubble_box_2d=[22, 10, 110, 65]).bubble_box_2d
    with pytest.raises(ValueError):
        Block(**fields, bubble_box_2d=[130, 20, 260, 55])
