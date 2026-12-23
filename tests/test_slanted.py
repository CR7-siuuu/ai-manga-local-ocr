import base64
import io

import cv2
import numpy as np
from PIL import Image

from app.ocr import slanted
from app.ocr.bg_blender import make_patch
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.ocr.recognizer_ml import MultilingualRecognizer


def _fragment(x, y):
    box = Box(x, y - 12, x + 49, y + 12)
    polygon = ((x, y), (x + 48, y - 12), (x + 49, y), (x + 1, y + 12))
    return Bubble(box, [Detection(box, 0.95, polygon)], "horizontal")


def _caption():
    image = np.full((70, 156, 3), 242, np.uint8)
    for x in range(24, 120, 8):
        y = 46 - (x - 24) // 4
        cv2.rectangle(image, (x - 2, y - 4), (x + 2, y + 4), (8,) * 3, -1)
    return image, [_fragment(20, 41), _fragment(68, 29)]


def test_join_and_straighten_one_line_without_erasing_the_frame():
    rgb, fragments = _caption()
    rgb[55:57, :] = 0
    (joined,) = slanted.join_fragments(fragments[::-1], rgb, {})
    assert [line.box for line in joined.lines] == [b.box for b in fragments]
    slope = slanted.expected_slope(joined)
    assert slope == -0.25
    row = slanted.straighten(rgb, joined.box, slope)
    assert row is not None
    _, _, _, centers = cv2.connectedComponentsWithStats(cv2.inRange(row[:, :, 0], 0, 80))
    assert np.ptp(centers[1:, 1]) < 2
    box = joined.box.pad(5, rgb.shape[1], rgb.shape[0])
    patch = make_patch(rgb, box, slope=slope)
    clean = np.asarray(Image.open(io.BytesIO(base64.b64decode(patch.split(",")[1]))))
    assert clean[55 - box.y1 : 57 - box.y1].max() == 0
    assert clean[: 53 - box.y1].min() > 180


def test_disagreeing_directions_and_printed_rows_are_not_joined():
    rgb, parts = _caption()
    assert slanted.join_fragments(parts, rgb, {parts[0].box: 0}) == parts
    assert len(slanted.join_fragments([parts[0], _fragment(68, 38)], rgb, {})) == 2
    assert slanted.join_fragments(parts, np.full_like(rgb, 255), {}) == parts
    assert slanted.straighten(rgb, parts[0].box.union(parts[1].box), 0.25) is None
    parts[1].orientation = "vertical"
    assert slanted.join_fragments(parts, rgb, {}) == parts


def test_trailing_dash_excludes_neighboring_panel():
    rgb = np.full((52, 142, 3), 255, np.uint8)
    rgb[:, 116:118] = 0
    box = Box(20, 16, 100, 36)
    bubble = Bubble(box, [Detection(box, 1)], "horizontal")
    assert slanted.include_dash(rgb, bubble) == box
    rgb[24:26, 94:106] = 0
    assert slanted.include_dash(rgb, bubble) == box._replace(x2=106)
    assert bubble.box == box


def test_low_confidence_or_gibberish_retry_keeps_original(monkeypatch):
    reader = MultilingualRecognizer({})
    row = np.full((24, 90, 3), 255, np.uint8)
    for text, score in [("Good morning", 0.84), ("1-?!", 0.99), ("Good morning", 0.91)]:
        monkeypatch.setattr(reader, "_line", lambda *_, reading=(text, score): reading)
        assert reader.recheck_english(row, "Original", 0.88) == ("Original", 0.88)
    monkeypatch.setattr(reader, "_line", lambda *_: ("Good morning", 0.95))
    assert reader.recheck_english(row, "Original", 0.88) == ("Good morning", 0.95)
