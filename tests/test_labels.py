import cv2
import numpy as np
import pytest

from app.ocr.detector import Box, Detection
from app.ocr.labels import column_frame
from app.ocr.merger import merge_detections


def drawing():
    rgb = np.full((200, 172, 3), 216, np.uint8)
    for left in (14, 84):
        rgb[20:180, left : left + 64] = 0
        rgb[23:177, left + 3 : left + 61] = (255, 252, 225)
    rgb[90:103, 74:79] = 255
    return rgb


@pytest.mark.parametrize("lang", ["ja", "zh-CN", "zh-TW", "auto"])
def test_outline_tail_cannot_join_vertical_columns(lang):
    rgb = drawing()
    left = Detection(Box(26, 51, 66, 150), 0.98)
    right = Detection(Box(96, 51, 136, 150), 0.98)
    tail = Detection(Box(70, 90, 98, 111), 0.92)
    raw = [tail, right, left]
    assert column_frame(rgb, left.box) == Box(17, 23, 75, 177)
    assert [b.box for b in merge_detections(raw, rgb, lang)] == [right.box, left.box]
    assert len(merge_detections(raw, rgb, lang, merge=False)) == 3
    # Retain all detections on unframed paper, including possible ruby.
    plain = np.full_like(rgb, 255)
    assert sum(len(b.lines) for b in merge_detections(raw, plain, lang)) == 3


def test_missing_edges_and_round_dialogue_do_not_claim_a_frame():
    rgb = drawing()
    box = Box(26, 51, 66, 150)
    rgb[:30, :] = 255
    assert column_frame(rgb, box) is None
    rgb[:] = 255
    cv2.ellipse(rgb, (46, 100), (40, 85), 0, 0, 360, (0, 0, 0), 3)
    assert column_frame(rgb, box) is None
    assert column_frame(rgb, Box(0, 0, 10, 28)) is None
    assert column_frame(drawing(), Box(13, 25, 75, 43)) is None
