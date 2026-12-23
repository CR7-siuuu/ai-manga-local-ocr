"""Checks for photographed notices mixed with ordinary comics."""

import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.ocr import pipeline, printed
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.schemas import OCRRequest


def notice(noise=3, slope=62):
    _, x = np.indices((340, 540))
    light = slope * (x / 540 - 0.5) + np.random.default_rng(91).normal(0, noise, x.shape)
    paper = np.clip(light[:, :, None] + [210, 191, 150], 0, 255).astype(np.uint8)
    image = paper.copy()
    lines = []
    for i, (text, color) in enumerate([("OPEN DAILY", (158, 26, 24)), ("NEW HOURS", (18, 24, 85))]):
        baseline = 84 + 62 * i
        cv2.putText(
            image, text, (62, baseline), cv2.FONT_HERSHEY_SIMPLEX, 1.9, color, 6, cv2.LINE_AA
        )
        lines.append(Detection(Box(53, baseline - 52, 436, baseline + 10), 0.98))
    return paper, image, lines


def test_restore_shared_paper_preserves_neighboring_photograph():
    original, image, lines = notice()
    # An inset photograph starts in the lower edge of the padded OCR rectangle.
    image[155:202, 100:366] = (22, 40, 62)
    boxes = [line.box.pad(6, image.shape[1], image.shape[0]) for line in lines]
    patches = printed.make_print_patches(image, boxes)
    assert patches == printed.make_print_patches(image, boxes[::-1])
    assert len(patches) == 2
    for b, expected in zip(boxes, ["#9e1a18", "#121855"], strict=True):
        patch = patches[b]
        assert patch.ink == expected
        data = base64.b64decode(patch.webp.split(",")[1])
        bgra = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert bgra.shape == (b.h, b.w, 4)
        removed = bgra[:, :, 3] > 0
        strokes = b.crop(image)[:, :, 1] < 65
        strokes[max(0, 155 - b.y1) :] = False
        assert strokes.sum() > 100
        assert removed[strokes].mean() > 0.99
        assert removed.mean() < 0.65
        assert not removed[max(0, 155 - b.y1) :].any()
        error = np.abs(bgra[:, :, 2::-1].astype(float) - b.crop(original))
        assert error[strokes].mean() < 10


@pytest.mark.parametrize("noise,slope", [(0, 0), (0, 75), (3, 0)])
def test_flat_balloon_and_smooth_gradient_are_not_printed(noise, slope):
    _, image, lines = notice(noise, slope)
    group = Bubble(lines[0].box.union(lines[1].box), lines, "horizontal")
    assert not printed.is_printed_band(image, group)


def test_short_vertical_or_isolated_rows_stay_in_comic_mode():
    _, image, lines = notice()
    box = lines[0].box.union(lines[1].box)
    assert printed.is_printed_band(image, Bubble(box, lines, "horizontal"))
    assert not printed.is_printed_band(image, Bubble(box, lines, "vertical"))
    assert not printed.is_printed_band(image, Bubble(lines[0].box, lines[:1], "horizontal"))
    assert not printed.is_printed_band(image, Bubble(box, [lines[0], lines[0]], "horizontal"))
    assert not printed.make_print_patches(np.zeros_like(image), [line.box for line in lines])


def test_mixed_page_and_disabled_background(monkeypatch):
    _, image, rows = notice()
    image[210:320, 80:464] = 255
    cv2.putText(image, "GOOD", (135, 253), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
    cv2.putText(image, "MORNING", (135, 295), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)
    rows.extend(
        [Detection(Box(120, 220, 358, 264), 0.98), Detection(Box(120, 265, 358, 307), 0.98)]
    )
    monkeypatch.setattr(pipeline, "detect_page", lambda *args: rows)
    monkeypatch.setattr(pipeline, "decode_image", lambda _: image)

    def read(_, group, lang):
        if group.box.y1 > 200:
            return "GOOD MORNING", 0.99
        if group.box.y1 > 80:
            return "NEW HOURS", 0.98
        return ("OPEN DAILY" if lang == "en" else "OPENDAILY"), 0.98

    reader = object.__new__(pipeline.Pipeline)
    reader.ml = SimpleNamespace(recognize=read)
    reader.detector = SimpleNamespace(detect=None)
    reader.settings = None
    req = OCRRequest(image_base64="unused", source_lang="auto")
    trace = pipeline.Trace()
    response = reader.run(req, trace)
    assert [b.text for b in response.blocks] == ["OPEN DAILY", "NEW HOURS", "GOOD MORNING"]
    assert [b.reading_order for b in response.blocks] == [0, 1, 2]
    assert [b.print_ink for b in response.blocks] == ["#9e1a18", "#121855", None]
    assert len(trace.backgrounds_ms) == len(trace.boxes) == 3
    assert "print_ink" not in response.blocks[-1].model_dump()
    assert response.blocks[-1].bg_type == "solid"
    unmerged = reader.run(req.model_copy(update={"merge_boxes": False})).blocks
    assert len(unmerged) == 4 and unmerged[0].print_ink
    for flags in [{"include_bg_info": False}, {"include_bg_patch": False}]:
        blocks = reader.run(req.model_copy(update=flags)).blocks
        assert len(blocks) == 2 and all(
            b.print_ink is None and b.bg_patch_base64 is None for b in blocks
        )
