import base64
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from app.ocr.bg_blender import Background, classify, contrast_color, make_patch
from app.ocr.detector import Box


@pytest.mark.parametrize(
    "rgb,hex_color,contrast",
    [
        ((255, 238, 187), "#ffeebb", "#000000"),
        ((29, 30, 45), "#1d1e2d", "#ffffff"),
        ((117, 117, 117), "#757575", "#ffffff"),
        ((118, 118, 118), "#767676", "#000000"),
    ],
)
def test_solid_median_and_wcag(rgb, hex_color, contrast):
    image = np.full((120, 170, 3), rgb, np.uint8)
    image[20:101, 30:143] = 0
    image[19, 61:65] = 0  # A small ink tip in the sampling ring.
    assert classify(image, Box(30, 20, 143, 101)) == Background("solid", hex_color, contrast)
    assert contrast_color(rgb) == contrast
    assert classify(image, Box(0, 0, 170, 120)).kind == "solid"


@pytest.mark.parametrize("ink", [0, 255])
def test_removes_text_and_preserves_patch_size(ink):
    source = np.zeros((110, 270, 3), np.uint8)
    source[:, :, 0] = np.linspace(20, 234, 270)
    source[:, :, 1:] = [123, 154]
    image = source.copy()
    cv2.putText(image, "MOVE", (45, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (ink,) * 3, 5)
    box = Box(34, 24, 214, 82)
    assert classify(image, box).kind == "complex"
    patch = make_patch(image, box)
    assert patch.startswith("data:image/webp;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(patch.split(",")[1], validate=True)))
    assert decoded.format == "WEBP" and decoded.size == (box.w, box.h)
    original = box.crop(source).astype(float)
    before = np.abs(box.crop(image) - original).mean()
    assert np.abs(np.asarray(decoded) - original).mean() < before * 0.3


def decode_patch(image, box):
    data = make_patch(image, box).split(",")[1]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data, validate=True))))


def test_classify_short_rim_line_versus_shallow_gradient():
    box = Box(35, 21, 261, 95)
    image = np.full((118, 340, 3), [238, 230, 211], np.uint8)
    image[17:19, 50:133] = 10
    assert classify(image, box) == Background("solid", "#eee6d3", "#000000")
    image[:, :, 0] = np.linspace(210, 226, 340)
    assert classify(image, box).kind == "complex"


@pytest.mark.parametrize("outline", [True, False])
def test_colored_ink_on_ramp_with_antialiasing(outline):
    y, x = np.indices((118, 340))
    source = np.stack([50 + 0.47 * x, 148 + 0.092 * y, 182 + 0 * x], axis=2).astype(np.uint8)
    box = Box(35, 21, 261, 95)
    image = source.copy()
    if outline:
        cv2.putText(image, "MOVE", (44, 84), 0, 2.35, (255, 255, 255), 14, cv2.LINE_AA)
    cv2.putText(image, "MOVE", (44, 84), 0, 2.35, (240, 92, 38), 6, cv2.LINE_AA)
    patch = decode_patch(image, box)
    assert np.percentile(cv2.absdiff(patch, box.crop(source)), 99) <= 2


def test_protect_balloon_outline_entering_box():
    source = np.full((118, 340, 3), [238, 230, 211], np.uint8)
    ink = (19, 13, 9)
    cv2.line(source, (0, 28), (339, 13), ink, 3, cv2.LINE_AA)
    image = source.copy()
    cv2.putText(image, "MOVE", (44, 84), 0, 2.35, ink, 6, cv2.LINE_AA)
    box = Box(35, 21, 261, 95)
    assert classify(image, box).kind == "complex"
    error = cv2.absdiff(decode_patch(image, box), box.crop(source))
    assert error[:9].max() <= 2
    assert error[10:].mean() < 1


def test_periodic_screen_preserves_dot_phase():
    y, x = np.indices((118, 340))
    source = np.full((118, 340, 3), [238, 230, 211], np.uint8)
    source[(y % 6 < 2) & (x % 6 < 2)] = 160
    box = Box(35, 21, 261, 95)
    image = source.copy()
    cv2.putText(image, "MOVE", (44, 84), 0, 2.35, (19, 13, 9), 6, cv2.LINE_AA)
    assert classify(image, box).kind == "complex"
    assert cv2.absdiff(decode_patch(image, box), box.crop(source)).max() <= 2


def test_narrow_paper_surrounded_by_dark_panel():
    y, x = np.indices((120, 260))
    image = np.repeat(((x * 5 + y * 9) % 95).astype(np.uint8)[:, :, None], 3, axis=2)
    box = Box(45, 23, 218, 97)
    box.crop(image)[:] = 252
    cv2.putText(image, "WAIT", (55, 77), 0, 1.7, (5, 5, 5), 4, cv2.LINE_AA)
    assert classify(image, box) == Background("complex", "#fcfcfc", "#000000")
    assert np.min(decode_patch(image, box)[5:-5, 5:-5]) >= 248


def test_reversed_caption_with_bright_marks_on_rim():
    y, x = np.indices((120, 260))
    image = np.repeat(((x * 7 + y * 3) % 65).astype(np.uint8)[:, :, None], 3, axis=2)
    image[:, :42:4] = 255
    image[:, 220::4] = 255
    box = Box(45, 23, 218, 97)
    cv2.putText(image, "WAIT", (55, 77), 0, 1.7, (252, 252, 252), 4, cv2.LINE_AA)
    ink = box.crop(image)[:, :, 0] > 210
    assert ink.sum() > 500
    assert np.percentile(decode_patch(image, box)[ink], 99) < 115


@pytest.mark.parametrize(
    "color,ink", [([248, 203, 174], 4), ([179, 229, 247], 4), ([20, 38, 83], 250)]
)
def test_tinted_balloon_with_art_in_sampling_ring(color, ink):
    rng = np.random.default_rng(4)
    image = rng.integers(50, 245, (112, 260, 3), dtype=np.uint8)
    box = Box(35, 20, 211, 91)
    paper = box.crop(image)
    paper[:] = np.array(color) + np.arange(box.h)[:, None, None] // 7 - 5
    clean = paper.copy()
    cv2.putText(image, "WAIT", (45, 77), 0, 1.7, (ink,) * 3, 4, cv2.LINE_AA)
    assert classify(image, box).text_color == contrast_color(color)
    error = cv2.absdiff(decode_patch(image, box), clean)
    assert error.mean() < 4
    assert np.percentile(error, 99) <= 10


def test_outlined_color_callout_next_to_a_pale_balloon():
    rng = np.random.default_rng(3)
    image = rng.integers(18, 120, (166, 360, 3), dtype=np.uint8)
    cv2.rectangle(image, (275, 8), (359, 162), (255, 243, 216), -1)
    cv2.line(image, (275, 0), (275, 165), (0, 0, 0), 3)
    for width, color in [(19, (255, 255, 255)), (9, (230, 75, 9))]:
        cv2.putText(image, "RUN", (27, 114), 0, 3.6, color, width, cv2.LINE_AA)
    box = Box(12, 15, 284, 136)
    patch = decode_patch(image, box)
    assert np.array_equal(patch, decode_patch(image, box))
    # Neither the white stroke nor the saturated core should remain.
    assert np.percentile(patch[:, :248, :], 99.9) < 165
    assert patch[:, 262:265].mean() < 24


@pytest.mark.parametrize("transpose", [False, True])
def test_continue_diagonals_under_letters(transpose):
    y, x = np.indices((130, 370))
    source = np.full((130, 370, 3), [38, 34, 91], np.uint8)
    source[(x + 0.8 * y) % 118 < 44] = [134, 105, 163]
    image = source.copy()
    cv2.putText(image, "LOOK OUT", (32, 86), 0, 1.9, (255, 255, 255), 7, cv2.LINE_AA)
    box = Box(25, 32, 345, 100)
    if transpose:
        source, image = source.transpose(1, 0, 2), image.transpose(1, 0, 2)
        box = Box(box.y1, box.x1, box.y2, box.x2)
    assert classify(image, box).kind == "complex"
    error = cv2.absdiff(decode_patch(image, box), box.crop(source))
    assert error.mean() < 3
    assert (error.mean(axis=2) > 25).mean() < 0.015


@pytest.mark.parametrize("scale", [1, 2])
def test_keylined_caption_on_grainy_gradient(scale):
    rng = np.random.default_rng(14)
    y, _ = np.indices((132, 206))
    gray = 108 + 0.80 * y + 11 * np.sin(y / 10) + rng.integers(-13, 14, y.shape)
    source = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    # A black line extending through the detection is panel art, not a glyph.
    source[:, 29:31] = 0
    image = source.copy()
    for row in (45, 69, 93):
        for thickness, color in [(6, 255), (2, 0)]:
            cv2.putText(
                image, "MORE TEXT", (40, row), 0, 0.69, (color,) * 3, thickness, cv2.LINE_AA
            )
    source, image = (cv2.resize(a, None, fx=scale, fy=scale) for a in (source, image))
    box = Box(*(n * scale for n in (24, 20, 177, 104)))
    assert classify(image, box).kind == "complex"
    cleaned = decode_patch(image, box)
    reference = box.crop(source)
    assert cv2.absdiff(cleaned, reference).mean() < 8
    assert cleaned[:, 12 * scale :].min() > 70
    assert np.array_equal(cleaned[:, 5 * scale : 7 * scale], reference[:, 5 * scale : 7 * scale])


@pytest.mark.parametrize("paper, ink, outline", [(219, 0, 255), (36, 255, 0)])
def test_connected_keyline_just_outside_detection(paper, ink, outline):
    rgb = np.full((100, 290, 3), paper, np.uint8)
    box = Box(28, 18, 264, 82)
    rgb[:, 256:258] = ink  # a separate frame crossing the entire crop
    expected = box.crop(rgb).copy()
    # Continuous outer strokes connect the letters and overhang by two pixels.
    rgb[23:76, 26:240] = outline
    for x in range(33, 230, 24):
        rgb[29:70, x : x + 12] = ink
    result = decode_patch(rgb, box)
    assert np.array_equal(result, expected)


def test_residual_check_is_restricted_to_flat_white_interiors():
    from app.ocr.bg_blender import _finish_balloon

    original = np.full((94, 46, 3), 254, np.uint8)
    original[11:21, 12:20] = 40
    original[37:44, 15:19] = 8
    clean = original.copy()
    clean[11:21, 12:20] = 254
    repaired = _finish_balloon(original, clean)
    assert (repaired == 254).all()
    assert clean[40, 17, 0] == 8
    assert _finish_balloon(original, repaired) is repaired
    shaded = original.copy()
    shaded[50:] = 205
    assert _finish_balloon(shaded, clean) is clean
