"""Pixel-level erasure tests with known, unlettered backgrounds."""

import base64

import cv2
import numpy as np
import pytest

from app.ocr import bg_blender, scene, scene_edge
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble


def _bubble(rect):
    return Bubble(rect, [Detection(rect, 0.98)], "horizontal")


def _read(rgb, box, fill):
    metadata, url = bg_blender.paper_patch(*fill)
    assert metadata.kind == "complex"
    binary = np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8)
    patch = cv2.imdecode(binary, cv2.IMREAD_UNCHANGED)
    assert patch.shape == (box.h, box.w, 4)
    result = rgb.copy()
    mask = patch[:, :, 3] != 0
    box.crop(result)[mask] = patch[mask, 2::-1]
    return result


@pytest.mark.parametrize("kind", ["ramp", "grain", "dots", "jpeg", "crossing", "outline", "tint"])
def test_erase_on_art_keeps_ground_truth_detail(kind):
    h, w = 154, 352
    y, x = np.mgrid[:h, :w]
    weight = (x / w + y / h) / 2
    ground = np.array([110, 146, 165]) + weight[:, :, None] * [60, 56, 45]
    if kind in ("dots", "jpeg"):
        ground -= ((x % 7 < 2) & (y % 5 < 2))[:, :, None] * 62
    if kind == "grain":
        ground += np.random.default_rng(4).normal(0, 8, (h, w, 1))
    if kind == "crossing":
        ground -= (((x + 2 * y) % 109) < 5)[:, :, None] * 64
    ground = np.uint8(ground)
    layer = ground.copy()
    stroke = (244, 215, 74) if kind == "tint" else (10, 13, 20)
    if kind in ("outline", "tint"):
        cv2.putText(
            layer,
            "LATER",
            (106, 90),
            cv2.FONT_HERSHEY_DUPLEX,
            1.3,
            (12, 7, 9) if kind == "tint" else (255, 255, 255),
            6,
            cv2.LINE_AA,
        )
    cv2.putText(layer, "LATER", (106, 90), cv2.FONT_HERSHEY_DUPLEX, 1.3, stroke, 2, cv2.LINE_AA)
    original = layer.copy()
    if kind == "jpeg":
        data = cv2.imencode(".jpg", layer, [cv2.IMWRITE_JPEG_QUALITY, 89])[1]
        layer = cv2.imdecode(data, 1)
    caption = _bubble(Box(103, 56, 242, 96))
    box = caption.box.pad(6, w, h)
    fill = scene.repair(layer, box, caption, [], [caption])
    assert fill is not None
    clean = _read(layer, box, fill)
    mask = cv2.absdiff(original, ground).max(axis=2) > 65
    remaining = cv2.absdiff(clean, ground).max(axis=2)
    assert np.mean(remaining[mask] > 36) < 0.09
    assert np.mean(remaining[mask]) < 17
    assert np.array_equal(layer[:48], clean[:48])
    assert np.array_equal(layer[:, 257:], clean[:, 257:])
    if kind == "crossing":
        line = mask & (((x + 2 * y) % 109) < 5)
        assert np.mean(remaining[line] < 30) > 0.7


def test_erase_abutting_art_leaves_adjacent_effect_intact():
    h, w = 158, 340
    rgb = np.full((h, w, 3), (96, 131, 164), np.uint8)
    talk = _bubble(Box(56, 61, 159, 91))
    effect = _bubble(Box(161, 53, 292, 98))
    cv2.putText(rgb, "WAIT", (62, 86), cv2.FONT_HERSHEY_DUPLEX, 1.1, (12, 14, 17), 2)
    cv2.putText(rgb, "BAM!", (161, 89), cv2.FONT_HERSHEY_DUPLEX, 1.3, (242, 248, 252), 3)
    box = talk.box.pad(9, w, h)
    fill = scene.repair(rgb, box, talk, [], [effect, talk])
    assert fill is not None
    clean = _read(rgb, box, fill)
    assert np.array_equal(effect.box.crop(rgb), effect.box.crop(clean))
    assert np.all(talk.box.crop(clean)[:, :, 0] > 80)


def test_preserve_paper_and_visible_rim_under_outside_word():
    h, w = 190, 360
    clean = np.full((h, w, 3), (121, 175, 203), np.uint8)
    cv2.rectangle(clean, (32, 12), (320, 100), (243, 234, 201), -1)
    cv2.rectangle(clean, (32, 12), (320, 100), (19, 20, 26), 2)
    rgb = clean.copy()
    cv2.putText(rgb, "WAIT!", (116, 123), cv2.FONT_HERSHEY_DUPLEX, 1, (16, 19, 27), 2)
    other = _bubble(Box(100, 64, 254, 89))
    art = _bubble(Box(113, 98, 218, 128))
    box = art.box.pad(6, w, h)
    paper = Box(34, 14, 319, 99)
    fill = scene.repair(
        rgb, box, art, [(paper, np.ones((paper.h, paper.w), np.uint8))], [art, other]
    )
    assert fill is not None
    result = _read(rgb, box, fill)
    assert np.array_equal(result[:99], rgb[:99])
    assert np.array_equal(result[99:102], rgb[99:102])
    assert np.mean(cv2.absdiff(result[103:], clean[103:])) < 0.6


def test_thick_edge_keeps_outer_ink_and_closes_only_attached_inner_strokes():
    image = np.full((48, 125, 3), (207, 202, 201), np.uint8)
    color = np.array([49, 81, 127], np.int16)
    image[:24] = color
    image[24:28] = (19, 20, 28)
    image[15:28, 14:20] = 245
    image[24:33, 53:57] = 245
    interior = np.zeros(image.shape[:2], np.uint8)
    interior[:24] = 1
    alpha = np.zeros_like(interior)
    alpha[15:24, 14:20] = 255
    clean = scene_edge.close_light_strokes(image, interior, alpha, color, color)
    assert np.all(alpha[24:27, 14:20] == 255)
    assert np.all(clean[24:27, 14:20] == (19, 20, 28))
    assert not alpha[27:].any()
    assert not alpha[:, 53:57].any()
    assert not scene_edge.border(image, np.zeros_like(interior))
    image[24:] = 220
    assert not scene_edge.border(image, interior)


def test_outside_caption_does_not_shave_wide_contour_on_tinted_paper():
    h, w = 175, 334
    image = np.full((h, w, 3), (162, 146, 170), np.uint8)
    image[:88] = (53, 81, 127)
    image[88:92] = (18, 21, 28)
    blank = image.copy()
    cv2.putText(image, "LATER", (117, 117), cv2.FONT_HERSHEY_SIMPLEX, 1, (10, 12, 19), 2)
    outside = _bubble(Box(112, 90, 226, 122))
    inside = _bubble(Box(117, 49, 223, 82))
    paper = Box(0, 0, w, 88)
    box = outside.box.pad(6, w, h)
    fill = scene.repair(
        image, box, outside, [(paper, np.ones((paper.h, paper.w), np.uint8))], [inside, outside]
    )
    assert fill is not None
    result = _read(image, box, fill)
    assert np.array_equal(result[:92], blank[:92])
    assert np.mean(cv2.absdiff(result[94:], blank[94:])) < 0.4


def test_declines_unreliable_and_unbounded_scene():
    rgb = np.random.default_rng(11).integers(0, 256, (180, 1600, 3), dtype=np.uint8)
    for b in (Box(2, 42, 97, 70), Box(4, 6, 1500, 125), Box(2, 5, 5, 7)):
        g = _bubble(b)
        assert scene.repair(rgb, b, g, [], [g]) is None
