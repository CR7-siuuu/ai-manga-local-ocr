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
def test_telea_removes_text_and_preserves_patch_size(ink):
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
