from types import SimpleNamespace

import numpy as np
import pytest

from app.ocr.detector import Detector


class Probe:
    def __init__(self):
        self.inputs = [SimpleNamespace(name="image")]
        self.sizes = []

    def run(self, inputs):
        height, width = inputs["image"].shape[2:]
        self.sizes.append((height, width))
        probability = np.zeros((1, 1, height, width), np.float32)
        probability[0, 0, height // 4 : height // 2, width // 4 : width // 3] = 1
        return probability


@pytest.mark.parametrize("paper", [0, 255])
def test_small_print_enlarged_once_with_native_coordinates(paper):
    image = np.full((480, 320, 3), paper, np.uint8)
    for row in range(8):
        image[125 + 14 * row : 135 + 14 * row, 87:98] = 255 - paper
    session = Probe()
    (line,) = Detector(session).detect(image)
    assert len(session.sizes) == 1
    height, width = session.sizes[0]
    assert 480 < height <= 1440 and 320 < width <= 960
    assert line.box.x1 < 93 < line.box.x2 <= 320
    assert line.box.y1 < 180 < line.box.y2 <= 480


def test_blank_or_large_type_keeps_native_scale():
    image = np.full((480, 320, 3), 255, np.uint8)
    session = Probe()
    detector = Detector(session)
    detector.detect(image)
    for row in range(6):
        image[30 + 65 * row : 82 + 65 * row, 105:160] = 0
    detector.detect(image)
    assert session.sizes == [(480, 320), (480, 320)]
