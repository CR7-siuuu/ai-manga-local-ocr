"""PP-OCRv4 DB text detection only. Pixel boxes use exclusive right/bottom edges."""

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np

from app.ocr.runtime import Session


class Box(NamedTuple):
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    def union(self, other: "Box") -> "Box":
        return Box(
            min(self.x1, other.x1),
            min(self.y1, other.y1),
            max(self.x2, other.x2),
            max(self.y2, other.y2),
        )

    def pad(self, margin: int, width: int, height: int) -> "Box":
        return Box(
            max(0, self.x1 - margin),
            max(0, self.y1 - margin),
            min(width, self.x2 + margin),
            min(height, self.y2 + margin),
        )

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y1 : self.y2, self.x1 : self.x2]


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float
    polygon: tuple[tuple[int, int], ...] = ()


def _boxes(probability: np.ndarray, width: int, height: int) -> list[Detection]:
    bitmap = (probability > 0.3).astype(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scale = (width / bitmap.shape[1], height / bitmap.shape[0])
    results = []
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        center, (w, h), angle = rect
        if min(w, h) < 3 or max(w, h) < 6:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        mask = np.zeros((bh, bw), np.uint8)
        cv2.fillPoly(mask, [contour], 1, offset=(-x, -y))
        score = cv2.mean(probability[y : y + bh, x : x + bw], mask=mask)[0]
        if score < 0.53:
            continue
        # DB unclip distance for a minimum-area rectangle: area * ratio / perimeter.
        d = 1.5 * w * h / (2 * (w + h))
        vertices = cv2.boxPoints((center, (w + 2 * d, h + 2 * d), angle)) * scale
        vertices = np.clip(np.rint(vertices), (0, 0), (width, height)).astype(int)
        left, top = vertices.min(axis=0).tolist()
        right, bottom = vertices.max(axis=0).tolist()
        if right - left >= 4 and bottom - top >= 4:
            polygon = tuple((int(px), int(py)) for px, py in vertices)
            results.append(Detection(Box(left, top, right, bottom), min(1.0, score), polygon))
    return results


def _has_small_print(rgb: np.ndarray) -> bool:
    """Skip enlargement for blank pages and already large, isolated lettering."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if cv2.countNonZero(ink) > ink.size // 2:
        ink = cv2.bitwise_not(ink)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    w, h = stats[1:, 2:4].T
    return np.count_nonzero((w >= 3) & (w <= 24) & (h >= 5) & (h <= 24)) >= 6


class Detector:
    def __init__(self, session: Session, max_side: int = 1440):
        self.session = session
        self.max_side = max_side

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        height, width = rgb.shape[:2]
        # Tiny kana fragment into unrelated contours on low-resolution scans.
        # Enlarge only the detector input and unclip in original pixels below.
        short = min(height, width)
        limit = self.max_side / max(height, width)
        ratio = min(1.0, limit)
        if short < 640 and limit > 1 and _has_small_print(rgb):
            ratio = min(3.0, 896 / short, limit)
        size = tuple(max(32, round(n * ratio / 32) * 32) for n in (width, height))
        interpolation = cv2.INTER_CUBIC if ratio > 1 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, size, interpolation=interpolation)
        bgr = resized[:, :, ::-1].astype(np.float32) / 255.0
        bgr -= (0.485, 0.456, 0.406)
        bgr /= (0.229, 0.224, 0.225)
        tensor = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None])
        output = self.session.run({self.session.inputs[0].name: tensor})
        return _boxes(output[0, 0], width, height)
