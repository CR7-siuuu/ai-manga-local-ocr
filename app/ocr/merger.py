"""Group text lines into bubbles without crossing panel and balloon outlines."""

from dataclasses import dataclass
from functools import reduce

import cv2
import numpy as np

from app.ocr.detector import Box, Detection
from app.schemas import Direction, Orientation


@dataclass
class Bubble:
    box: Box
    lines: list[Detection]
    orientation: Orientation
    reading_order: int = 0

    @property
    def score(self) -> float:
        return sum(line.score for line in self.lines) / len(self.lines)

    def japanese_crop(self) -> Box:
        """Keep the full erasure box but avoid a thin ruby overhang in the OCR crop."""
        if self.orientation != "vertical" or len(self.lines) < 2:
            return self.box
        columns = [d.box for d in self.lines if d.box.h >= d.box.w * 1.3]
        if not columns:
            return self.box
        width = max(c.w for c in columns)
        main_right = max(c.x2 for c in columns if c.w >= 0.55 * width)
        # A small reading can be detected separately or joined to the first kanji.
        # Preserve the full height so short fragments of the column are retained.
        if 0.15 * width <= self.box.x2 - main_right <= 0.7 * width:
            return self.box._replace(x2=main_right)
        return self.box


def _border(gray: np.ndarray, a: Box, b: Box, side_by_side: bool) -> bool:
    """Look across the gap for a continuous dark rule or a sharp color boundary."""
    if not side_by_side:
        a, b = (Box(r.y1, r.x1, r.y2, r.x2) for r in (a, b))
        gray = gray.T
    left, right = sorted((a, b), key=lambda r: r.x1)
    if right.x1 <= left.x2:
        return False
    strip = gray[max(a.y1, b.y1) : min(a.y2, b.y2), left.x2 : right.x1]
    if strip.size == 0:
        return False
    # A few ink tips at box edges do not constitute an outline.
    dark = strip < 85
    # A curved balloon edge can cross every scan line at a different pixel.
    if np.mean(dark.any(axis=1)) > 0.8 and np.mean(dark) < 0.9:
        return True
    if np.mean(dark) >= 0.9:
        # A uniform dark balloon with reversed lettering is not itself a gutter.
        around = gray[max(a.y1, b.y1) : min(a.y2, b.y2), max(0, left.x2 - 3) : right.x1 + 3]
        return bool(np.mean(around > 165) > 0.15)
    return bool(np.ptp(np.mean(strip, axis=0)) > 95)


def _adjacent(a: Box, b: Box, gray: np.ndarray) -> bool:
    dx = min(a.x2, b.x2) - max(a.x1, b.x1)
    dy = min(a.y2, b.y2) - max(a.y1, b.y1)
    if dx <= 0 and dy <= 0:
        return False
    vertical = a.h >= 1.3 * a.w or b.h >= 1.3 * b.w
    horizontal = a.w >= 1.3 * a.h or b.w >= 1.3 * b.h
    # DB can split a single kanji and its ruby into a short, wide fragment.
    if vertical and horizontal and max(a.w / a.h, b.w / b.h) > 1.8:
        return False

    if vertical:
        # Scale by the main column, so short, thin ruby text stays attached.
        parallel = dy >= 0.45 * min(a.h, b.h) and -dx <= 1.15 * max(a.w, b.w)
        continuation = dx >= 0.6 * min(a.w, b.w) and -dy <= 0.8 * max(a.w, b.w)
        if parallel:
            return not _border(gray, a, b, True)
        return continuation and not _border(gray, a, b, False)

    thickness = max(a.h, b.h)
    stacked = dx >= 0.45 * min(a.w, b.w) and -dy <= 0.95 * thickness
    same_row = dy >= 0.6 * min(a.h, b.h) and -dx <= 1.1 * thickness
    if stacked:
        return not _border(gray, a, b, False)
    return same_row and not _border(gray, a, b, True)


def sort_bubbles(bubbles: list[Bubble], direction: Direction, lang: str) -> list[Bubble]:
    vertical = sum(b.orientation == "vertical" for b in bubbles)
    rtl = direction == "rtl" or (
        direction == "auto" and (lang == "ja" or vertical > len(bubbles) / 2)
    )
    # A new band starts when there is little vertical overlap with its first bubble.
    bands: list[list[Bubble]] = []
    for bubble in sorted(bubbles, key=lambda b: b.box.y1):
        b = bubble.box
        if bands:
            a = bands[-1][0].box
            if a.y2 - b.y1 >= 0.32 * min(a.h, b.h):
                bands[-1].append(bubble)
                continue
        bands.append([bubble])
    ordered = []
    for band in bands:
        ordered.extend(sorted(band, key=lambda b: -b.box.x2 if rtl else b.box.x1))
    for i, bubble in enumerate(ordered):
        bubble.reading_order = i
    return ordered


def merge_detections(
    detections: list[Detection],
    rgb: np.ndarray,
    lang: str = "ja",
    direction: Direction = "auto",
    merge: bool = True,
) -> list[Bubble]:
    items = sorted(detections, key=lambda d: d.box.y1)
    parents = list(range(len(items)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    if merge and len(items) > 1:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for i, line in enumerate(items):
            a = line.box
            for j in range(i + 1, len(items)):
                b = items[j].box
                if b.y1 - a.y2 > 2 * a.h:
                    break
                if _adjacent(a, b, gray):
                    parents[root(j)] = root(i)

    groups: dict[int, list[Detection]] = {}
    for i, item in enumerate(items):
        groups.setdefault(root(i), []).append(item)
    bubbles = []
    for lines in groups.values():
        box = reduce(Box.union, (d.box for d in lines))
        vertical = any(d.box.h >= 1.3 * d.box.w for d in lines)
        if vertical:
            lines.sort(key=lambda d: (-d.box.x2, d.box.y1))
        else:
            # Words from one row may start a few pixels higher than their neighbors.
            rows = []
            for d in lines:
                if not rows or d.box.y1 > rows[-1][0].box.y1 + rows[-1][0].box.h * 0.5:
                    rows.append([])
                rows[-1].append(d)
            lines = [word for row in rows for word in sorted(row, key=lambda d: d.box.x1)]
        bubbles.append(Bubble(box, lines, "vertical" if vertical else "horizontal"))
    return sort_bubbles(bubbles, direction, lang)


def is_sfx(bubble: Bubble, text: str, confidence: float, complex_bg: bool) -> bool:
    if not complex_bg or len(bubble.lines) != 1:
        return False
    length = sum(c.isalnum() for c in text)
    box = bubble.box
    extreme = max(box.w, box.h) > 9 * min(box.w, box.h)
    return length <= 3 or (length <= 6 and (confidence < 0.5 or extreme))
