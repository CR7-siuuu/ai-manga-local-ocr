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
    inclined_paragraph: bool = False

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
    # A large, tilted callout can span the height of several neighboring
    # dialogue lines. Their vertical overlap alone does not imply one row.
    if thickness > 2.4 * min(a.h, b.h) and dx <= 0:
        return False
    stacked = dx >= 0.45 * min(a.w, b.w) and -dy <= 0.95 * thickness
    same_row = dy >= 0.6 * min(a.h, b.h) and -dx <= 1.1 * thickness
    if stacked:
        return not _border(gray, a, b, False)
    return same_row and not _border(gray, a, b, True)


def split_columns(group: Bubble) -> list[Bubble]:
    """Split persistent gutters between two stacks, never an isolated word gap."""
    lines = group.lines
    if group.orientation != "horizontal" or not 4 <= len(lines) <= 70:
        return [group]
    height = float(np.median([line.box.h for line in lines]))
    ordered = sorted(lines, key=lambda line: line.box.x1)
    # Sweep all possible cuts. A wide line spanning both stacks vetoes a cut.
    best, boundary = max(4.0, 0.42 * height), None
    edge = ordered[0].box.x2
    for i in range(2, len(lines) - 1):
        edge = max(edge, ordered[i - 1].box.x2)
        gap = ordered[i].box.x1 - edge
        if gap < best:
            continue
        left, right = ordered[:i], ordered[i:]
        a, b = (reduce(Box.union, (d.box for d in side)) for side in (left, right))
        if min(a.y2, b.y2) - max(a.y1, b.y1) < 1.25 * height:
            continue
        if min(a.w, b.w) < 1.35 * height:
            continue
        if any(np.ptp([d.box.y1 for d in side]) < 0.6 * height for side in (left, right)):
            continue
        best, boundary = gap, edge
    if boundary is None:
        return _split_offset(group, height)
    result = []
    for side in (
        [d for d in lines if d.box.x2 <= boundary],
        [d for d in lines if d.box.x1 > boundary],
    ):
        box = reduce(Box.union, (d.box for d in side))
        result.extend(split_columns(Bubble(box, side, "horizontal")))
    return result


def _split_offset(group: Bubble, height: float) -> list[Bubble]:
    """Two stepped captions can overlap at a corner without sharing a gutter."""
    centers = np.array([(d.box.x1 + d.box.x2) / 2 for d in group.lines])
    order = np.argsort(centers)
    gaps = np.diff(centers[order])
    i = int(gaps.argmax()) + 1
    if min(i, len(order) - i) < 2 or gaps[i - 1] < 1.5 * height:
        return [group]
    stacks = []
    for part in (order[:i], order[i:]):
        # Require two repeated centers, not an indented line or a single word.
        if np.ptp(centers[part]) > height:
            return [group]
        members = sorted((group.lines[k] for k in part), key=lambda d: d.box.y1)
        box = reduce(Box.union, (d.box for d in members))
        if box.h < 1.7 * height or box.w < 1.45 * height:
            return [group]
        stacks.append(Bubble(box, members, "horizontal"))
    first, second = sorted(stacks, key=lambda item: item.box.y1)
    shared = min(first.box.x2, second.box.x2) - max(first.box.x1, second.box.x1)
    if first.box.y2 - second.box.y1 > 1.2 * height or shared > 0.45 * min(
        first.box.w, second.box.w
    ):
        return [group]
    return [first, second]


def sort_bubbles(bubbles: list[Bubble], direction: Direction, lang: str) -> list[Bubble]:
    vertical = sum(b.orientation == "vertical" for b in bubbles)
    rtl = direction == "rtl" or (
        direction == "auto" and (lang in ("ja", "ar") or vertical > len(bubbles) / 2)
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
            lines = [
                word
                for row in rows
                for word in sorted(row, key=lambda d: d.box.x1, reverse=lang == "ar")
            ]
        bubbles.append(Bubble(box, lines, "vertical" if vertical else "horizontal"))
    return sort_bubbles(bubbles, direction, lang)


def is_sfx(bubble: Bubble, text: str, confidence: float, complex_bg: bool) -> bool:
    if not complex_bg or len(bubble.lines) != 1:
        return False
    letters = "".join(c for c in text if c.isalnum())
    length = len(letters)
    # Short questions and ordinary kana replies can sit directly over art.
    # Keep the short-effect rule for katakana, emphatic sounds and repetitions.
    if confidence >= 0.8 and length:
        if text.rstrip().endswith(("?", "？")):
            return False
        if (
            length >= 2
            and any("ぁ" <= c <= "ん" for c in letters)
            and not any("ァ" <= c <= "ン" for c in letters)
            and len(set(letters)) > 1
            and not text.rstrip().endswith(("!", "！", "っ", "ー"))
        ):
            return False
    box = bubble.box
    extreme = max(box.w, box.h) > 9 * min(box.w, box.h)
    return length <= 3 or (length <= 6 and (confidence < 0.5 or extreme))
