"""Recognize the four straight rules around a single upright comic label."""

from bisect import bisect_right

import numpy as np

from app.ocr.detector import Box, Detection


def _edges(dark: np.ndarray, start: int, end: int, margin: int) -> tuple[int, int] | None:
    # A tail can interrupt one side. Look for sustained ink across many rows,
    # allowing for a little detector padding inside the outline.
    rules = dark.mean(axis=0) >= 0.59
    left = np.flatnonzero(rules[: start + margin])
    right = np.flatnonzero(rules[end - margin :])
    if not left.size or not right.size:
        return None
    return int(left[-1]) + 1, end - margin + int(right[0])


def column_frame(rgb: np.ndarray, box: Box) -> Box | None:
    """Return the inside of a narrow paper rectangle, excluding its tail."""
    w, h = box.w, box.h
    if w < 7 or not 1.3 * w <= h <= 9 * w:
        return None
    area = box.pad(round(1.65 * w), rgb.shape[1], rgb.shape[0])
    # The green channel approximates brightness without converting the whole page.
    dark = area.crop(rgb)[:, :, 1] < 165
    x, y = box.x1 - area.x1, box.y1 - area.y1
    margin = max(1, w // 10)
    sides = _edges(dark[y : y + h], x, x + w, margin)
    if sides is None:
        return None
    lft, rgt = sides
    if not 0.9 * w <= rgt - lft <= 2.65 * w or abs(lft + rgt - 2 * x - w) > 0.48 * w:
        return None
    ends = _edges(dark[:, lft:rgt].T, y, y + h, margin)
    if ends is None:
        return None
    top, bottom = ends
    if bottom - top < 1.35 * (rgt - lft) or dark[top:bottom, lft:rgt].mean() > 0.39:
        return None
    # Unlike an oval, both sides remain straight well beyond the glyphs.
    for side in (slice(max(0, lft - 3), lft), slice(rgt, rgt + 3)):
        if dark[top:bottom, side].mean(axis=0).max() < 0.66:
            return None
    # A dark screentone outside an ellipse can also look like four rules.
    # Check for white paper just inside the four corners.
    pad = max(1, (rgt - lft) // 10)
    corners = dark[top:bottom, lft:rgt]
    for rows in (corners[:pad], corners[-pad:]):
        if min(rows[:, :pad].mean(), rows[:, -pad:].mean()) > 0.65:
            return None
    return Box(area.x1 + lft, area.y1 + top, area.x1 + rgt, area.y1 + bottom)


def exclude_tails(lines: list[Detection], rgb: np.ndarray) -> list[Detection]:
    """A short detection on a shared outline can join two otherwise separate columns."""
    if len(lines) < 2:
        return lines
    tails = set()
    tops = [d.box.y1 for d in lines]
    for index, line in enumerate(lines):
        b = line.box
        if b.h < 1.3 * b.w:
            continue
        possible = [
            d.box
            for d in lines[index + 1 : bisect_right(tops, b.y2)]
            if d.box.h < 0.5 * b.h
            and d.box.w <= b.w
            and b.y1 <= d.box.y1
            and d.box.y2 <= b.y2
            and max(b.x1 - d.box.x2, d.box.x1 - b.x2) <= 0.8 * b.w
            and min(b.x2, d.box.x2) - max(b.x1, d.box.x1) <= 0.20 * b.w
        ]
        if not possible:
            continue
        frame = column_frame(rgb, b)
        if frame is not None:
            for a in possible:
                if any(a.x1 <= edge <= a.x2 for edge in (frame.x1, frame.x2)):
                    tails.add(a)
    return [d for d in lines if d.box not in tails] if tails else lines
