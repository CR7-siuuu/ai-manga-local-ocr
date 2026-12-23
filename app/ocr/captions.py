"""Geometry for horizontal display type set over an illustration."""

from itertools import pairwise
from typing import NamedTuple

import cv2
import numpy as np

from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.ocr.small_text import geometry


def horizontal_stack(group: Bubble) -> bool:
    # A column of short English words still has wide *individual* rows.
    if group.orientation != "horizontal" or len(group.lines) < 3:
        return False
    boxes = [line.box for line in group.lines]
    return sum(b.w > 1.3 * b.h for b in boxes) >= 0.75 * len(boxes) and all(
        a.y1 < b.y1 and a.y2 - b.y1 < 0.45 * min(a.h, b.h) for a, b in pairwise(boxes)
    )


def split_heading(rgb, group: Bubble) -> list[Bubble]:
    """Separate a large colored heading and small bylines on light paper."""
    lines = group.lines
    if group.orientation != "horizontal" or not 3 <= len(lines) <= 14:
        return [group]
    heading = lines[0].box
    rest = [line.box for line in lines[1:]]
    size = float(np.median([b.h for b in rest]))
    if (
        heading.w < 6 * heading.h
        or heading.h < 1.35 * size
        or min(b.y1 for b in rest) < heading.y2
        or any(b.w < 2.5 * b.h or b.h > 1.25 * size for b in rest)
    ):
        return [group]
    colors = []
    for line in lines:
        box = line.box
        sample = box.crop(rgb)[:: max(1, box.h // 48), :: max(1, box.w // 256)].astype(np.int16)
        if (sample.min(axis=2) > 223).mean() < 0.35:
            return [group]
        ink = sample[sample.min(axis=2) < 155]
        if len(ink) < 12:
            return [group]
        colors.append(np.median(ink, axis=0))
    if np.min(np.max(np.abs(colors[0] - np.asarray(colors[1:])), axis=1)) < 65:
        return [group]
    return [Bubble(line.box, [line], "horizontal") for line in lines]


def _illustrated(rgb, group):
    if (
        group.inclined_paragraph
        or group.orientation != "horizontal"
        or (len(group.lines) > 1 and group.box.h < group.box.w * 0.6)
    ):
        return False
    info = [geometry(d) for d in group.lines]
    if any(not r or abs(r.slope) > 0.32 for r in info):
        return False
    if not 16 <= np.median([r.height for r in info]) <= 140:
        return False
    sample = group.box.crop(rgb)[:: max(1, group.box.h // 150), :: max(1, group.box.w // 150)]
    # White keylines interspersed with colored art, not an ordinary balloon.
    white = np.min(sample, axis=2) > 222
    return 0.035 < white.mean() < 0.83 and (np.ptp(sample, axis=2) > 25).mean() > 0.16


def join_continuations(rgb, groups: list[Bubble], bands) -> list[Bubble]:
    """Bridge a false break caused by artwork behind regularly spaced rows."""
    possible = [
        i
        for i, g in enumerate(groups)
        if len(g.lines) >= 2 and g.box not in bands and _illustrated(rgb, g)
    ]
    if not possible:
        return groups
    result = groups.copy()
    taken = set()
    for i in possible:
        if i in taken:
            continue
        top = result[i]
        for j, lower in enumerate(result):
            if i == j or j in taken:
                continue
            if not 5 <= len(top.lines) + len(lower.lines) <= 24:
                continue
            a, b = top.lines[-1].box, lower.lines[0].box
            unit = (a.h + b.h) / 2
            if not -0.18 * unit <= b.y1 - a.y2 <= 0.8 * unit:
                continue
            if abs((a.x1 + a.x2) - (b.x1 + b.x2)) > 0.95 * unit:
                continue
            if lower.box in bands or not _illustrated(rgb, lower):
                continue
            rows = [geometry(d) for d in top.lines + lower.lines]
            size = np.median([r.height for r in rows])
            gaps = np.diff([r.y for r in rows])
            if (
                min(gaps) < 0.55 * size
                or max(gaps) > 1.8 * size
                or np.max(np.abs(gaps / np.median(gaps) - 1)) > 0.37
            ):
                continue
            if np.ptp([r.slope for r in rows]) > 0.26:
                continue
            if b.y1 - a.y2 > 5:
                # Exclude the edge of the keyline extending beyond the OCR box.
                trim = min(round(0.09 * unit), (b.y1 - a.y2) // 3)
                gap = rgb[a.y2 + trim : b.y1 - trim, max(a.x1, b.x1) : min(a.x2, b.x2)]
                if not gap.size or np.ptp(gap.mean(axis=(1, 2))) > 78:
                    continue
            combined = Bubble(top.box.union(lower.box), top.lines + lower.lines, "horizontal")
            layers = outlined_rows(rgb, combined)
            if layers is None:
                continue
            # A separate final word can sit on the dark end of a gradient.
            # It must have its own enclosed strokes at the same line pitch.
            if len(lower.lines) == 1:
                x, y = layers.frame[:2]
                last = layers.mask[b.y1 - y : b.y2 - y, b.x1 - x : b.x2 - x]
                if (last > 0).mean() < 0.10 or abs(gaps[-1] - np.median(gaps)) > 0.16 * size:
                    continue
            top = combined
            result[i] = top
            taken.add(j)
    return [group for i, group in enumerate(result) if i not in taken]


def overlaps(a: Box, b: Box) -> bool:
    return a.x1 < b.x2 and b.x1 < a.x2 and a.y1 < b.y2 and b.y1 < a.y2


def leading_glyph(rgb, group: Bubble) -> Detection | None:
    """Locate a single outlined character one line above an illustrated caption."""
    if len(group.lines) < 4 or not horizontal_stack(group) or not _illustrated(rgb, group):
        return None
    rows = [geometry(d) for d in group.lines]
    size = float(np.median([r.height for r in rows]))
    pitch = float(np.median(np.diff([r.y for r in rows])))
    if not 0.8 * size < pitch < 1.9 * size:
        return None
    cx, cy = rows[0].x, rows[0].y - pitch
    region = Box(
        max(0, int(cx - size)),
        max(0, int(cy - 0.7 * size)),
        min(rgb.shape[1], int(cx + size)),
        min(rgb.shape[0], int(cy + 0.7 * size)),
    )
    if region.w < 8 or region.h < 0.8 * size:
        return None
    crop = region.crop(rgb)
    white = cv2.inRange(crop, (220, 220, 220), (255, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    candidates = []
    for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (
            0.58 * size < h < 1.14 * size and 0.14 * size < w < 0.85 * size and 0.12 < w / h < 0.85
        ):
            continue
        if x == 0 or y == 0 or x + w >= region.w or y + h >= region.h:
            continue
        left, top = int(x) + region.x1, int(y) + region.y1
        if abs(left + w / 2 - cx) > 0.45 * size or abs(top + h / 2 - cy) > 0.3 * size:
            continue
        if not 0.12 < area / (h * w) < 0.68:
            continue
        # Reject isolated white objects without an enclosed, darker stroke.
        holes = cv2.connectedComponentsWithStats((labels != idx).astype(np.uint8))[2][1:]
        if not any(
            0 < u and 0 < v and u + a < region.w and v + b < region.h and n > 0.12 * w * h
            for u, v, a, b, n in holes
        ):
            continue
        box = Box(left, top, left + int(w), top + int(h))
        candidates.append(
            Detection(
                box,
                group.score,
                ((box.x1, box.y1), (box.x2, box.y1), (box.x2, box.y2), (box.x1, box.y2)),
            )
        )
    return candidates[0] if len(candidates) == 1 else None


class Lettering(NamedTuple):
    frame: Box
    mask: np.ndarray
    size: float


def outlined_rows(rgb, group):
    """Find the enclosed strokes of dark lettering with a light keyline."""
    if not (
        3 <= len(group.lines) <= 24
        and group.orientation == "horizontal"
        and not group.inclined_paragraph
        and group.box.h > 0.6 * group.box.w
        and group.box.w * group.box.h <= 1_400_000
    ):
        return None
    rows = [geometry(line) for line in group.lines]
    # The detached first letter may be taller than wide and has no baseline.
    if group.lines[0].box.w < group.lines[0].box.h:
        rows[0] = rows[1]
    if any(not r or abs(r.slope) > 0.32 for r in rows):
        return None
    size = float(np.median([r.height for r in rows]))
    if not 16 <= size <= 140 or np.ptp([r.height for r in rows]) > 0.85 * size:
        return None
    frame = group.box.pad(round(0.4 * size), rgb.shape[1], rgb.shape[0])
    origin = frame[:2]
    roi = frame.crop(rgb)
    sample = roi[::3, ::3]
    if (np.ptp(sample, axis=2) > 25).mean() < 0.16:
        return None
    allowed = np.zeros(roi.shape[:2], np.uint8)
    for i, line in enumerate(group.lines, 1):
        cv2.fillConvexPoly(allowed, np.int32(line.polygon) - np.int32(origin), i)
    mask = np.zeros_like(allowed)
    for level in (220, 202):
        white = cv2.inRange(roi, (level,) * 3, (255,) * 3)
        _, ids, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(white))
        x, y, w, h, area = stats.T
        keep = (
            (x > 0)
            & (y > 0)
            & (x + w < mask.shape[1])
            & (y + h < mask.shape[0])
            & (h >= 0.1 * size)
            & (w >= 0.055 * size)
            & (h <= 1.28 * size)
            & (w <= 1.65 * size)
            & (area >= 0.012 * size**2)
            & (area >= w * h * 0.18)
        )
        totals = np.bincount(ids[allowed != 0], minlength=len(keep))
        keep &= totals > 0.79 * area
        mask[keep[ids]] = 255
    # Demand repeated evidence across most rows before replacing the normal mask.
    counts = np.bincount(allowed[mask != 0], minlength=len(rows) + 1)[1:]
    areas = np.bincount(allowed.ravel(), minlength=len(rows) + 1)[1:]
    if (counts > areas * 0.085).mean() < 0.8 or counts.sum() < 0.11 * areas.sum():
        return None
    # A cream balloon also encloses dark letters. A true outline has a much
    # brighter thin rim than the illustration beyond it.
    rim = (cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0) & (mask == 0)
    if not rim.any():
        return None
    bright = roi.min(axis=2) > 241
    if bright[rim].mean() < max(0.28, bright.mean() + 0.16):
        return None
    return Lettering(frame, mask, size)
