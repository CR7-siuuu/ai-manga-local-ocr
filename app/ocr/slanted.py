"""Read narrow, slanted captions using the detector polygon and individual glyphs."""

from typing import NamedTuple

import cv2
import numpy as np

from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble


class Baseline(NamedTuple):
    slope: float
    intercept: float
    height: float


def _geometry(line: Detection):
    if len(line.polygon) != 4:
        return None
    poly = np.asarray(line.polygon)
    edges = np.roll(poly, -1, axis=0) - poly
    lengths = np.linalg.norm(edges, axis=1)
    dx, dy = edges[lengths.argmax()]
    height = lengths.min()
    if height < 3 or abs(dx) < 2.25 * height or not 0.13 <= abs(dy / dx) <= 0.50:
        return None
    return dy / dx, height, poly.mean(axis=0)


def fit(gray: np.ndarray, expected: float) -> Baseline | None:
    """Estimate the center line robustly, ignoring edges, dots and panel rules."""
    height, width = gray.shape
    if gray.size > 180_000 or width < 20:
        return None
    _, _, stats, centers = cv2.connectedComponentsWithStats(cv2.inRange(gray, 0, 136))
    x, y, w, h, area = stats.T
    keep = (area >= 3) & (h >= 3) & (h <= height * 0.70) & (w < width * 0.25)
    keep &= (x > 0) & (x + w < width) & (y > 0) & (y + h < height)
    # Avoid expanding a dense screen of isolated dots into a large fit matrix.
    if not 6 <= keep.sum() <= 512:
        return None
    points = centers[keep].astype(np.float32)
    size = float(np.percentile(h[keep], 70))
    slopes = np.arange(-0.55, 0.56, 0.01)
    offsets = points[:, 1, None] - slopes * points[:, 0, None]
    residual = np.abs(offsets - np.median(offsets, axis=0))
    best = np.minimum(residual, size * 0.56).mean(axis=0).argmin()
    aligned = points[residual[:, best] < size * 0.44]
    if len(aligned) < 6 or np.ptp(aligned[:, 0]) < 0.64 * width:
        return None
    slope, intercept = np.polyfit(aligned[:, 0], aligned[:, 1], 1)
    if not 0.105 <= abs(slope) <= 0.55 or abs(slope - expected) > 0.09:
        return None
    return Baseline(float(slope), float(intercept), size)


def join_fragments(groups: list[Bubble], rgb: np.ndarray, bands: dict) -> list[Bubble]:
    """Bridge a split along an inclined baseline, never across printed rows."""
    candidates = {}
    for i, group in enumerate(groups):
        if group.orientation == "horizontal" and len(group.lines) == 1 and group.box not in bands:
            geometry = _geometry(group.lines[0])
            if geometry is not None:
                candidates[i] = geometry
    taken = set()
    result = groups.copy()
    for i, (slope, height, center) in candidates.items():
        if i in taken:
            continue
        for j, (other, size, midpoint) in candidates.items():
            if j <= i or j in taken:
                continue
            unit = min(height, size)
            if abs(slope - other) > 0.09 or max(height, size) > 1.4 * unit:
                continue
            dx, dy = midpoint - center
            if abs(dy - dx * (slope + other) * 0.5) > 0.32 * unit:
                continue
            left, right = sorted((groups[i], groups[j]), key=lambda g: g.box.x1)
            if not -0.65 * unit < right.box.x1 - left.box.x2 < 0.50 * unit:
                continue
            joint = left.box.union(right.box)
            box = joint.pad(1, rgb.shape[1], rgb.shape[0])
            if box.w * box.h > 180_000:
                continue
            gray = cv2.cvtColor(box.crop(rgb), cv2.COLOR_RGB2GRAY)
            if fit(gray, slope) is None:
                continue
            result[i] = Bubble(joint, left.lines + right.lines, "horizontal")
            taken.add(j)
            break
    return [group for i, group in enumerate(result) if i not in taken]


def expected_slope(bubble: Bubble) -> float | None:
    if bubble.orientation != "horizontal" or not 1 <= len(bubble.lines) <= 2:
        return None
    first = _geometry(bubble.lines[0])
    if first is None:
        return None
    if len(bubble.lines) == 2:
        second = _geometry(bubble.lines[1])
        if second is None or abs(first[0] - second[0]) > 0.09:
            return None
    return float(first[0])


def straighten(rgb: np.ndarray, region: Box, expected: float) -> np.ndarray | None:
    """Sample once along and across the baseline for the existing English reader."""
    box = region.pad(1, rgb.shape[1], rgb.shape[0])
    if box.w * box.h > 180_000:
        return None
    line = fit(cv2.cvtColor(box.crop(rgb), cv2.COLOR_RGB2GRAY), expected)
    if line is None:
        return None
    scale = 3 if line.height < 18 else 1
    half = line.height * 0.82
    x = np.arange(box.w * scale, dtype=np.float32) / scale
    y = np.arange(round(half * scale * 2), dtype=np.float32) / scale - half
    map_y = box.y1 + line.intercept + x[None, :] * line.slope + y[:, None]
    map_x = box.x1 + x[None, :] - line.slope * y[:, None]
    crop = cv2.remap(rgb, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return ((crop.astype(np.float32) - 100) * 2.12).clip(0, 255).astype(np.uint8)


def include_dash(rgb: np.ndarray, bubble: Bubble) -> Box:
    """Cover a clipped final dash without growing into the panel border."""
    last = max((line.box for line in bubble.lines), key=lambda b: b.y2)
    height = last.h
    left = max(0, last.x2 - height)
    crop = rgb[last.y1 : last.y2, left : last.x2 + height]
    if not crop.size or height > 512:
        return bubble.box
    ink = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), 0, 90)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    for x, y, w, h, _ in stats[1:]:
        end = int(left + x + w)
        if (
            3 * h <= w < height
            and 0.16 * height < y < 0.80 * height
            and x + w < crop.shape[1]
            and left + x <= last.x2 + 1
            and end > bubble.box.x2
        ):
            return bubble.box._replace(x2=end)
    return bubble.box
