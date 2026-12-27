"""Bounded detector retries for tiny captions and tightly spaced, tilted text."""

from collections.abc import Callable, Iterator
from functools import reduce
from itertools import islice
from typing import NamedTuple

import cv2
import numpy as np

from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble

Detect = Callable[[np.ndarray], list[Detection]]


class Row(NamedTuple):
    slope: float
    height: float
    x: float
    y: float


class Strip(NamedTuple):
    box: Box
    height: float
    glyphs: int
    covered: int


def geometry(line: Detection) -> Row | None:
    if len(line.polygon) != 4:
        return None
    vertices = np.float32(line.polygon)
    edges = np.roll(vertices, -1, axis=0) - vertices
    longest = (edges * edges).sum(axis=1).argmax()
    dx, dy = edges[longest]
    height = np.linalg.norm(edges[(longest + 1) % 4])
    if dx == 0 or height < 2:
        return None
    x, y = vertices.mean(axis=0)
    return Row(float(dy / dx), float(height), float(x), float(y))


def straighten(rgb: np.ndarray, line: Detection, row: Row, padding: float) -> np.ndarray:
    """Sample the narrow polygon instead of including adjacent lines in its rectangle."""
    half = max(row.height, 5) * padding / 2
    scale = min(4.0, 4096 / (line.box.w + 2), 192 / (2 * half))
    y = np.arange(max(1, round(2 * half * scale)), dtype=np.float32) / scale - half
    x = np.arange(round((line.box.w + 2) * scale), dtype=np.float32) / scale + line.box.x1 - 1
    map_y = row.y + (x[None, :] - row.x) * row.slope + y[:, None]
    map_x = x[None, :] - y[:, None] * row.slope
    return cv2.remap(rgb, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _coverage(outer: Box, inner: Box) -> float:
    dx = min(outer.x2, inner.x2) - max(outer.x1, inner.x1)
    dy = min(outer.y2, inner.y2) - max(outer.y1, inner.y1)
    return max(0, dx) * max(0, dy) / (inner.w * inner.h)


def _rescan(rgb: np.ndarray, region: Box, scale: float, detect: Detect) -> list[Detection]:
    """Return every box and polygon in page coordinates, including clipped edge cases."""
    scale = min(scale, 1440 / max(region.w, region.h))
    if scale <= 1:
        return []
    enlarged = cv2.resize(region.crop(rgb), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def project(x, y):
        return (
            min(region.x2, region.x1 + round(x / scale)),
            min(region.y2, region.y1 + round(y / scale)),
        )

    recovered = []
    for line in detect(enlarged):
        x, y, right, bottom = line.box
        box = Box(*project(x, y), *project(right, bottom))
        if box.w >= 2 and box.h >= 2:
            poly = tuple(project(*point) for point in line.polygon)
            recovered.append(Detection(box, line.score, poly))
    return recovered


def _strips(rgb: np.ndarray, raw: list[Detection]) -> list[Strip]:
    """Link centers of small ink components along a common horizontal baseline."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    reduced = max(width, height) > 1440
    short = max(8, min(23, round(min(width, height) * 0.014)))
    ink = cv2.inRange(gray, 0, 123 if reduced else 150)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    w, h, area = stats[:, 2:].T
    ok = (h >= (3 if reduced else 4)) & (h <= short) & (w <= h * (4 if reduced else 2.7))
    ok &= (area >= 3) & (area <= h * w * (1.0 if reduced else 0.97))
    if not 5 <= ok.sum() <= 50_000:
        return []
    x, y, w, h = stats[ok, :4].T
    cx, cy = x + w // 2, y + h // 2
    points = np.zeros_like(gray)
    points[cy, cx] = 1
    gap = max(10, min(25, round(short * 2.4)))
    band = max(3, min(5, short // 4)) if reduced else max(3, short // 3)
    linked = cv2.dilate(points, np.ones((band, gap), np.uint8))
    count, regions, boxes, _ = cv2.connectedComponentsWithStats(linked)
    ids = regions[cy, cx]
    counts = np.bincount(ids, minlength=count)
    candidates = np.flatnonzero((counts >= 5) & (boxes[:, 2] > 4 * boxes[:, 3]))
    result = []
    # Limit the work even on stippled art with thousands of tiny components.
    for i in sorted(candidates, key=lambda k: -counts[k])[:64]:
        selected = ids == i
        size = float(np.median(h[selected]))
        if np.ptp(cy[selected]) > size * 1.15:
            continue
        zone = Box(
            int(x[selected].min()),
            int(y[selected].min()),
            int((x[selected] + w[selected]).max()),
            int((y[selected] + h[selected]).max()),
        )
        if not size * 4.3 <= zone.w <= counts[i] * 3 * size:
            continue
        if np.mean(zone.pad(1, width, height).crop(gray) > 192) < 0.40:
            continue
        covered = 0
        for line in raw:
            box = line.box
            if min(zone.y2, box.y2) - max(zone.y1, box.y1) > 0.54 * min(zone.h, box.h):
                covered += max(0, min(zone.x2, box.x2) - max(zone.x1, box.x1))
        if covered < zone.w * 0.83:
            result.append(Strip(zone, size, int(counts[i]), covered))
    return result


def _recover_notes(rgb: np.ndarray, raw: list[Detection], detect: Detect) -> list[Detection]:
    height, width = rgb.shape[:2]
    strips = _strips(rgb, raw)
    for i, (zone, size, count, covered) in enumerate(strips[:5]):
        if any(_coverage(line.box, zone) > 0.83 for line in raw):
            continue
        for other, other_height, glyphs, found in strips[i + 1 :]:
            if abs(other.y1 + other.y2 - zone.y1 - zone.y2) < 0.7 * size and max(
                other.x1 - zone.x2, zone.x1 - other.x2
            ) < 5 * max(size, other_height):
                zone = zone.union(other)
                size = max(size, other_height)
                count += glyphs
                covered += found
        minimum = 5 if not covered and zone.w >= size * 9 else 7
        if count < minimum or size > max(10, min(width, height) * 0.009) or covered > 0.7 * zone.w:
            continue
        dx, dy = round(size * (3 if covered else 8)), round(size * 3)
        region = Box(
            max(0, zone.x1 - dx),
            max(0, zone.y1 - dy),
            min(width, zone.x2 + dx),
            min(height, zone.y2 + dy),
        )
        for line in _rescan(rgb, region, min(3.5, 20 / size), detect):
            b = line.box
            row = geometry(line)
            if not row or abs(row.slope) > 0.055 or line.score < 0.84 or b.w < 4 * b.h:
                continue
            if _coverage(b, zone) < 0.72 or b.w < 1.22 * covered:
                continue
            # Do not rejoin separate detections just because the zoomed detector
            # found a long rectangle across both of them.
            hits = [d for d in raw if _coverage(b, d.box) > 0.55]
            if len(hits) > 1 or any(d.box.w > 0.8 * b.w or d.box.h > 1.8 * b.h for d in hits):
                continue
            raw = [d for d in raw if d not in hits] + [line]
            break
    return raw


def _tilted(lines: list[Detection]) -> Iterator[tuple[Detection, Row]]:
    for line in lines:
        row = geometry(line)
        if (
            row
            and 0.065 < abs(row.slope) < 0.52
            and line.box.w >= 4 * row.height
            and line.score > 0.7
        ):
            yield line, row


def _clusters(raw: list[Detection]) -> Iterator[list[tuple[Detection, Row]]]:
    potential = sorted(_tilted(raw), key=lambda pair: pair[0].box.w)
    while potential:
        anchor, row = potential.pop()
        cluster = [(anchor, row)]
        for other, candidate in potential:
            dx = min(anchor.box.x2, other.box.x2) - max(anchor.box.x1, other.box.x1)
            if (
                abs(row.slope - candidate.slope) < 0.058
                and dx > 0.48 * min(anchor.box.w, other.box.w)
                and abs(row.y - candidate.y) < max(3 * anchor.box.h, 10 * candidate.height)
                and max(row.height, candidate.height) < 2.65 * min(row.height, candidate.height)
            ):
                cluster.append((other, candidate))
        if len(cluster) >= 3:
            potential = [pair for pair in potential if pair not in cluster]
            yield cluster


def _paragraph(rgb, detect, cluster) -> Bubble | None:
    size = float(np.median([row.height for _, row in cluster]))
    if not 4 <= size <= 36:
        return None
    slope = float(np.median([row.slope for _, row in cluster]))
    zone = reduce(Box.union, (d.box for d, _ in cluster))
    region = zone.pad(round(size * 1.6), rgb.shape[1], rgb.shape[0])
    scale = min(3.2, 38 / size, 1250 / max(region.w, region.h))
    if scale < 1.15:
        return None
    fine = _rescan(rgb, region, scale, detect)
    aligned = [
        (line, row)
        for line, row in _tilted(fine)
        if abs(row.slope - slope) < 0.048
        and line.score > 0.8
        and zone.x1 < row.x < zone.x2
        and zone.y1 - size * 0.5 < row.y < zone.y2 + size * 0.5
    ]
    if not max(4, len(cluster) - 1) <= len(aligned) <= 36:
        return None
    # Reading order is perpendicular to the baselines, not the y coordinate
    # of the topmost corner of each (possibly very long) line.
    aligned.sort(key=lambda pair: pair[1].y - slope * pair[1].x)
    heights = np.array([row.height for _, row in aligned])
    pitch = np.median(heights)
    if np.mean(np.abs(heights / pitch - 1) > 0.55) > 0.21:
        return None
    offsets = np.array([row.y - slope * row.x for _, row in aligned])
    if np.any(np.diff(offsets) > 2.5 * pitch) or np.any(np.diff(offsets) < 0.35 * pitch):
        return None
    box = reduce(Box.union, (line.box for line, _ in aligned))
    if _coverage(zone, box) < 0.65:
        return None
    return Bubble(box, [line for line, _ in aligned], "horizontal", inclined_paragraph=True)


def refine(
    rgb: np.ndarray, raw: list[Detection], detect: Detect
) -> tuple[list[Detection], list[Bubble]]:
    """Refine small horizontal notes and isolate dense sloping groups before merging."""
    if len(raw) > 320 or rgb.shape[0] * rgb.shape[1] > 6_000_000:
        return raw, []
    remaining = _recover_notes(rgb, raw, detect)
    separate = []
    for cluster in islice(_clusters(remaining), 3):
        if any(line not in remaining for line, _ in cluster):
            continue
        paragraph = _paragraph(rgb, detect, cluster)
        if paragraph is None:
            continue
        old = [line for line, _ in cluster]
        box = paragraph.box
        size = float(np.median([row.height for _, row in _tilted(paragraph.lines)]))
        covered = box.pad(round(size * 0.45), rgb.shape[1], rgb.shape[0])
        remaining = [d for d in remaining if d not in old and _coverage(covered, d.box) <= 0.56]
        separate.append(paragraph)
    return remaining, separate


def waveform(rgb: np.ndarray, box: Box) -> bool:
    """An isolated graph has a single thin trace across the entire detection."""
    if not (14 <= box.h <= 155 and 3.5 * box.h < box.w <= 2300):
        return False
    gray = cv2.cvtColor(box.crop(rgb), cv2.COLOR_RGB2GRAY)
    if np.mean(gray > 217) < 0.69:
        return False
    stroke = gray < 182
    if stroke.mean() > 0.18 or stroke.any(axis=0).mean() < 0.98:
        return False
    runs = ((~stroke[:-1]) & stroke[1:]).sum(axis=0) + stroke[0]
    if np.mean(runs == 1) < 0.96:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(stroke.astype(np.uint8))
    return bool(np.any((stats[1:, 2] >= 0.95 * box.w) & (stats[1:, 3] >= 0.47 * box.h)))


def unlikely_reading(rgb: np.ndarray, box: Box, text: str, confidence: float) -> bool:
    """Reject uncertain artwork fragments, never a verified speech balloon."""
    letters = sum(c.isalnum() for c in text)
    if not letters and all(c in ".。．…· " for c in text):
        # Keep an unframed pause in the original art. Faint apparatus, motion
        # lines and hatching are also commonly decoded as repeated periods.
        return True
    if 0 < letters <= 3 and confidence < 0.80 and min(box.w, box.h) < 60:
        gray = box.crop(rgb)[:, :, 1]
        # Tiny icons and low-contrast lines on a bright screen lack the
        # darker stroke cores of printed letters. Framed text is exempt.
        if np.mean(gray > 224) > 0.58 and np.mean(gray < 80) < 0.036:
            return True
    if letters and (
        confidence >= 0.58
        or (confidence >= 0.46 and letters >= 3 and text.isascii() and text.isalpha())
    ):
        return False
    pixels = box.crop(rgb)[:: max(1, box.h // 48), :: max(1, box.w // 48)]
    sample = pixels[:, :, 1]
    # A saturated background can look white or black in a single channel.
    # Use all channels for the paper test. Keep the edge test inexpensive.
    paper = max(np.mean(pixels.min(axis=2) > 228), np.mean(pixels.max(axis=2) < 27))
    if not letters:
        # Noisy decoder loops, empty brackets and isolated punctuation on
        # busy panel art would otherwise turn into large, opaque erasers.
        return (
            len(text) > 15
            or not any(c in "?？!！…。.．" for c in text)
            or (paper < 0.55 and (confidence < 0.46 or not any(c in "?？!！" for c in text)))
        )
    if confidence < 0.55 and not any(c.isalpha() for c in text):
        return True
    if paper < 0.52 and confidence < 0.55:
        # Soft shading, an eye or a distant landscape can produce an
        # accidental line. Check for the high-frequency edges of real ink.
        plane = box.crop(rgb)[:, :, 1]
        if plane.size < 300_000:
            edges = np.abs(cv2.Laplacian(plane, cv2.CV_32F))
            if np.mean(edges > 85) < 0.055 or np.std(sample) < 32:
                return True
    # Preserve short, legible names and stylized sound effects. Penalize low
    # contrast on illustrated regions and uncertain single-symbol guesses.
    return confidence < (0.32 if letters <= 2 else 0.24) or (
        paper < 0.52 and (confidence < 0.40 or letters <= 2 or np.std(sample) < 39)
    )


def stray_mark(box: Box, paragraphs: list[Bubble]) -> bool:
    """Check only small neighboring marks that failed recognition."""
    for paragraph in paragraphs:
        zone = paragraph.box
        if zone.x1 < box.x1 and box.x2 < zone.x2 and zone.y2 < box.y2:
            size = float(np.median([row.height for _, row in _tilted(paragraph.lines)]))
            if box.w < 3.2 * size and box.h < 2.6 * size and box.y2 - zone.y2 < 2.1 * size:
                return True
    return False
