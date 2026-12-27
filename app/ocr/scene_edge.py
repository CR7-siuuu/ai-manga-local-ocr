"""Trace a partially obscured paper edge from both sides of an outside caption."""

from typing import NamedTuple

import cv2
import numpy as np

from app.ocr.detector import Box


class Rim(NamedTuple):
    paper: np.ndarray
    line: np.ndarray
    color: np.ndarray


class Border(NamedTuple):
    color: np.ndarray
    distance: np.ndarray
    matches: np.ndarray
    width: int


def border(image, paper):
    """Estimate a dark border only around a previously verified interior."""
    if not paper.any() or paper.all():
        return None
    # Follow both straight and diagonal edges. Sample several layers so a
    # dark character near the rim cannot by itself dictate the line width.
    dist = cv2.distanceTransform(np.uint8(paper == 0), cv2.DIST_C, 3)
    first = (dist > 0) & (dist <= 2)
    if first.sum() < 32:
        return None
    color = np.median(image[first], axis=0).astype(np.int16)
    if color.max() > 108:
        return None
    matches = np.abs(image.astype(np.int16) - color).max(axis=2) < 17
    width = 0
    for i in range(1, 7):
        layer = dist == i
        if layer.sum() < 15 or matches[layer].mean() < (0.50 if i <= 2 else 0.37):
            break
        width = i
    return Border(color, dist, matches, width) if width >= 2 else None


def close_light_strokes(image, paper, alpha, background, fill):
    """Follow bright interior strokes only into a measured dark outline."""
    edge = border(image, paper)
    if edge is None or np.max(background - edge.color) < 18:
        return fill
    # Reserve the outermost layer. Never chase a white stroke out into
    # a different caption, even if both have the same foreground color.
    depth = min(4, edge.width - 1)
    bright = image.min(axis=2) > max(136, int(background.max()) + 36)
    path = np.uint8(bright & (alpha > 0))
    band = (edge.distance > 0) & (edge.distance <= depth) & bright
    if not path.any() or not band.any():
        return fill
    for _ in range(depth):
        path |= (cv2.dilate(path, None) != 0) & band
    gap = (path > 0) & band
    if not gap.any():
        return fill
    result = np.broadcast_to(fill, image.shape).copy()
    result[gap] = edge.color
    alpha[gap] = 255
    return result


def _trace(rgb, box, window):
    """Local coordinates have the balloon above the caption."""
    if not 8 <= box.w <= 470:
        return None
    side = min(60, max(27, box.w // 2))
    span = min(40, max(20, round(box.w * 0.25)))
    region = Box(
        max(0, box.x1 - side),
        max(0, box.y1 - span),
        min(rgb.shape[1], box.x2 + side),
        min(len(rgb), box.y1 + 16),
    )
    if region.w < box.w + 22 or region.h < 20:
        return None
    sample = region.crop(rgb)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    # The rim is a thin dark run, with a continuous light margin inside.
    # Exclude isolated paper flecks inside outlined lettering.
    edge = (gray[2:] < 117) & (gray[1:-1] > 158) & (gray[:-2] > 162)
    edge |= (gray[2:] < 54) & (gray[1:-1] > 94) & (gray[:-2] > 93)
    u = np.arange(region.w)
    center = 0.5 * (box.x1 + box.x2) - region.x1
    scale = 0.5 * box.w
    v = 1 + edge.shape[0] - np.argmax(edge[::-1], axis=0)
    anchors = edge.any(axis=0) & (np.abs(u - center) > scale + 2)
    if anchors.sum() < 18:
        return None
    norm = (u - center) / scale
    design = np.column_stack((norm * norm, norm, np.ones(len(u))))

    def fit(valid):
        if valid.sum() < 15:
            return None
        solution = np.linalg.lstsq(design[valid], v[valid], rcond=None)[0]
        return design @ solution

    valid = anchors.copy()
    for limit in (5, 2.6, 1.45):
        curve = fit(valid)
        if curve is None:
            return None
        valid = anchors & (np.abs(curve - v) < limit)
    if min(valid[u < center].sum(), valid[u > center].sum()) < 7 or valid.sum() < max(
        0.58 * anchors.sum(), 0.72 * side
    ):
        return None
    if np.abs(curve[int(center)] + region.y1 - box.y1) > 13:
        return None
    # Refit with visible pieces between individual glyphs. Do not fit the
    # glyphs themselves or a flat line through the middle of a curved arc.
    near = edge.any(axis=0) & (np.abs(curve - v) < 1.05)
    final = fit(near)
    if final is None or np.max(np.abs(np.diff(final))) > 1.55:
        return None
    arc = np.rint(final).astype(int)
    snap = near & (np.abs(v - final) < 1.25)
    arc[snap] = v[snap]
    color = np.median(sample[v[valid], u[valid]], axis=0).astype(np.uint8)
    # Measure thickness on unoccluded stretches at the sides.
    rows = v[valid] + np.arange(8)[:, None]
    run = gray[rows.clip(max=len(gray) - 1), u[valid]]
    match = run < min(130, int(np.mean(color)) + 10)
    thickness = np.logical_and.accumulate(match, axis=0).sum(axis=0)
    short = thickness[(thickness > 0) & (thickness <= 6)]
    if len(short) < 0.52 * len(thickness):
        return None
    width = round(float(np.median(short)))
    if not 1 <= width <= 6 or (np.abs(short - width) > 1).mean() > 0.20:
        return None
    x = np.arange(window.x1, window.x2) - region.x1
    z = np.arange(window.y1, window.y2)[:, None] - region.y1
    first = arc[x.clip(0, len(arc) - 1)]
    if ((first < 0) | (first > region.h)).mean() > 0.08:
        return None
    paper = z < first
    line = (z >= first) & (z < first + width)
    return Rim(paper, line, color)


def boundary(rgb, window, group, neighbors):
    """Look only toward another detector, never toward empty artwork."""
    b = group.box
    tested = set()
    for other in neighbors:
        if other is group:
            continue
        a = other.box
        dx = min(a.x2, b.x2) - max(a.x1, b.x1)
        dy = min(a.y2, b.y2) - max(a.y1, b.y1)
        if min(dx, dy) < -35 or max(dx, dy) < 6 or min(dx, dy) > 12:
            continue
        transpose = dx < dy
        reverse = a.x1 + a.x2 > b.x1 + b.x2 if transpose else a.y1 + a.y2 > b.y1 + b.y2
        if (transpose, reverse) in tested:
            continue
        tested.add((transpose, reverse))
        rim = _oriented(rgb, b, window, transpose, reverse)
        if rim is not None:
            return rim
    return None


def _oriented(rgb, b, window, transpose, reverse):
    pic = rgb.transpose(1, 0, 2) if transpose else rgb
    if reverse:
        pic = pic[::-1]

    def remap(rect):
        x, y, r, t = rect
        if transpose:
            x, y, r, t = y, x, t, r
        if reverse:
            y, t = len(pic) - t, len(pic) - y
        return Box(x, y, r, t)

    rim = _trace(pic, remap(b), remap(window))
    if rim is not None:

        def back(data):
            if reverse:
                data = data[::-1]
            return data.T if transpose else data

        return Rim(back(rim.paper), back(rim.line), rim.color)
    return None
