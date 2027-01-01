"""Recover lettering colours from source pixels and the actual erasure surface."""

from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np

from app.ocr.detector import Box


class TextStyle(NamedTuple):
    ink_color: str | None = None
    outline_color: str | None = None


def _hex(rgb):
    # Preserve deliberate charcoal and tints. Only snap neutral codec noise.
    if np.ptp(rgb) <= 8:
        if rgb.max() <= 9:
            return "#000000"
        if rgb.min() >= 246:
            return "#ffffff"
    return "#" + bytes(rgb).hex()


def _luminance(rgb):
    c = np.asarray(rgb, dtype=float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [
        0.2126,
        0.7152,
        0.0722,
    ]


def _difference(image, clean, lab):
    # OpenCV's byte Lab stores L* in [0,255]. Keep squared Delta E for ranking.
    light, a, b = cv2.split(cv2.absdiff(lab, cv2.cvtColor(clean, cv2.COLOR_RGB2LAB)))
    strength = cv2.multiply(light, light, scale=(100 / 255) ** 2, dtype=cv2.CV_32F)
    cv2.accumulateSquare(a, strength)
    cv2.accumulateSquare(b, strength)
    r, g, b = cv2.split(cv2.absdiff(image, clean))
    maximum = cv2.max(cv2.max(r, g), b)
    luma = cv2.subtract(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY),
        dtype=cv2.CV_32F,
    )
    # Subsampled chroma can extend a couple of pixels beyond the luma edge.
    changed = (maximum >= 34) | ((maximum >= 16) & (strength >= 6**2) & (abs(luma) >= 11))
    return changed, strength, luma


def _foreground(changed, alpha, lines):
    h, w = changed.shape
    if alpha is not None:
        changed &= alpha > 0
    # Label before clipping so a curved contour cannot turn into isolated "glyphs".
    n, labels, stats, _ = cv2.connectedComponentsWithStats(changed.view(np.uint8))
    x, y, width, height, area = stats.T
    edge = (x == 0) | (y == 0) | (x + width == w) | (y + height == h)
    frame = (width >= 0.85 * w) | (height >= 0.85 * h)
    thin = np.maximum(width, height) > 7 * np.minimum(width, height)
    # A wide stroke can join an entire word. Provisionally keep large inset
    # regions only for the two-colour enclosure test below.
    giant = area > 0.55 * w * h
    keep = (area >= 3) & ~(edge & (frame | thin | giant))
    keep &= ~(thin & frame & (np.minimum(width, height) <= 4))
    keep[0] = False
    if lines:
        support = np.zeros_like(changed)
        for line in lines:
            region = line.pad(max(2, min(line.w, line.h) // 9), w, h)
            if min(region.w, region.h) > 0:
                region.crop(support)[:] = True
        inside = np.bincount(labels[support & changed], minlength=n)
        keep &= inside >= area * 0.45
        changed &= support
    # A padded line can itself overlap the corners of a curved balloon.
    if (edge & keep).any():
        margin = max(1, min(h, w) // 6)
        center = labels[margin:-margin, margin:-margin]
        inside = np.bincount(center.ravel(), minlength=n)
        keep &= ~edge | (inside > 0.18 * area)
    return changed & keep[labels], np.any(giant & keep)


def _mode(rgb, lab, indices):
    """Vote in coarse Lab cells, then measure source RGB near the winning cell."""
    chosen = indices[:: max(1, len(indices) // 4096)]
    values = lab[chosen].astype(np.int16)
    l, a, b = (values >> 4).T
    peak = int(np.bincount((l << 8) + (a << 4) + b).argmax())
    center = np.array([peak >> 8, peak >> 4 & 15, peak & 15], np.int16) * 16 + 8
    close = np.max(np.abs(values - center), axis=1) <= 16
    return np.rint(np.median(rgb[chosen[close]], axis=0)).astype(np.uint8)


def _ridge(depth):
    return (depth > 0) & (depth == cv2.dilate(depth, None))


def _near(image, color, tolerance):
    c = color.astype(float)
    return cv2.inRange(image, c - tolerance, c + tolerance)


def _subsampled_ink(image, clean, fg, luma):
    """Fit a single ink to 4:2:0 data on flat paper.

    Luma follows coverage at full resolution. Chroma follows approximately
    the same coverage blurred by the subsampling filter. Accept this model
    only when it explains the data better than ordinary RGB antialiasing.
    """
    idx = np.flatnonzero(fg)
    idx = idx[:: max(1, len(idx) // 3072)]
    bg = clean.reshape(-1, 3)[idx]
    if np.ptp(bg, axis=0).max() > 12:
        return None
    y = luma.ravel()[idx]
    peak = np.median(y[abs(y) >= np.percentile(abs(y), 88)])
    if abs(peak) < 55:
        return None
    # The fringe often clips individual channels against black or white.
    # Fit to the centres, retaining the whole luma image for the blur.
    strong = abs(y) >= 0.35 * abs(peak)
    idx, bg, y = idx[strong], bg[strong], y[strong]
    chroma = image.reshape(-1, 3)[idx].astype(np.float32) - bg - y[:, None]
    energy = np.sum(chroma * chroma)
    if energy < 25**2 * len(idx):
        return None

    def fit(coverage):
        scale = (coverage @ chroma) / max(1, coverage @ coverage)
        error = np.sum((chroma - coverage[:, None] * scale) ** 2)
        return scale, error

    _, direct = fit(y)
    if direct < 0.012 * energy:
        return None
    scale, error = fit(cv2.GaussianBlur(luma, (5, 5), 1.05).ravel()[idx])
    if error >= min(0.16 * energy, direct):
        return None
    ink = np.median(bg, axis=0) + peak * (1 + scale)
    return np.rint(ink.clip(0, 255)).astype(np.uint8)


def _segment_error(rgb, clean, ink, sample):
    """Squared distance to the local background-to-ink segment, including t < 0."""
    bg = clean.reshape(-1, 3)[sample].astype(np.float32)
    v = ink - bg
    u = rgb[sample] - bg
    t = np.clip((v * u).sum(1) / np.maximum(1, (v * v).sum(1)), 0, 1)
    return np.sum((u - t[:, None] * v) ** 2, axis=1)


def _separate(image, clean, lab, fg, depth, raw, seed):
    """Verify an exterior band. A second word in another colour is not a keyline."""
    rgb = image.reshape(-1, 3)
    other = np.flatnonzero(fg & (_near(image, seed, 43) == 0))
    minimum = max(8, 0.025 * fg.sum())
    if len(other) < minimum:
        return None
    inner = fg & (_near(image, seed, 27) != 0)
    # With a broad merged keyline, outer AA can outnumber the thin fill.
    # Search away from the background if the first colour reaches the edge.
    rim = raw == 1
    if inner.sum() > 0.65 * fg.sum() and np.count_nonzero(inner & rim) > 0.2 * rim.sum():
        inset = other[depth.ravel()[other] >= 2]
        if len(inset) >= 0.2 * len(other):
            other = inset
    # A narrow saturated ring can have fewer votes than the repeated AA
    # transition on straight edges. Prefer pixels off the segment.
    votes = other[:: max(1, len(other) // 2048)]
    error = _segment_error(rgb, clean, seed, votes)
    distinct = error > 22**2
    if distinct.mean() > 0.2:
        votes = votes[error >= np.median(error[distinct])]
    alt = _mode(rgb, lab, votes)
    outer = fg & (_near(image, alt, 23) != 0)
    if min(inner.sum(), outer.sum()) < minimum:
        return None

    # Adjacent letters can merge into a thick keyline whose central ridges
    # outnumber the thin fill. Decide polarity by depth, never by population.
    di = (np.median(depth[inner]) + np.median(raw[inner])) / 2
    do = (np.median(depth[outer]) + np.median(raw[outer])) / 2
    if do > di:
        inner, outer, seed, alt, di, do = outer, inner, alt, seed, do, di
    if di < do + 0.45:
        return None
    boundary = inner & (cv2.erode(inner.view(np.uint8), None) == 0)
    adjacent = boundary & (cv2.dilate(outer.view(np.uint8), None, iterations=2) != 0)
    if not adjacent.any() or adjacent.sum() < 0.63 * boundary.sum():
        return None
    axis = int(fg.shape[0] < fg.shape[1])
    extent = np.flatnonzero(np.any(fg, axis=1 - axis))
    covered = np.flatnonzero(np.any(adjacent, axis=1 - axis))
    if np.ptp(covered) < 0.6 * np.ptp(extent):
        return None

    where = np.flatnonzero(outer)
    subset = where[:: max(1, len(where) // 512)]
    if np.mean(_segment_error(rgb, clean, seed, subset) > 22**2) < 0.65:
        # A real intermediate grey band has a plateau wider than a single
        # transition. Ordinary antialiasing has no such interior.
        solid = fg & (_near(image, alt, 8) != 0)
        plateau = cv2.erode(solid.view(np.uint8), np.ones((2, 2), np.uint8))
        if cv2.countNonZero(plateau) < 0.03 * boundary.sum() or solid.sum() < 0.75 * boundary.sum():
            return None
    elif do < 2 or np.count_nonzero(outer & (_near(image, alt, 1) != 0)) < 0.2 * len(where):
        # Both AA transitions move the colour back towards the segment.
        # Use a high residual quantile, discarding codec overshoot.
        band = np.flatnonzero(fg & ~inner & (_near(image, alt, 90) != 0))
        band = band[:: max(1, len(band) // 1536)]
        error = _segment_error(rgb, clean, seed, band)
        low, high = np.percentile(error, [90, 98])
        pure = band[(error >= low) & (error <= high)]
        if len(pure):
            alt = _mode(rgb, lab, pure)
    return seed, alt


def _thin_ink(rgb, lab, ridge, strength, paper):
    """Select the most opaque samples along the dominant stroke colour."""
    indices = np.flatnonzero(ridge)
    if paper is not None:
        # A small, more saturated emphasis word must not win the high tail.
        # Coverage scales all three channels of an antialiased stroke equally.
        delta = rgb[indices].astype(np.float32) - paper
        direction = delta / np.maximum(1, np.max(abs(delta), axis=1, keepdims=True))
        typical = np.median(direction, axis=0)
        aligned = np.max(abs(direction - typical), axis=1) < 0.2
        if aligned.mean() > 0.5:
            indices = indices[aligned]
    values = strength.ravel()[indices]
    high = np.percentile(values, 99.5)
    ink = _mode(rgb, lab, indices[values >= high])
    # Subpixel hairlines sometimes never reach full opacity. Only extend
    # a steep, unsaturated tail, preserving a repeated grey endpoint.
    if (
        paper is not None
        and np.ptp(ink) < 12
        and np.ptp(paper) < 12
        and np.percentile(values, 90) < 0.65 * high
        and np.mean(values >= high) < 0.02
    ):
        ink = np.rint(ink + 0.14 * (ink.astype(float) - paper)).clip(0, 255).astype(np.uint8)
    return ink


def extract_text_style(
    original_rgb: np.ndarray,
    clean_bg_rgb: np.ndarray,
    alpha_mask: np.ndarray | None = None,
    line_boxes: Sequence[Box] | None = None,
    bg_color_rgb: Sequence[int] | np.ndarray | None = None,
) -> TextStyle:
    """Measure uint8 RGB crops. Boxes are local, with exclusive right/bottom edges.

    Supply bg_color_rgb for a solid plane to enable the readability check.
    Alpha restricts support, never scales or composites the sampled pixels.
    """
    if min(original_rgb.shape[:2]) < 2:
        return TextStyle()
    lab = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2LAB)
    changed, strength, luma = _difference(original_rgb, clean_bg_rgb, lab)
    fg, giant = _foreground(changed, alpha_mask, line_boxes)
    if fg.sum() < 10:
        return TextStyle()
    depth = cv2.distanceTransform(fg.view(np.uint8), cv2.DIST_L2, 5)
    ridge = _ridge(depth)
    depths = depth[ridge]
    rgb, lab = original_rgb.reshape(-1, 3), lab.reshape(-1, 3)
    closed = None
    peaks, peak_depth = ridge, depth
    if np.mean(depths >= 2) >= 0.15:
        # A transition between opposite polarities can pass through the exact
        # background colour. Bridge pinholes for enclosure geometry only.
        shape = cv2.morphologyEx(fg.view(np.uint8), cv2.MORPH_CLOSE, None)
        closed = cv2.distanceTransform(shape, cv2.DIST_L2, 5)
        closed[~fg] = 0
        peaks = _ridge(closed)
        peak_depth = closed
    deep = peaks & (peak_depth >= np.median(peak_depth[peaks]))
    seed = _mode(rgb, lab, np.flatnonzero(deep))
    # Repeated exact ink pixels are strong evidence against lossy chroma.
    if not giant and np.count_nonzero(fg & (_near(original_rgb, seed, 1) != 0)) < 0.04 * fg.sum():
        corrected = _subsampled_ink(original_rgb, clean_bg_rgb, fg, luma)
        if corrected is not None:
            return TextStyle(_hex(corrected))
    pair = None
    if closed is not None:
        pair = _separate(original_rgb, clean_bg_rgb, lab, fg, closed, depth, seed)
    outline = None
    if pair is not None:
        seed, outline = pair
        # Include the pure endpoint when even the winning ridge colour is
        # partially blended with the outer stroke.
        center = seed.astype(float)
        endpoint = center + 0.75 * (center - outline)
        core = cv2.inRange(
            original_rgb, np.minimum(center - 38, endpoint), np.maximum(center + 38, endpoint)
        )
        core = fg & (core != 0)
        depth = cv2.distanceTransform(core.view(np.uint8), cv2.DIST_L2, 5)
        ridge = _ridge(depth)
    elif giant:
        return TextStyle()
    if depth.max() >= 2 and np.mean(depth[ridge] >= 2) >= 0.3:
        ink = _mode(rgb, lab, np.flatnonzero(depth >= 1.5))
    else:
        if outline is not None:
            strength = cv2.absdiff(original_rgb, tuple(map(int, outline))).max(axis=2)
        # At one-pixel stems the coverage maximum may be one sample to
        # either side of the geometric ridge, particularly at intersections.
        ridge |= (depth > 0) & (strength == cv2.dilate(strength, None))
        ink = _thin_ink(rgb, lab, ridge, strength, bg_color_rgb if outline is None else None)
    if outline is not None:
        return TextStyle(_hex(ink), _hex(outline))
    if bg_color_rgb is not None:
        a, b = sorted((_luminance(ink), _luminance(bg_color_rgb)))
        weak_tint = np.max(abs(ink.astype(float) - bg_color_rgb)) < 48
        if (b + 0.05) < 1.6 * (a + 0.05) and (weak_tint or np.ptp(ink) < 36):
            return TextStyle()
    return TextStyle(_hex(ink))
