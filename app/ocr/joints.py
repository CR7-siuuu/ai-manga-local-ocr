"""Find a seam through aligned lobes or through narrowly spaced upright text."""

import cv2
import numpy as np

from app.ocr.balloon_rank import Candidate, _bounds, _transpose
from app.ocr.joint_weights import BIAS, WEIGHTS


def _peak(profile, hull, margin):
    # A tail or a single notched pixel is not a waist. Average over a
    # small physical interval, excluding the tapered ends of the outline.
    gap = profile - hull
    radius = max(1, len(gap) // 170)
    smooth = np.convolve(gap, np.ones(2 * radius + 1) / (2 * radius + 1), "same")
    i = int(smooth[margin:-margin].argmax()) + margin
    return i, float(smooth[i])


def _option(mask, hull, ink, axis):
    h, w = mask.shape
    top, bottom = mask.argmax(0), mask[::-1].argmax(0)
    left, a = _peak(top, hull.argmax(0), w // 8)
    right, b = _peak(bottom, hull[::-1].argmax(0), w // 8)
    if min(a, b) < max(1.4, h * 0.014):
        return None
    # For a stack the two inward peaks almost coincide. For a step they
    # bracket the passage between the two lobes.
    mid = (left + right + 1) // 2
    if not 0.20 * w <= mid <= 0.80 * w:
        return None
    counts = ink.sum(axis=0)
    peak = int(counts.max())
    if peak < 2:
        return None
    # Prefer the nearest blank gutter. In a compressed scan the antialiased
    # edges of adjacent columns can meet. Penalize actual cut strokes more
    # heavily than a small displacement from the geometric centre.
    reach = max(3, round(0.13 * w))
    cuts = np.arange(mid - reach, mid + reach + 1)
    # Projection overlap alone over-penalizes staggered lines: the two
    # glyphs can occupy adjacent columns without sharing a single row.
    crossing = np.count_nonzero(ink[:, cuts] & ink[:, cuts - 1], axis=0) / peak
    extent = np.minimum(counts[cuts], counts[cuts - 1]) / peak
    # Move to the widest nearby word break rather than an internal gap
    # at a radical or punctuation. The notch predicts the search centre.
    distance = np.abs(cuts - mid) / reach
    # Use the middle of a blank interval. In a stack the symmetrical
    # boundary is often a few pixels from the actual end of the text.
    locations = np.flatnonzero(counts)
    at = np.searchsorted(locations, cuts)
    lo = locations[np.maximum(0, at - 1)] + 1
    hi = locations[np.minimum(at, len(locations) - 1)]
    blank = np.maximum(0, np.minimum(cuts - lo, hi - cuts))
    cost = (
        distance
        + 1.65 * crossing
        + 0.6 * extent
        - np.minimum(0.85, blank * (3.2 if axis else 1.2) / reach)
    )
    index = int(cost.argmin())
    cut = int(cuts[index])
    pixels = np.ascontiguousarray(ink, dtype=np.uint8)
    strong_step = (
        axis == 0
        and min(a, b) > 0.075 * h
        and min(a, b) > 0.65 * max(a, b)
        and 0.14 * w < abs(left - right) < 0.55 * w
    )
    if strong_step and crossing[index] > 0.08:
        # A dense projection can have its deepest valley inside a glyph.
        # Restrict the search to the vicinity of the opposing shoulders.
        index = int((cost + 3 * distance).argmin())
        cut = int(cuts[index])
    if crossing[index] > 0.4:
        return None
    first, second = _bounds(pixels, 0, cut), _bounds(pixels, cut, w)
    if strong_step and first.x2 == second.x1:
        # Ignore overhanging stroke tips when estimating top and bottom.
        # The full stroke map remains intact for erasure.
        radius = max(1, round(w * 0.023))
        inner_a = _bounds(pixels, 0, cut - radius)
        inner_b = _bounds(pixels, cut + radius, w)
        if min(inner_a.w, inner_b.w) >= 0.08 * w:
            first = first._replace(
                y1=max(first.y1, inner_a.y1 - 1), y2=min(first.y2, inner_a.y2 + 1)
            )
            second = second._replace(
                y1=max(second.y1, inner_b.y1 - 1), y2=min(second.y2, inner_b.y2 + 1)
            )
    if (
        min(first.w, second.w) < (0.11 if axis else 0.04) * w
        or min(first.h, second.h) < (0.05 if axis else 0.15) * h
    ):
        return None
    masses = (int(counts[:cut].sum()), int(counts[cut:].sum()))
    if min(masses) < max(14, sum(masses) * 0.085):
        return None

    # Text near a shoulder must follow its direction. Use fractional ink
    # positions, not a single stray pixel at the end of a column.
    def center(box):
        distribution = box.crop(pixels).sum(axis=1)
        return box.y1 + np.average(np.arange(box.h), weights=distribution)

    offset = (center(first) - center(second)) * (1 if left <= right else -1) / h
    neck = (top + bottom) / h
    radius = max(1, w // 32)
    narrow = neck[mid - radius : mid + radius + 1].max()
    compression = narrow - max(neck[:mid].min(), neck[mid:].min())
    # Equal-axis columns need a genuine, bilateral pinch. A plain gutter
    # in a convex oval, even with unequal text lengths, is never enough.
    features = (
        float(axis),
        min(a, b) / h,
        max(a, b) / h,
        abs(left - right) / w,
        compression,
        offset,
        abs(offset),
        min(first.w, second.w) / w,
        min(first.h, second.h) / h,
        abs(mid - cut) / w,
        crossing[index] if not strong_step else min(0.025, crossing[index]),
        (second.x1 - first.x2) / w,
        min(masses) / sum(masses),
        min(left, right, w - 1 - left, w - 1 - right) / w,
        # The two edges of an upright, pinched balloon move together.
        min(a, b) / (max(a, b) + 1) * max(0, 1 - abs(left - right) / (0.18 * w)),
        max(0, offset) * min(a, b) / h,
        # Similar depth changes on opposite sides, close to the middle,
        # distinguish two offset lobes from a tail on just one side.
        min(a, b) / max(a, b) * (1 - 2 * abs(mid / w - 0.5)),
        # A horizontal gap through two columns is not necessarily a break.
        # Look for matching indentations above and below the ink as well.
        (first.y1 - second.y1) * (1 if left <= right else -1) / h,
        (first.y2 - second.y2) * (1 if left <= right else -1) / h,
        min(first.w, second.w) / max(first.w, second.w),
    )
    if axis:
        first, second = _transpose(first), _transpose(second)
    return Candidate(axis, cut, first, second, features)


def options(paper, ink):
    h, w = paper.shape
    if min(h, w) < 20 or max(h, w) > 1050:
        return
    mask = np.ascontiguousarray(paper, dtype=np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    cover = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1)
    for axis in (0, 1):
        args = (mask.T, cover.T, ink.T) if axis else (mask, cover, ink)
        option = _option(*args, axis)
        if option:
            yield option


def aligned_gap(paper, ink, boundary=None):
    """Resolve a shallow constriction with a matching large inter-line gap.

    This is restricted to a single narrow column. A lone tail, indentation
    on only one side or a long gap on flat paper must not split a reply.
    """
    h, w = ink.shape
    if h < 1.9 * w or w < 24:
        return None
    used = np.flatnonzero(ink.any(axis=1))
    if len(used) < 16:
        return None
    full = _bounds(ink.astype(np.uint8), 0, w)
    if full.w > 0.43 * w or full.h < 0.5 * h:
        return None
    x1 = paper.argmax(1)
    x2 = paper[:, ::-1].argmax(1)
    gaps = np.diff(used)
    for i in gaps.argsort()[::-1][:3]:
        if gaps[i] < max(6, 0.66 * full.w):
            continue
        cut = (int(used[i]) + int(used[i + 1]) + 1) // 2
        if not 0.28 * h < cut < 0.72 * h:
            continue
        # Both sides must move inward at the gap, or both expand together
        # at the shoulder between two differently sized lobes.
        nearby, outer = max(2, h // 14), h // 6

        def notch(edge, cut=cut, nearby=nearby, outer=outer):
            a = np.median(edge[cut - outer : cut - nearby])
            b = np.median(edge[cut + nearby : cut + outer])
            peak = max(edge[cut - nearby : cut + nearby])
            return peak - max(a, b), a - b

        (left, dl), (right, dr) = notch(x1), notch(x2)
        pinched = min(left, right) >= max(2, 0.01 * w) and gaps[i] > full.w
        shoulder = dl * dr > 0 and min(abs(dl), abs(dr)) >= max(4, 0.05 * w)
        # Near-rectangular lobes may only have a hairline indentation.
        # In that case an independent detector break must agree as well.
        confirmed = (
            boundary is not None
            and min(left, right) >= 1
            and left + right >= 3
            and gaps[i] > 1.2 * full.w
            and used[i] <= boundary <= used[i + 1]
        )
        if not (pinched or shoulder or confirmed):
            continue
        first = _bounds(ink[:cut].astype(np.uint8), 0, w)
        second = _bounds(ink[cut:].astype(np.uint8), 0, w)
        if min(first.h, second.h) < max(0.15 * h, 1.6 * full.w):
            continue
        return Candidate(1, cut, first, second._replace(y1=second.y1 + cut, y2=second.y2 + cut), ())
    return None


def select(paper, ink, bias=BIAS, weights=WEIGHTS, *, column_centers=()):
    winner = None
    maximum = 0.8
    supported = None
    for c in options(paper, ink):
        score = bias + sum(a * b for a, b in zip(c.features, weights, strict=True))
        if score >= maximum:
            winner, maximum = c, score
        elif not c.axis and c.first.x2 < c.second.x1 and score >= -1.5 and len(column_centers) >= 2:
            # A single column per lobe offers little ink to the ranker.
            # Require independent OCR centres on both sides of the gutter,
            # a shift at BOTH ends of the ink and opposing shoulders.
            height = paper.shape[0]
            offset = c.first.y1 - c.second.y1
            end = c.first.y2 - c.second.y2
            if (
                offset * end > 0
                and min(abs(offset), abs(end)) > 0.10 * height
                and c.features[1] > 0.07
                and min(column_centers) < c.first.x2
                and max(column_centers) > c.second.x1
            ):
                supported = c
    return winner or supported
