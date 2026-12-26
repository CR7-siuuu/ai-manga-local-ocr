"""Shared geometric features for training and scoring vertical dialogue splits."""

from typing import NamedTuple

import cv2
import numpy as np

from app.ocr.balloon_weights import BIAS, WEIGHTS
from app.ocr.detector import Box


class Candidate(NamedTuple):
    # Work in the original coordinates even when evaluating a horizontal gap.
    axis: int  # 0 = left/right, 1 = top/bottom
    cut: int
    first: Box
    second: Box
    features: tuple[float, ...]


def _bounds(bitmap, start, end):
    x, y, w, h = cv2.boundingRect(bitmap[:, start:end])
    return Box(start + x, y, start + x + w, y + h)


def _edge(edge, low, high, h):
    # Compare the paper above the lower passage with the opposite lobe.
    a = low.x1 if low.x1 < high.x1 else low.x2 - 1
    b = (high.x1 + high.x2) // 2
    lo, hi = sorted((a, b))
    line = np.linspace(edge[lo], edge[hi], hi - lo + 1)
    return (edge[a] - edge[b]) / h, (edge[lo : hi + 1] - line).max() / h


def _features(top, bottom, left, right, w, h):
    low, high = (left, right) if left.y1 + left.y2 > right.y1 + right.y2 else (right, left)
    starts = (low.y1 - high.y1) / h
    ends = (low.y2 - high.y2) / h
    a, b = _edge(top, low, high, h)
    c, d = _edge(bottom, high, low, h)
    return (
        min(starts, ends),
        (starts + ends) / 2,
        min(a, c),
        (a + c) / 2,
        min(b, d),
        max(b, d),
        min(left.w, right.w) / w,
        (right.x1 - left.x2) / w,
        min(left.h, right.h) / h,
    )


def _transpose(box):
    return Box(box.y1, box.x1, box.y2, box.x2)


def candidates(paper, ink):
    """Enumerate clear gutters between passages, including vertically stacked ones."""
    for axis in (0, 1):
        mask = paper.T if axis else paper
        pixels = np.ascontiguousarray(ink.T if axis else ink, dtype=np.uint8)
        h, w = pixels.shape
        cols = np.flatnonzero(pixels.any(axis=0))
        gaps = np.flatnonzero(np.diff(cols) > max(3, w * 0.02))
        if not len(gaps) or len(gaps) > 24:
            continue
        top, bottom = mask.argmax(0), mask[::-1].argmax(0)
        for i in gaps:
            cut = int(cols[i] + cols[i + 1] + 1) // 2
            left = _bounds(pixels, 0, cut)
            right = _bounds(pixels, cut, w)
            if min(left.w, right.w) < w * 0.06 or min(left.h, right.h) < h * 0.12:
                continue
            features = _features(top, bottom, left, right, w, h)
            a, b = (_transpose(left), _transpose(right)) if axis else (left, right)
            yield Candidate(axis, cut, a, b, features)


def predict(paper, ink, bias=BIAS, weights=WEIGHTS):
    """Return a supported split, or abstain and leave the geometry rules in charge."""
    best = None
    limit = 2.0  # conservative logit threshold, not a calibrated probability
    for option in candidates(paper, ink):
        # Both ends of the text must shift in the same direction. Do not
        # split a convex oval just because its columns are far apart.
        offset, _, shoulder, _, _, notch, *_ = option.features
        if offset < 0.04 or shoulder < 0.055 or notch < 0.04:
            continue
        score = bias + sum(w * f for w, f in zip(weights, option.features, strict=True))
        if score >= limit:
            best, limit = option, score
    return best
