"""Train a second, lightweight seam scorer on opposing contour indentations."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from app.ocr.joints import options, select
from benchmarks.balloons.train import VARIANTS, correct, fit_linear, panels, variant

OUTPUT = Path(__file__).resolve().parents[2] / "app/ocr/joint_weights.py"


def _oval(mask, x, y, a, b, exponent):
    # Superellipses include both curved and nearly rectangular lobes.
    yy, xx = np.ogrid[-b : b + 1, -a : a + 1]
    region = (np.abs(xx / a) ** exponent + np.abs(yy / b) ** exponent) <= 1
    mask[y - b : y + b + 1, x - a : x + a + 1] |= region.astype(np.uint8)


def rpad(rng):
    return int(rng.integers(0, 3))


def _column(ink, x, y, n, pitch, glyph, rng):
    for i in range(n):
        top = y + i * pitch
        size = int(rng.integers(4, max(6, pitch - 1)))
        # Independent side bearings let strokes touch without drawing a
        # vertical rule through every row of a column.
        left = x + rpad(rng)
        right = x + glyph - 1 - rpad(rng)
        cv2.rectangle(ink, (left, top), (right, top + size), 1, 1)
        for _ in range(3):
            dx = int(rng.integers(1, glyph - 1))
            cv2.line(ink, (x + dx, top), (x + dx, top + size), 1, 1)


def silhouettes(part="train", count=180):
    """Produce new independent shapes, not crops of a shared training sheet."""
    rng = np.random.default_rng(6697 if part == "train" else 9217)
    powers = [2.0, 3.5, 6.0] if part == "train" else [2.35, 4.7]
    r = lambda low, high: int(rng.integers(low, high))
    for kind in ("stack", "step", "single", "tails"):
        for _ in range(count):
            mask = np.zeros((400, 280), np.uint8)
            ink = np.zeros_like(mask)
            exp = float(rng.choice(powers))
            if kind == "stack":
                # Same-axis and offset pairs, close text and one or two columns.
                offset = r(-20, 21) if r(0, 3) else 0
                dy, ry = r(67, 88), r(90, 110)
                for sign in (-1, 1):
                    x = 140 + sign * offset
                    _oval(mask, x, 200 + sign * dy, r(48, 74), ry, exp)
                    n, pitch = r(4, 9), r(14, 19)
                    gap = r(0, 14)
                    start = 200 + gap if sign > 0 else 200 - gap - n * pitch
                    for delta in [-10, 10] if r(0, 2) else [0]:
                        _column(ink, x + delta - 7, start, n, pitch, r(11, 19), rng)
                label = (1, 200)
            elif kind == "step":
                dx, dy = r(28, 46), r(22, 80)
                for sign in (-1, 1):
                    cy = 200 - sign * dy
                    _oval(mask, 140 + sign * dx, cy, r(55, 74), r(96, 116), exp)
                    gap, size = (0 if r(0, 2) else r(1, 4)), r(10, 20)
                    for j in range(r(1, 4)):
                        start = 140 + sign * (gap + j * (size + 4)) - (size if sign < 0 else 0)
                        n, pitch = r(4, 8), r(15, 21)
                        _column(ink, start, cy - n * pitch // 2 + r(-7, 8), n, pitch, size, rng)
                label = (0, 140)
            else:
                _oval(mask, 140, 200, r(66, 103), r(130, 185), exp)
                # Include pointed tails, serrated outlines, uneven baselines
                # and two separated text runs inside a single enclosure.
                if kind == "tails":
                    for sign in (-1, 1):
                        cy = r(74, 324)
                        tip = np.array(
                            [(140, cy - 27), (140 + sign * r(91, 135), cy), (140, cy + 30)]
                        )
                        cv2.fillConvexPoly(mask, tip, 1)
                for x in (104, 131, 158):
                    _column(ink, x, r(103, 159), r(6, 10), r(14, 20), 15, rng)
                if r(0, 2):
                    ink[191:209] = 0
                label = None
            if part == "train" and kind == "step" and r(0, 2):
                # The detector sees antialiased edges. Include closely
                # typeset columns with contact at the annotated boundary.
                ink = cv2.dilate(ink, np.ones((1, 3), np.uint8))
            # Ignore impossible layouts where text is outside the balloon.
            if (ink & (mask == 0)).sum() > 0.018 * ink.sum():
                continue
            x, y, w, h = cv2.boundingRect(mask)
            if label:
                axis, cut = label
                label = axis, cut - (y if axis else x)
            yield kind, mask[y : y + h, x : x + w], (ink[y : y + h, x : x + w] != 0), label


def samples(part):
    yield from silhouettes(part, 180 if part == "train" else 60)
    for name, image, label in panels(part):
        for transform in VARIANTS if part == "train" else VARIANTS[:1]:
            sample = variant(image, label, *transform)
            if sample is not None:
                paper, ink, _, truth = sample
                yield "sheet", paper, ink, truth


def fit():
    features, targets, weights = [], [], []
    for kind, paper, ink, truth in samples("train"):
        candidates = list(options(paper, ink))
        for c in candidates:
            features.append(c.features)
            targets.append(correct(ink, truth, c.axis, c.cut))
            weights.append((1.0 if kind != "sheet" else 0.5) / len(candidates))
    return fit_linear(features, targets, weights)


def evaluate(part, bias, weights):
    scores = {}
    for kind, paper, ink, truth in samples(part):
        choice = select(paper, ink, bias, weights)
        ok = correct(ink, truth, choice.axis, choice.cut) if choice else truth is None
        row = scores.setdefault(kind, [0, 0, 0])
        row[0] += int(ok)
        row[1] += int(choice is not None and not ok)
        row[2] += 1
    print(part, "correct / wrong split / total", scores)
    return scores


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--write", action="store_true")
    args.add_argument("--test", action="store_true")
    flags = args.parse_args()
    bias, weights = fit()
    if flags.write:
        values = "".join(f"    {v},\n" for v in weights)
        OUTPUT.write_text(
            '"""Generated by python -m benchmarks.balloons.train_joints --write."""\n\n'
            f"BIAS = {bias}\nWEIGHTS = (\n{values})\n",
            encoding="utf8",
            newline="\n",
        )
    evaluate("train", bias, weights)
    if flags.test:
        evaluate("test", bias, weights)


if __name__ == "__main__":
    main()
