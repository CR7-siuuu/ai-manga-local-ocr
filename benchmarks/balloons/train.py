"""Train a small regularized linear classifier from manually annotated dialogue gaps."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.ocr.balloon_rank import candidates, predict
from app.ocr.balloons import _paper, _split
from app.ocr.detector import Box

ROOT = Path(__file__).resolve().parent
PARAMS = ROOT.parents[1] / "app/ocr/balloon_weights.py"
# Fixed transforms of a frame always stay on the same side of the split.
VARIANTS = (
    (1, 1, 0),
    (0.55, 0.55, 0),
    (0.75, 0.75, 77),
    (1.2, 1.2, 86),
    (0.76, 1, 0),
    (1, 0.82, 0),
    (0.42, 0.42, 82),
    (0.95, 1.15, 70),
)


def panels(part):
    labels = json.loads((ROOT / "labels.json").read_text(encoding="utf8"))
    nx, ny = labels["grid"]
    for sheet, cuts in labels[part].items():
        image = cv2.imread(str(ROOT / "sheets" / f"{sheet}.png"))
        if image is None or len(cuts) != nx * ny:
            raise ValueError(sheet)
        h, w = image.shape[0] // ny, image.shape[1] // nx
        for i, cut in enumerate(cuts):
            x, y = (i % nx) * w, (i // nx) * h
            yield f"{sheet}/{i + 1}", image[y : y + h, x : x + w], cut


def variant(image, label, scale_x, scale_y, quality):
    sample = cv2.resize(image, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_AREA)
    if quality:
        encoded = cv2.imencode(".jpg", sample, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
        sample = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    h, w = sample.shape[:2]
    # Fixed window, independent of the label: test segmentation without an OCR model.
    result = _paper(sample[:, :, ::-1], Box(w // 4, h // 4, 3 * w // 4, 3 * h // 4))
    if result is None:
        return None
    paper, ink, x, y, coverage = result
    truth = None
    if label:
        axis = int(label[0] == "y")
        cut = round(int(label[1:]) * (scale_x, scale_y)[axis]) - (x, y)[axis]
        truth = (axis, cut)
    return paper, ink, coverage, truth


def correct(ink, truth, axis, cut):
    """Compare assignments of ink, not the exact coordinate in a white gap."""
    if not truth:
        return False
    y, x = np.nonzero(ink)
    expected = (x, y)[truth[0]] < truth[1]
    proposed = (x, y)[axis] < cut
    miss = np.mean(expected != proposed)
    return min(miss, 1 - miss) < 0.01


def fit():
    features, targets, weights = [], [], []
    for name, image, label in panels("train"):
        for transform in VARIANTS:
            sample = variant(image, label, *transform)
            if not sample:
                continue
            paper, ink, _, truth = sample
            options = list(candidates(paper, ink))
            for c in options:
                features.append(c.features)
                targets.append(correct(ink, truth, c.axis, c.cut))
                weights.append(1 / len(options))
    return fit_linear(features, targets, weights)


def fit_linear(features, targets, weights):
    x, y, wt = np.array(features), np.array(targets, float), np.array(weights)
    for target in (0, 1):
        wt[y == target] *= len(wt) * 0.5 / wt[y == target].sum()
    # Ridge logistic regression with an unpenalized intercept. Store the
    # coefficients in original feature units so serving needs one dot product.
    mean, scale = x.mean(0), x.std(0).clip(0.03)
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    beta = np.zeros(design.shape[1])
    penalty = np.eye(len(beta)) * 2
    penalty[0, 0] = 0
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(design @ beta, -40, 40)))
        gradient = design.T @ (wt * (p - y)) + penalty @ beta
        hessian = (design.T * (wt * p * (1 - p))) @ design + penalty
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-9:
            break
    coefs = beta[1:] / scale
    bias = beta[0] - coefs @ mean
    print("Training candidates", len(y), "positive", int(y.sum()), "negative", int((1 - y).sum()))
    return round(float(bias), 8), tuple(round(float(v), 8) for v in coefs)


def report(part, bias, coefs):
    baseline = fitted = total = 0
    for name, image, label in panels(part):
        total += 1
        sample = variant(image, label, *VARIANTS[0])
        if not sample:
            print(name, "paper missing")
            continue
        paper, ink, coverage, truth = sample
        old = _split(paper, ink, coverage < 0.55)
        was = correct(ink, truth, 0, old[0][2]) if old else truth is None
        choice = predict(paper, ink, bias, coefs)
        ok = correct(ink, truth, choice.axis, choice.cut) if choice else was
        print(name, label, "baseline", bool(was), "model with fallback", bool(ok))
        baseline += int(was)
        fitted += int(ok)
    print(part, "baseline", baseline, "model with fallback", fitted, "total", total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    bias, coefs = fit()
    if args.write:
        rows = "".join(f"    {value},\n" for value in coefs)
        PARAMS.write_text(
            '"""Generated by python -m benchmarks.balloons.train --write."""\n\n'
            f"BIAS = {bias}\nWEIGHTS = (\n{rows})\n",
            encoding="utf8",
            newline="\n",
        )
    print(bias, coefs)
    report("train", bias, coefs)
    if args.test:
        report("test", bias, coefs)


if __name__ == "__main__":
    main()
