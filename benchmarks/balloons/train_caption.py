"""Train a small pixel mask from procedurally typeset captions. No model download.

Run python -m benchmarks.balloons.train_caption from the repository root.
No pages, fonts, language labels or character strings from the evaluation sets
are needed. Each generated strip has its own source and anti-aliased alpha.
"""

import cv2
import numpy as np

from app.ocr.caption_ink import _features


def strip(rng, idx):
    h, w = 60, 222
    y, x = np.mgrid[:h, :w]
    mid = rng.uniform(30, 225)
    ramp = mid + np.outer(np.linspace(-1, 1, h), np.ones(w)) * rng.uniform(-30, 30)
    ramp += (x / w - 0.5) * rng.uniform(-55, 55)
    field = (ramp[:, :, None] + rng.uniform(-52, 52, 3)).clip(0, 255)
    clean = field.copy()
    if idx % 4 == 0:
        px, py = rng.integers(4, 10, 2)
        dots = (x % px <= 1) & (y % py <= 1)
        clean[dots] += rng.uniform(-70, -20)
    if idx % 3:
        lines = np.zeros((h, w), np.uint8)
        for _ in range(rng.integers(1, 7)):
            p = tuple(rng.integers((0, 0), (w, h)))
            r = tuple(rng.integers((0, 0), (w, h)))
            cv2.line(lines, p, r, 255, int(rng.integers(1, 4)), cv2.LINE_AA)
        clean -= lines[:, :, None] / 255 * rng.uniform(20, 114)
    noise = rng.normal(0, rng.uniform(0.1, 13), (h, w, 1))
    clean = (clean + noise).clip(0, 255).astype(np.uint8)
    label = "".join(rng.choice(list("ABCDEFGHJKMPSTUVWXYZ123459?!"), size=7))
    face = int(rng.integers(0, 7))
    width = int(rng.integers(1, 4))
    size = min(1.55, 190 / cv2.getTextSize(label, face, 1, width)[0][0])
    place = (int(rng.integers(6, 18)), int(rng.integers(39, 51)))
    stroke = [0, 0, 1, 2, 3][idx % 5]
    fg = np.full(3, rng.integers(0, 30))
    if (mid < 130) != (stroke and idx % 2 == 1):
        fg = 255 - fg
    if idx % 7 == 0:
        fg = rng.integers(0, 256, 3)
    outline = np.full(3, 248 if fg.mean() < 125 else 12)
    img = clean.copy()
    cover = np.zeros((h, w), np.uint8)
    for color, pen in [(outline, width + 2 * stroke), (fg, width)]:
        if pen == width and color is outline:
            continue
        alpha = cv2.putText(np.zeros_like(cover), label, place, face, size, 255, pen, cv2.LINE_AA)
        cover = cv2.max(cover, alpha)
        a = alpha[:, :, None] / 255
        img = np.rint(img * (1 - a) + a * color).astype(np.uint8)
    if idx % 3 == 1:
        enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(74, 97))])[1]
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    field = (field + rng.uniform(-9, 9, 3)).clip(0, 255).astype(np.uint8)
    return img, field, clean, cover


def examples(seed, count):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for n in range(count):
        rgb, field, clean, alpha = strip(rng, n)
        delta = cv2.absdiff(rgb, clean).max(axis=2)
        usable = ((alpha >= 70) & (delta >= 30)) | (alpha <= 6)
        j = rng.choice(np.flatnonzero(usable), size=256, replace=False)
        xs.append(
            np.column_stack([np.ones(len(j)), *[v.ravel()[j] for v in _features(rgb, field)]])
        )
        ys.append((alpha.ravel()[j] >= 70).astype(float))
    return np.concatenate(xs), np.concatenate(ys)


def fit(x, y):
    # Newton method with ridge regularization. Balanced for low-contrast text.
    w = np.zeros(x.shape[1])
    penalty = np.eye(len(w)) * 18
    sample = np.where(y, 1.8, 1)
    for _ in range(20):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -35, 35)))
        grad = x.T @ (sample * (p - y)) + penalty @ w
        hess = x.T @ ((sample * p * (1 - p))[:, None] * x) + penalty
        delta = np.linalg.solve(hess, grad)
        w -= delta
        if max(abs(delta)) < 1.0e-7:
            break
    return np.round(w, 5)


def main():
    model = fit(*examples(8214, 1200))
    print("Coefficients", tuple(model.tolist()))
    x, y = examples(241633, 300)
    for threshold in (0, 0.45, 1, 2):
        mask = x @ model > threshold
        print(
            f"threshold {threshold:g} precision {y[mask].mean():.4f} recall {mask[y == 1].mean():.4f}"
        )


if __name__ == "__main__":
    main()
