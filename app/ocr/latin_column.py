"""Read upright hand-drawn English capitals with the existing local readers."""

import re

import cv2
import numpy as np


def _display_glyphs(rgb, box, wide=False, *, cutoff=0):
    """Recover separate, sometimes overlapping, upright Latin capitals."""
    if not (10 <= box.w <= 240 and 1.45 * box.w <= box.h <= 13 * box.w and box.w * box.h < 135000):
        return []
    pad = min(14, max(4, round(0.21 * box.w)))
    if wide:
        pad = min(22, max(7, round(0.55 * box.w)))
    window = box.pad(pad, rgb.shape[1], rgb.shape[0])
    gray = cv2.cvtColor(window.crop(rgb), cv2.COLOR_RGB2GRAY)
    if np.median(gray) < 110:
        gray = 255 - gray
    height, width = gray.shape
    if np.ptp(gray) < 100:
        return []
    mode = cv2.THRESH_BINARY_INV if cutoff else cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    _, ink = cv2.threshold(gray, cutoff, 1, mode)
    # Use external contours: an outlined R contains small islands that
    # must not become independent letters in the horizontal reading.
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hits = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        mid = (x + w * 0.5) / width
        if not 0.21 < mid < 0.79 or h < max(3, 0.11 * box.w) or h > 0.70 * box.h:
            continue
        roi = np.zeros((h, w), np.uint8)
        cv2.drawContours(roi, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
        if roi.sum() < max(5, 0.009 * box.w * box.w) or roi.mean() < 0.125:
            continue
        if (x == 0 or x + w == width or y == 0 or y + h == height) and (
            roi.mean() < 0.19 or w > 1.1 * box.w or h > 1.1 * box.w
        ):
            continue
        pixels = gray[y : y + h, x : x + w]
        hits.append((y, h, np.where(roi, pixels, 255)))
    if not 2 <= len(hits) <= 15:
        return []
    hits.sort(key=lambda t: t[0] + t[1] / 2)
    unit = np.percentile([h for _, h, _ in hits], 40)
    if unit < 3:
        return []
    letters = []
    for i, (_, h, crop) in enumerate(hits):
        count = round(h / unit)
        if (
            h < max(1.56 * unit, 1.08 * crop.shape[1])
            or not 2 <= count <= 4
            or (i == 0 and h < 1.95 * unit)
        ):
            letters.append(crop)
            continue
        cost = np.mean(crop < 140, axis=1)
        cuts = []
        for step in range(1, count):
            center = round(h * step / count)
            r = max(1, round(0.18 * h / count))
            band = np.arange(center - r, center + r + 1)
            best = band[np.argmin(cost[band] + 0.07 * np.abs(band - center) / r)]
            if cost[best] > 0.5:
                cuts = []
                break
            cuts.append(best)
        letters.extend(np.split(crop, cuts))
    return letters


def _display_row(letters, narrow=False):
    cells = []
    for crop in letters:
        y, x = np.nonzero(crop < 135)
        if not len(y):
            continue
        glyph = crop[y.min() : y.max() + 1, x.min() : x.max() + 1]
        h, w = glyph.shape
        scale = 0.63 if narrow else 0.87
        width = max(9, min(44, round(w / h * 36 * scale)))
        tile = cv2.resize(glyph, (width, 36), interpolation=cv2.INTER_CUBIC)
        cells.append(cv2.copyMakeBorder(tile, 4, 4, 2, 2, cv2.BORDER_CONSTANT, value=255))
    if len(cells) < 3:
        return None
    return cv2.cvtColor(np.hstack(cells), cv2.COLOR_GRAY2RGB)


def _key(text):
    return "".join(c for c in text.lower() if c.isascii() and c.isalnum())


def sound(word):
    # Never strip a sound out of a sentence. A vertical re-read is the
    # independent visual evidence required for these shorter action words.
    return word in {
        "scrub",
        "knock",
        "rattle",
        "ratle",
        "chomp",
        "tap",
        "click",
        "clack",
        "throb",
        "thump",
        "bumble",
        "gulp",
        "slurp",
        "whack",
        "flick",
        "snap",
        "stomp",
        "crash",
        "squeak",
        "clank",
        "clink",
        "bang",
        "smack",
        "chirp",
        "creak",
        "bump",
        "swish",
        "buzz",
        "drip",
        "clap",
        "ding",
        "rustle",
    } or bool(re.fullmatch(r"br{2,}(?:[li1][n34]?[gq4]?|ing)?|[s5]h?l[a-z]?u{2,}r+p", word))


def reread(rgb, bubble, text, score, read):
    """Keep ordinary words only with high confidence and matching character count."""
    if score >= 0.85 or len(bubble.lines) != 1 or len(text) > 17:
        return None
    best = None
    # Faint joins often fuse two letters in a small column. Retry with
    # only the darker stroke cores, never a second full-page detection.
    attempts = [(False, 0), (True, 0)]
    if bubble.box.w < 52 and score < 0.75:
        attempts += [(False, 88), (True, 60)]
    for wide, cutoff in attempts:
        letters = _display_glyphs(rgb, bubble.box, wide=wide, cutoff=cutoff)
        if not 3 <= len(letters) <= 14:
            continue
        for narrow in (False,) if cutoff else (False, True):
            row = _display_row(letters, narrow=narrow)
            if row is None:
                break
            for model in ("latin",) if cutoff else ("latin", "en"):
                value, confidence = read(row, model)
                key = _key(value)
                if confidence >= 0.68 and sound(key) and abs(len(key) - len(letters)) <= 2:
                    return value, confidence, True
                if (
                    not wide
                    and not cutoff
                    and confidence >= max(0.94, score + 0.12)
                    and len(key) == len(letters)
                    and value.isascii()
                    and value.isalpha()
                    and (best is None or confidence > best[1])
                ):
                    best = (value, confidence, False)
        if best:
            break
    if best is None and bubble.box.w < 28 and score < 0.60:
        # The last letter can extend below a very small detector box.
        # Only accept a recognized effect from this more generous crop.
        b = bubble.box
        extended = b._replace(y2=min(len(rgb), b.y2 + round(0.65 * b.w)))
        glyphs = _display_glyphs(rgb, extended, wide=True)
        if 3 <= len(glyphs) <= 10:
            cells = [
                cv2.resize(np.uint8(glyph > 175) * 255, (22, 36), interpolation=cv2.INTER_CUBIC)
                for glyph in glyphs
            ]
            row = np.hstack([np.pad(c, ((4, 4), (2, 2)), constant_values=255) for c in cells])
            value, confidence = read(cv2.cvtColor(row, cv2.COLOR_GRAY2RGB), "latin")
            if confidence >= 0.82 and sound(_key(value)) and len(_key(value)) == len(glyphs):
                return value, confidence, True
    return best
