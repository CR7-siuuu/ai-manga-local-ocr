"""manga-ocr ViT encoder and greedy, cache-free BERT decoder."""

import json
import re
import unicodedata
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.ocr import small_text
from app.ocr.detector import Box
from app.ocr.runtime import Session

_FULLWIDTH = str.maketrans({c: c + 0xFEE0 for c in range(33, 127)})


def postprocess(text: str) -> str:
    text = "".join(text.split()).replace("…", "...")
    text = re.sub(r"[・.]{2,}", lambda m: "." * len(m[0]), text)
    text = re.sub(r"[｡-ﾟ]+", lambda m: unicodedata.normalize("NFKC", m[0]), text)
    return text.translate(_FULLWIDTH)


def preprocess(rgb: np.ndarray) -> np.ndarray:
    image = Image.fromarray(rgb).convert("L").convert("RGB")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    data = (np.asarray(image, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(data.transpose(2, 0, 1)[None])


def _faint_ink(rgb, field, delta):
    """Isolate thin strokes of one polarity over a much stronger highlight."""
    sample = delta[:: max(1, len(delta) // 64), :: max(1, delta.shape[1] // 64)]
    if np.percentile(sample, 97) >= 108:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    paper = cv2.cvtColor(field, cv2.COLOR_RGB2GRAY)
    active = delta > 24
    signs = gray[active].astype(np.int16) - paper[active]
    # Keylined text or a change of ink colour needs both polarities.
    if max(np.mean(signs > 5), np.mean(signs < -5)) < 2 / 3:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    stroke = light if np.median(signs) > 0 else dark
    peak = cv2.dilate(cv2.max(light, dark), np.ones((21, 11), np.uint8))
    scale = peak.astype(np.float32).clip(18, 100) * 0.85
    ink = (stroke.astype(np.float32) - 2) / scale
    return cv2.cvtColor((255 * (1 - ink.clip(0, 1))).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def contrast_on_paper(rgb: np.ndarray, field: np.ndarray | None = None) -> np.ndarray:
    """Give equally bright ink and a coloured background distinct gray values."""
    if field is not None:
        # Compare each stroke to the local shade. One global threshold can
        # hide a faint column next to another printed in much stronger ink.
        r, g, b = cv2.split(cv2.absdiff(rgb, field))
        delta = cv2.max(cv2.max(r, g), b)
        if 0.015 < np.mean(delta >= 36) < 0.57:
            faint = _faint_ink(rgb, field, delta)
            if faint is not None:
                return faint
            peak = cv2.dilate(delta, np.ones((17, 11), np.uint8))
            scale = peak.astype(np.float32).clip(58, 160) * 0.78
            ink = (delta.astype(np.float32) - 10) / (scale - 10)
            gray = np.rint(255 * (1 - ink.clip(0, 1))).astype(np.uint8)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    sample = rgb[:: max(1, len(rgb) // 64), :: max(1, rgb.shape[1] // 64)].reshape(-1, 3)
    tone = np.rint(np.median(sample, axis=0))
    if np.ptp(tone) < 24:
        return rgb
    spread, contrast = np.percentile(np.abs(sample - tone).max(axis=1), (60, 97))
    if spread > 18 or contrast < 48:
        return rgb
    # Equalize the dominant paper to white. The lookup table keeps the
    # irregular antialiased stroke edges without binarising fine strokes.
    r, g, b = cv2.split(cv2.absdiff(rgb, tuple(tone)))
    delta = cv2.max(cv2.max(r, g), b)
    levels = 255 * (contrast - np.arange(256)) / (contrast - spread)
    gray = cv2.LUT(delta, levels.clip(0, 255).astype(np.uint8))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def trailing_stop(rgb, box):
    """A long vertical passage can end in an undetected, hollow full stop."""
    if box.w < 9 or box.h < 12 * box.w:
        return None
    tail = rgb[box.y2 : box.y2 + round(1.5 * box.w), max(0, box.x1 - 2) : box.x2 + 2]
    if len(tail) < 5:
        return None
    tone = cv2.cvtColor(tail, cv2.COLOR_RGB2GRAY)
    ink = (np.abs(tone.astype(np.int16) - np.median(tone)) > 55).astype(np.uint8)
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not 2 <= len(contours) <= 4:
        return None
    for contour, (_, _, child, parent) in zip(contours, hierarchy[0], strict=True):
        if parent >= 0 or child < 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if (
            0.11 * box.w <= min(w, h) <= max(w, h) <= 0.43 * box.w
            and min(w, h) >= 0.70 * max(w, h)
            and x > 0
            and x + w < tone.shape[1]
            and 0 < y <= box.w
            and y + h < len(tone)
            and not ink[:y].any()
            and not ink[y + h :].any()
        ):
            return box._replace(y2=box.y2 + y + h)
    return None


def _passage_columns(bubble):
    """Group a detached stop with its own column, never an adjacent sentence."""
    box = bubble.box
    if len(bubble.lines) > 12:
        return []
    runs = sorted(
        (line.box for line in bubble.lines if line.box.h >= 4 * line.box.w),
        key=lambda b: -b.x2,
    )
    if len(runs) < 2:
        return [box] if box.h >= 14 * box.w else []
    if len(runs) > 5 or max(b.h / b.w for b in runs) < 14:
        return []
    if any(b.x2 > a.x1 + 0.14 * min(a.w, b.w) for a, b in pairwise(runs)):
        # Several fragments of one tall run might have the same x.
        return [box] if box.h >= 14 * box.w else []
    for line in bubble.lines:
        mark = line.box
        if mark.h >= 4 * mark.w:
            continue
        for i, col in enumerate(runs):
            if (
                max(mark.w, mark.h) <= 0.72 * col.w
                and col.x1 <= mark.x1 < mark.x2 <= col.x2
                and col.y2 - 2 <= mark.y1 <= col.y2 + col.w
            ):
                runs[i] = col.union(mark)
                break
        else:
            return []
    return runs


def complete_vertical_date(rgb, box, text, following, read):
    """A detached month digit can be classified as an exclamation point."""
    suffix = unicodedata.normalize("NFKC", text)
    if not re.fullmatch(r"月(?:[1-9]|[12]\d|3[01])日", suffix):
        return None
    if not (10 <= box.w <= 160 and 2 * box.w < box.h < 6 * box.w):
        return None
    for index, other in following:
        a = other.box
        if (
            other.bubble_box
            or len(other.lines) != 1
            or other.orientation != "vertical"
            or not 0 <= box.y1 - a.y2 <= 0.65 * box.w
            or not 0.37 * box.w <= a.h <= 1.65 * box.w
            or a.w > 1.12 * box.w
            or abs(a.x1 + a.x2 - box.x1 - box.x2) > 0.45 * box.w
        ):
            continue
        combined = box.union(a)

        # Only accept a complete calendar expression agreed upon by two
        # crops. Never join unrelated adjacent columns or a motion word.
        def check(pad, combined=combined):
            area = combined._replace(y1=max(0, combined.y1 - pad))
            return read(area.pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb))

        candidate, prob = check(round(0.22 * box.w))
        normalized = unicodedata.normalize("NFKC", candidate)
        if prob < 0.91 or not re.fullmatch(r"(?:[1-9]|1[0-2])" + suffix, normalized):
            continue
        tight, confidence = check(0)
        if confidence > 0.84 and unicodedata.normalize("NFKC", tight) == normalized:
            return index, combined, candidate, prob
    return None


def passage_bounds(rgb, bubble, groups):
    """Include a hollow stop at either column end, but never another label."""
    if bubble.orientation != "vertical" or bubble.bubble_box or bubble.paper_slice:
        return bubble.box
    region = bubble.box
    for col in _passage_columns(bubble):
        stop = trailing_stop(rgb, col)
        if not stop or stop.y2 <= region.y2:
            continue
        # A detection consisting solely of the stop is not a neighbour.
        if any(
            other is not bubble
            and other.box.y1 >= bubble.box.y2
            and other.box.y1 < stop.y2
            and other.box.x2 > col.x1
            and other.box.x1 < col.x2
            and max(other.box.w, other.box.h) > 0.70 * col.w
            for other in groups
        ):
            continue
        region = region.union(stop)
    return region


def _wrap_column(image, gaps, count):
    """Pack strips right-to-left with a gutter. Never cut an occupied row."""
    height, width = image.shape[:2]
    if len(gaps) < count - 1:
        return None
    targets = np.arange(1, count) * height / count
    cuts = gaps[np.abs(targets[:, None] - gaps).argmin(axis=1)]
    if np.max(np.abs(cuts - targets)) > 1.25 * width or np.any(np.diff(cuts) < width):
        return None
    pieces = np.split(image, cuts)
    longest = max(map(len, pieces))
    gutter = max(2, min(8, round(width * 0.09)))
    return np.hstack(
        [
            cv2.copyMakeBorder(
                p,
                gutter,
                longest - len(p) + gutter,
                gutter,
                gutter,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
            for p in reversed(pieces)
        ]
    )


def _read_column(image, read):
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if np.median(gray) < 116:
        gray, image = 255 - gray, 255 - image
    length = height / width
    if length < 10:
        return read(image)
    lo, hi = np.percentile(gray, (6, 76))
    if hi - lo < 36:
        return None
    occupied = np.flatnonzero((gray[:, 1:-1] < (lo + hi) / 2).any(axis=1))
    breaks = np.flatnonzero(np.diff(occupied) >= 2)
    gaps = (occupied[breaks] + occupied[breaks + 1] + 1) // 2
    # Downsampling one tall strip to 224 px obliterates fine strokes. Reflow
    # two or three shorter columns into a single model input. A second
    # arrangement is useful only on less confident readings.
    count = max(2, int(np.ceil(length / 17)))
    best = None
    for n in (count, count + 1):
        wrapped = _wrap_column(image, gaps, n)
        if wrapped is None:
            continue
        value, probability = read(wrapped)
        if (
            not 0.41 * length <= len(value) <= 2.05 * length
            or probability < 0.72
            or re.search(r"(.)\1{6}", value)
        ):
            continue
        if best is None or probability > best[1]:
            best = (value, probability)
        if probability >= 0.993:
            break
    return best


def read_upright_passage(rgb, bubble, read):
    """Preserve one translation ID and reject incomplete multi-column reads."""
    if bubble.orientation != "vertical" or bubble.bubble_box or bubble.paper_slice:
        return None
    columns = _passage_columns(bubble)
    if not columns:
        return None
    readings = []
    for col in columns:
        if col.w < 6 or col.h > 92 * col.w:
            return None
        stop = trailing_stop(rgb, col)
        area = (stop or col).pad(2, rgb.shape[1], rgb.shape[0])
        result = _read_column(area.crop(rgb), read)
        if not result:
            return None
        text, score = result
        if not text or score < 0.72:
            return None
        if stop and not text.endswith(("。", "、", "！", "？", "．")):
            text += "。"
        readings.append((text, score))
    confidence = float(np.average([p for _, p in readings], weights=[len(s) for s, _ in readings]))
    return ("".join(s for s, _ in readings), confidence) if confidence >= 0.82 else None


def _staggered_columns(rgb, bubble):
    """Isolated short columns can be read again without splitting the passage."""
    if not 2 <= len(bubble.lines) <= 4:
        return []
    boxes = sorted((line.box for line in bubble.lines), key=lambda b: -b.x1)
    size = max(b.w for b in boxes)
    if any(b.w < max(9, 0.64 * size) or not 2.5 * b.w <= b.h < 14 * b.w for b in boxes):
        return []
    if max(b.y1 for b in boxes) - min(b.y1 for b in boxes) < size:
        return []
    if any(
        a.x1 - b.x2 < 4 or min(a.y2, b.y2) - max(a.y1, b.y1) < 0.35 * min(a.h, b.h)
        for a, b in pairwise(boxes)
    ):
        return []
    return [contrast_on_paper(b.pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb)) for b in boxes]


def reread_japanese(rgb, bubble, text, confidence, read):
    """Retry only distinct text runs that collapsed when resized to a square."""
    if bubble.orientation == "vertical" and not bubble.paper_slice:
        if confidence >= 0.91 or bubble.bubble_box:
            return text, confidence
        columns = _staggered_columns(rgb, bubble)
        if not columns:
            return text, confidence
        parts = [read(col) for col in columns]
        if any(p < 0.90 for _, p in parts):
            return text, confidence
    elif bubble.orientation == "vertical":
        if confidence > 0.84:
            return text, confidence
        _, ink, x, y = bubble.paper_slice
        edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False]))
        if not 4 <= len(edges) <= 8:
            return text, confidence
        columns = []
        for left, right in reversed(edges.reshape(-1, 2)):
            rows = np.flatnonzero(ink[:, left:right].any(axis=1))
            width = right - left
            if width < 6 or rows[-1] - rows[0] < 2 * width:
                return text, confidence
            area = Box(int(x + left), int(y + rows[0]), int(x + right), int(y + rows[-1] + 1))
            columns.append(area.pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb))
        parts = [read(col) for col in columns]
    else:
        if confidence > 0.72 or not 3 <= len(bubble.lines) <= 10:
            return text, confidence
        # An oblique page can contain another, unrelated caption inside its
        # bounding rectangle. Remap each actual polygon in reading order.
        rows = []
        for line in bubble.lines:
            g = small_text.geometry(line)
            if not g or line.box.w < 2.8 * g.height:
                if max(line.box.w, line.box.h) > 0.15 * bubble.box.w:
                    return text, confidence
                continue
            rows.append((line, g))
        if len(rows) < 3:
            return text, confidence
        slope = float(np.median([g.slope for _, g in rows]))
        if not 0.10 <= abs(slope) <= 0.55 or any(abs(g.slope - slope) > 0.12 for _, g in rows):
            return text, confidence
        rows.sort(key=lambda pair: pair[1].y - pair[1].x * slope)
        levels = np.array([g.y - g.x * slope for _, g in rows])
        if np.diff(levels).min() < 0.55 * np.median([g.height for _, g in rows]):
            return text, confidence
        parts = [read(small_text.straighten(rgb, line, g, 1.0)) for line, g in rows]
    if any(not s or p < 0.62 or len(s) > 64 or re.search(r"(.)\1{6}", s) for s, p in parts):
        return text, confidence
    joined = "".join(s for s, _ in parts)
    score = float(np.average([p for _, p in parts], weights=[len(s) for s, _ in parts]))
    if score > max(0.78, confidence + 0.07) and re.search(r"[ぁ-んァ-ヶ]", joined):
        return joined, score
    return text, confidence


class JapaneseRecognizer:
    def __init__(self, encoder: Session, decoder: Session, vocab: Path, tokens: Path):
        self.encoder = encoder
        self.decoder = decoder
        self.vocab = vocab.read_text("utf-8").splitlines()
        special = json.loads(tokens.read_text("utf-8"))
        self.skip = set(special.values())
        self.start = self.vocab.index(special["cls_token"])
        self.end = self.vocab.index(special["sep_token"])

        # Validate both pinned exports by rank, dtype and dimensions, never by graph names.
        (pixels,) = encoder.inputs
        (hidden,) = encoder.outputs
        (logits,) = decoder.outputs
        if len(decoder.inputs) != 2:
            raise ValueError("Expected a cache-free manga-ocr decoder")
        (ids,) = [i for i in decoder.inputs if i.type == "tensor(int64)" and len(i.shape) == 2]
        (context,) = [i for i in decoder.inputs if i.type == "tensor(float)" and len(i.shape) == 3]
        if not (
            len(pixels.shape) == 4
            and pixels.type == "tensor(float)"
            and len(hidden.shape) == len(logits.shape) == 3
            and hidden.shape[-1] == context.shape[-1]
            and logits.shape[-1] == len(self.vocab)
            and (self.start, self.end) == (2, 3)
        ):
            raise ValueError("Incompatible manga-ocr model or tokenizer")
        self.pixels, self.ids, self.context = pixels.name, ids.name, context.name

    def recognize(self, rgb: np.ndarray) -> tuple[str, float]:
        hidden = self.encoder.run({self.pixels: preprocess(rgb)})
        sequence = np.empty((1, 300), dtype=np.int64)
        sequence[0, 0] = self.start
        text, probabilities = [], []
        for position in range(1, sequence.shape[1]):
            logits = self.decoder.run({self.ids: sequence[:, :position], self.context: hidden})
            last = logits[0, -1]
            token = int(last.argmax())
            if token == self.end:
                break
            sequence[0, position] = token
            value = self.vocab[token]
            if value not in self.skip:
                text.append(value)
                probabilities.append(1.0 / np.exp(last - last[token]).sum())
                # A dial or patterned artwork can keep emitting identical
                # punctuation until the 300-token ceiling. Do not turn that
                # decoder loop into a caption over the illustration.
                if len(text) == 20 and all(c in ".。・…" for c in text):
                    return "", 0.0
        return postprocess("".join(text)), float(np.mean(probabilities)) if probabilities else 0.0
