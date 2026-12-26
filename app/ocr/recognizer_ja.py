"""manga-ocr ViT encoder and greedy, cache-free BERT decoder."""

import json
import re
import unicodedata
from pathlib import Path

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


def reread_japanese(rgb, bubble, text, confidence, read):
    """Retry only distinct text runs that collapsed when resized to a square."""
    if bubble.orientation == "vertical":
        if not bubble.paper_slice or confidence > 0.84:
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
