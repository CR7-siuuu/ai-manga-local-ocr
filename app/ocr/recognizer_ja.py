"""manga-ocr ViT encoder and greedy, cache-free BERT decoder."""

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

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
        return postprocess("".join(text)), float(np.mean(probabilities)) if probabilities else 0.0
