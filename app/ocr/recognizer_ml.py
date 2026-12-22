"""PaddleOCR mobile CTC recognition. Alphabets come from each pinned ONNX graph."""

import math
import re

import cv2
import numpy as np

from app.ocr.merger import Bubble
from app.ocr.runtime import Session


def script(text: str) -> str:
    if re.search(r"[\u3040-\u30ff\uff66-\uff9f]", text):
        return "ja"
    if re.search(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", text):
        return "ko"
    if re.search(r"[\u3400-\u9fff\uf900-\ufaff]", text):
        return "zh-CN"
    return "en"


def _ctc(probabilities: np.ndarray, chars: list[str]) -> tuple[str, float]:
    indices = probabilities.argmax(axis=1)
    keep = (indices != 0) & (indices != np.r_[-1, indices[:-1]])
    ids = indices[keep]
    if not len(ids):
        return "", 0.0
    score = probabilities[keep, ids].mean()
    return "".join(chars[i] for i in ids).strip(), float(np.clip(score, 0, 1))


def _hangul_spaces(text: str, crop: np.ndarray) -> str:
    """Restore wide word gaps often omitted by the Korean CTC alphabet."""
    if not re.fullmatch(r"[가-힣]{2,}", text):
        return text
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    used = np.flatnonzero(ink.any(axis=0))
    if not len(used):
        return text
    spaces = set()
    for i in np.flatnonzero(np.diff(used) > 0.36 * crop.shape[0]):
        center = (used[i] + used[i + 1]) / 2
        spaces.add(round(center * len(text) / crop.shape[1]))
    return "".join((" " if i in spaces and i else "") + c for i, c in enumerate(text))


def _upright_row(column: np.ndarray) -> np.ndarray | None:
    """Reflow well-separated upright CJK glyphs without rotating their strokes."""
    gray = cv2.cvtColor(column, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    width = gray.shape[1]
    used = np.flatnonzero(ink.any(axis=1))
    gaps = np.flatnonzero(np.diff(used) > 0.12 * width)
    if not len(gaps):
        return None
    cells = np.split(column, (used[gaps] + used[gaps + 1]) // 2)
    if not all(0.55 * width <= len(cell) <= 1.6 * width for cell in cells):
        return None
    size = (width, max(map(len, cells)))
    return np.hstack([cv2.resize(cell, size) for cell in cells])


class MultilingualRecognizer:
    def __init__(self, sessions: dict[str, Session]):
        self.sessions = sessions
        self.alphabets = {}
        for lang, session in sessions.items():
            metadata = session.engine.get_modelmeta().custom_metadata_map
            chars = ["", *metadata["character"].splitlines(), " "]
            if len(chars) != session.outputs[0].shape[-1]:
                raise ValueError(f"Incompatible CTC alphabet for {lang}")
            self.alphabets[lang] = chars

    def _line(self, rgb: np.ndarray, lang: str) -> tuple[str, float]:
        session = self.sessions[lang]
        h, w = rgb.shape[:2]
        width = min(2048, math.ceil(48 * w / h))
        # Right zero-padding in normalized space matches PP-OCR's training pipeline.
        size = max(320, math.ceil(width / 32) * 32)
        image = np.zeros((1, 3, 48, size), dtype=np.float32)
        bgr = cv2.resize(rgb, (width, 48))[:, :, ::-1].astype(np.float32)
        image[0, :, :, :width] = (bgr / 127.5 - 1).transpose(2, 0, 1)
        predictions = session.run({session.inputs[0].name: image})[0]
        return _ctc(predictions, self.alphabets[lang])

    def recognize(self, rgb: np.ndarray, bubble: Bubble, lang: str) -> tuple[str, float]:
        model = "zh-CN" if lang == "zh" else lang
        parts, scores = [], []
        for line in bubble.lines:
            crop = line.box.pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb)
            if np.mean(crop[[0, -1]]) < 115:
                crop = 255 - crop
            column = None
            if bubble.orientation == "vertical":
                column = crop
                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if model == "auto":
                text, score = self._line(crop, "zh-TW")
                # The broad CJK model has kana but almost no Hangul. Compare a
                # dedicated Korean reading when the first pass is ambiguous.
                if script(text) != "ja" and (score < 0.88 or script(text) == "ko"):
                    ko, ko_score = self._line(crop, "ko")
                    if script(ko) == "ko" and ko_score > score:
                        text, score = ko, ko_score
            else:
                text, score = self._line(crop, model)
                if column is not None and model != "en" and score < 0.93:
                    row = _upright_row(column)
                    if row is not None:
                        other, other_score = self._line(row, model)
                        if other_score > score:
                            text, score, crop = other, other_score, row
                # For irregular capitalization, corroborate letter case with
                # the Latin subset of the Chinese model. Never change spelling.
                if model == "en" and re.search(r"[a-z][A-Z]", text):
                    other, other_score = self._line(crop, "zh-CN")
                    if other.casefold() == text.casefold() and other_score > score:
                        text, score = other, other_score
            if model in ("ko", "auto"):
                text = _hangul_spaces(text, crop)
            if text:
                parts.append(text)
                scores.append(score)
        separator = (
            "" if model.startswith("zh") or script("".join(parts)) in ("zh-CN", "ja") else " "
        )
        return separator.join(parts), float(np.mean(scores)) if scores else 0.0
