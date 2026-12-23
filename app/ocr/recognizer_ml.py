"""PaddleOCR mobile CTC recognition. Alphabets come from each pinned ONNX graph."""

import math
import re
from difflib import SequenceMatcher

import cv2
import numpy as np

from app.ocr import small_text
from app.ocr.languages import LATIN, SCRIPTS, latin_language
from app.ocr.merger import Bubble
from app.ocr.runtime import Session


def script(text: str) -> str:
    if re.search(r"[\u3040-\u30ff\uff66-\uff9f]", text):
        return "ja"
    if re.search(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", text):
        return "ko"
    if re.search(
        r"[臺灣國學體歡臨門風車間龍還說會這時愛謝讓嗎為來沒對問見麼們應從書廣與實裡聽頭聲對後點樣總當]",
        text,
    ):
        return "zh-TW"
    if re.search(r"[\u3400-\u9fff\uf900-\ufaff]", text):
        return "zh-CN"
    for code, pattern in SCRIPTS.items():
        if pattern.search(text):
            return code
    return latin_language(text)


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


def _turkish_dots(text: str, crop: np.ndarray) -> str:
    """Distinguish i, ı and İ only when letter bodies align one-to-one."""
    if "i" not in text or not all(c.isalpha() or c in " .,!?" for c in text):
        return text
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    height = len(crop)
    bodies = sorted(
        (int(x), int(y), int(w), int(h)) for x, y, w, h, n in stats if h > height * 0.36
    )
    positions = [i for i, c in enumerate(text) if c.isalpha() or c in "!?"]
    if len(bodies) != len(positions) or len(positions) < 4:
        return text
    xheight = np.percentile([h for _, _, _, h in bodies], 30)
    result = list(text)
    for i, (x, y, w, h) in zip(positions, bodies, strict=True):
        if text[i] != "i" or w > h * 0.32:
            continue
        dot = any(
            0 < y - v - b < 0.38 * h
            and n > 1
            and b < 0.35 * h
            and abs(u + a / 2 - x - w / 2) < max(2, w / 2)
            for u, v, a, b, n in stats
        )
        if dot and h > 1.22 * xheight:
            result[i] = "İ"
        elif not dot and y > 0.30 * h and 0.88 * xheight < h < 1.1 * xheight:
            result[i] = "ı"
    return "".join(result)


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
    def __init__(self, sessions: dict[str, Session], *, vietnamese_chars: list[str] | None = None):
        self.sessions = sessions
        self.alphabets = {}
        for lang, session in sessions.items():
            metadata = session.engine.get_modelmeta().custom_metadata_map
            dictionary = vietnamese_chars if lang == "vi" else metadata["character"].splitlines()
            chars = ["", *(dictionary or []), " "]
            if len(chars) != session.outputs[0].shape[-1]:
                raise ValueError(f"Incompatible CTC alphabet for {lang}")
            self.alphabets[lang] = chars

    def _line(self, rgb: np.ndarray, lang: str) -> tuple[str, float]:
        session = self.sessions[lang]
        h, w = rgb.shape[:2]
        width = min(2048, math.ceil(48 * w / h))
        # Right zero-padding in normalized space matches PP-OCR's training pipeline.
        size = max(320, math.ceil(width / 32) * 32)
        if lang == "vi":
            width = min(width, 1280)
            size = next(n for n in (320, 640, 1280) if width <= n)
        image = np.zeros((1, 3, 48, size), dtype=np.float32)
        bgr = cv2.resize(rgb, (width, 48))[:, :, ::-1].astype(np.float32)
        image[0, :, :, :width] = (bgr / 127.5 - 1).transpose(2, 0, 1)
        predictions = session.run({session.inputs[0].name: image})[0]
        return _ctc(predictions, self.alphabets[lang])

    def _auto_line(self, crop):
        """Keep the normal CJK/English path fast. Retry ambiguous scripts only."""
        text, score = self._line(crop, "zh-TW")
        lang = script(text)
        if lang == "ja":
            return text, score
        if score < 0.88 or lang == "ko":
            korean, confidence = self._line(crop, "ko")
            if script(korean) == "ko" and confidence > score:
                text, score, lang = korean, confidence, "ko"
        if lang in ("ko", "zh-CN", "zh-TW") and score >= 0.68:
            return text, score
        # Cyrillic capitals can be confused with Latin letters even at
        # relatively high confidence. Require evidence from the native script.
        mixed = bool(re.search(r"[a-z][A-Z]", text))
        if score < 0.94 or mixed or not text:
            for code, pattern in SCRIPTS.items():
                if code != "ru" and score > 0.87:
                    continue
                candidate, confidence = self._line(crop, code)
                count = len(pattern.findall(candidate))
                if (
                    count >= 2
                    and count >= 0.40 * len(candidate)
                    and confidence >= max(0.80, score + 0.015)
                ):
                    return candidate, confidence
        if (
            lang in LATIN
            or lang == "vi"
            or (lang == "en" and (not text.isascii() or (score < 0.95 and len(text) >= 8)))
        ):
            latin, certainty = self._line(crop, "latin")
            if (
                certainty >= max(0.74, score - 0.04)
                and latin
                and (lang != "en" or not latin.isascii())
            ):
                text, score = latin, certainty
            if lang == "vi" or not text.isascii():
                viet, certainty = self._line(crop, "vi")
                if re.search(r"[Ạ-ỹơưƠƯđĐăĂ]", viet) and certainty >= max(0.80, score - 0.08):
                    return viet, certainty
        return text, score

    def _arabic_numbers(self, rgb, line, text):
        """Check mixed-direction numbers against both a tighter crop and the Latin reader."""
        number = r"[0-9]+(?:[.:/-][0-9]+)*"
        if not re.search(number, text):
            return text
        crop = line.box.crop(rgb)
        if np.mean(crop[[0, -1]]) < 115:
            crop = 255 - crop
        other, score = self._line(crop, "ar")
        digits = re.findall(number, other)
        if (
            score < 0.72
            or not digits
            or digits == re.findall(number, text)
            or SCRIPTS["ar"].findall(other) != SCRIPTS["ar"].findall(text)
        ):
            return text
        check, _ = self._line(crop, "en")
        return other if digits == re.findall(number, check) else text

    def _arabic_question(self, crop, text):
        """The Arabic v4 alphabet lacks U+061F. Confirm the hook and dot visually."""
        if not text or text.endswith(("؟", "?", "!", ".")):
            return text
        height = len(crop)
        left = crop[:, :height]
        gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        stats = cv2.connectedComponentsWithStats(ink)[2][1:]
        pieces = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, n in stats if n >= 4)
        if len(pieces) < 2:
            return text
        x, y, w, h = pieces[0]
        if not (0.24 * height < h < 0.7 * height and 0.35 * h < w < h):
            return text
        for u, v, a, b in pieces[1:]:
            if not (
                0 < v - y - h < 0.35 * h
                and 0.1 * h < b < 0.46 * h
                and abs(u + a / 2 - x - w / 2) < w * 0.3
            ):
                continue
            margin = max(2, round(h * 0.12))
            mark = crop[max(0, y - margin) : v + b + margin, max(0, x - margin) : x + w + margin]
            glyph, confidence = self._line(cv2.flip(mark, 1), "en")
            if glyph == "?" and confidence > 0.92:
                return text + "؟"
        return text

    def leading_letter(self, rgb, candidate, first, text: str) -> str | None:
        """Verify a detached letter together with an already recognized word."""
        height, width = rgb.shape[:2]
        crop = candidate.box.pad(round(0.14 * candidate.box.h), width, height).crop(rgb)
        word = first.box.pad(1, width, height).crop(rgb)
        h = len(crop)
        word = cv2.resize(word, (max(1, round(word.shape[1] * h / len(word))), h))
        gap = np.full((h, max(2, round(0.15 * h)), 3), 120, dtype=np.uint8)
        reading, confidence = self._line(np.hstack([crop, gap, word]), "en")
        # Only I and a are words by themselves. Never change the existing word.
        match = re.fullmatch(r"([IAa])\s*([A-Za-z]{2,})", reading.strip())
        if match and confidence >= 0.86 and match[2].casefold() == text.split()[0].casefold():
            return match[1]
        return None

    def recheck_outlined(self, group, lettering, text, score, prefix):
        """Compare the strokes in isolation with the reading over the original art."""
        frame, mask, _ = lettering
        flat = cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2RGB)
        parts, scores = [], []
        for line in group.lines[int(bool(prefix)) :]:
            x, y, right, bottom = line.box
            crop = flat[y - frame.y1 : bottom - frame.y1, x - frame.x1 : right - frame.x1]
            margin = max(1, round(0.05 * lettering.size))
            padded = cv2.copyMakeBorder(
                crop, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            word, confidence = self._line(padded, "en")
            if confidence < 0.90:
                other, certainty = self._line(crop, "en")
                if certainty > 0.91:
                    word, confidence = other, certainty
            if confidence < 0.72 or not word:
                return text, score
            parts.append(word)
            scores.append(confidence)
        alt = " ".join(parts)
        if prefix:
            alt = prefix + " " + alt
        certainty = float(np.mean(scores))
        if (
            certainty >= max(0.93, score - 0.01)
            and SequenceMatcher(None, alt.casefold(), text.casefold()).ratio() >= 0.80
        ):
            return alt, certainty
        return text, score

    def recheck_english(self, row: np.ndarray, text: str, score: float) -> tuple[str, float]:
        """Use the straightened reading only when it clearly improves confidence."""
        corrected, confidence = self._line(row, "en")
        if confidence > max(0.87, score + 0.04) and re.search(r"[a-zA-Z]{3}", corrected):
            return corrected, confidence
        return text, score

    def _paragraph(self, rgb: np.ndarray, bubble: Bubble, lang: str) -> tuple[str, float] | None:
        """Read the aligned rows independently, but translate the paragraph as a unit."""
        words, scores = [], []
        for line in bubble.lines:
            geometry = small_text.geometry(line)
            if not geometry:
                return None
            crop = small_text.straighten(rgb, line, geometry, 1.12)
            if not words and lang == "auto":
                sample, certainty = self._line(crop, "zh-TW")
                if script(sample) != "en" and certainty > 0.82:
                    return None
            text, score = self._line(crop, "en")
            if not text:
                return None
            words.append(text)
            scores.append(score)
        confidence = float(np.mean(scores))
        if confidence > 0.72 and re.search(r"[a-zA-Z]{3}", " ".join(words)):
            return " ".join(words), confidence
        return None

    def _recheck_note(self, rgb, line, text, score):
        """Check a tiny all-caps caption with the Latin model before adding spaces."""
        if (
            line.box.h > 24
            or line.box.w < 8 * line.box.h
            or len(text) > 512
            or not re.search("[A-Za-z]{6}", text)
            or script(text) != "en"
        ):
            return text, score
        geometry = small_text.geometry(line)
        if not geometry or abs(geometry.slope) >= 0.05:
            return text, score
        crop = small_text.straighten(rgb, line, geometry, 1.38)
        other, confidence = self._line(crop, "en")
        if confidence > 0.84 and other.count(" ") > text.count(" ") + 2:
            old, new = text.replace(" ", "").casefold(), other.replace(" ", "").casefold()
            if abs(len(old) - len(new)) < 4 and SequenceMatcher(None, old, new).ratio() >= 0.86:
                return other, confidence
        return text, score

    def recognize(self, rgb: np.ndarray, bubble: Bubble, lang: str) -> tuple[str, float]:
        if bubble.inclined_paragraph and lang in ("en", "auto"):
            result = self._paragraph(rgb, bubble, lang)
            if result is not None:
                return result
        model = "latin" if lang in LATIN else "zh-CN" if lang == "zh" else lang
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
                text, score = self._auto_line(crop)
            else:
                text, score = self._line(crop, model)
                if column is not None and model in ("zh-CN", "zh-TW", "ko") and score < 0.93:
                    row = _upright_row(column)
                    if row is not None:
                        other, other_score = self._line(row, model)
                        if other_score > score:
                            text, score, crop = other, other_score, row
                # A heavy outline can close the space between white capitals.
                # Only accept word gaps if the letters and punctuation agree.
                if model == "en" and text.isupper() and re.search(r"[A-Z]{6}", text):
                    bright = np.min(crop, axis=2) >= 215
                    if 0.1 < bright.mean() < 0.55:
                        binary = np.where(bright, 0, 255).astype(np.uint8)
                        other, other_score = self._line(
                            cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB), model
                        )
                        if (
                            other.replace(" ", "") == text.replace(" ", "")
                            and other.count(" ") > text.count(" ")
                            and other_score >= max(0.9, score - 0.02)
                        ):
                            text = other
                # Corroborate uncertain case with the Latin subset of the
                # Chinese model. Never change spelling.
                if model == "en" and (
                    re.search(r"[a-z][A-Z]", text) or (score < 0.9 and text.istitle())
                ):
                    other, other_score = self._line(crop, "zh-CN")
                    if other.casefold() == text.casefold() and other_score > score:
                        text, score = other, other_score
            source = script(text) if lang == "auto" else lang
            if column is None and source == "tr":
                text = _turkish_dots(text, crop)
            if column is None and source == "ar":
                text = self._arabic_numbers(rgb, line, text)
                text = self._arabic_question(crop, text)
            if source == "en" and len(bubble.lines) == 1 and column is None:
                text, score = self._recheck_note(rgb, line, text, score)
            if model in ("ko", "auto"):
                text = _hangul_spaces(text, crop)
            if text:
                parts.append(text)
                scores.append(score)
        if (
            model == "auto"
            and len(parts) == len(bubble.lines) > 1
            and script(" ".join(parts)) == "ar"
        ):
            # The detector can split a sentence into separate boxes on one
            # baseline. Reverse only within that baseline, never across lines.
            first = 0
            for i in range(1, len(parts) + 1):
                row = bubble.lines[first].box
                if i == len(parts) or abs(bubble.lines[i].box.y1 - row.y1) > row.h * 0.5:
                    parts[first:i] = reversed(parts[first:i])
                    first = i
        separator = (
            ""
            if model.startswith("zh") or script("".join(parts)) in ("zh-CN", "zh-TW", "ja")
            else " "
        )
        return separator.join(parts), float(np.mean(scores)) if scores else 0.0
