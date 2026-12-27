"""PaddleOCR mobile CTC recognition. Alphabets come from each pinned ONNX graph."""

import math
import re
from difflib import SequenceMatcher

import cv2
import numpy as np

from app.ocr import latin_column, small_text
from app.ocr.detector import Detection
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


def _capital_spaces(text: str, crop: np.ndarray) -> str:
    """Confirm word gaps in a short row of capitals without guessing letters."""
    if not re.fullmatch(r"[A-Z ]{4,40}[,.!?]?", text):
        return text
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if np.mean(ink != 0) > 0.5:
        ink = 255 - ink
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    bodies = sorted((int(x), int(x + w), h) for x, _, w, h, _ in stats if h >= 0.42 * len(ink))
    indices = [i for i, c in enumerate(text) if c.isalpha()]
    if len(bodies) != len(indices) or len(bodies) < 2:
        return text
    limit = 0.43 * np.median([h for _, _, h in bodies])
    gaps = {
        indices[i]
        for i in range(1, len(bodies))
        if bodies[i][0] - bodies[i - 1][1] > limit and text[indices[i] - 1] != " "
    }
    return "".join((" " if i in gaps else "") + c for i, c in enumerate(text))


def _wrapped_english(parts: list[str]) -> str:
    """Join line-end hyphens, preserving compound words and interrupted speech."""
    result = ""
    for part in parts:
        if re.search(r"[A-Za-z]{3}-$", result) and re.match(r"[A-Za-z]{2}", part):
            # Plain compounds keep their hyphen. A suffix after a line break
            # belongs to its word (e.g. "impres-" followed by "sive,").
            suffix = r"(?:sive|tion|sion|ment|ness|ing|able|ible|ally|fully|ous|tive)\b"
            if re.match(suffix, part, re.IGNORECASE):
                result = result[:-1]
        elif result:
            result += " "
        result += part
    return result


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


def _overlapping_words(lines: list[Detection]) -> list[Detection]:
    """Read overlapping English word crops just once on their common baseline."""
    rows: list[Detection] = []
    for line in lines:
        if rows:
            previous = rows[-1]
            a, b = previous.box, line.box
            overlap = min(a.x2, b.x2) - max(a.x1, b.x1)
            height = max(a.h, b.h)
            center_gap = abs((a.y1 + a.y2) - (b.y1 + b.y2)) / 2
            if (
                center_gap <= 0.21 * height
                and overlap >= 0.12 * height
                and max(a.w, b.w) >= 1.5 * height
                and a.union(b).w <= 25 * height
            ):
                rows[-1] = Detection(a.union(b), max(previous.score, line.score))
                continue
        rows.append(line)
    return rows


def _upright_row(column: np.ndarray) -> np.ndarray | None:
    """Reflow well-separated upright glyphs without rotating their strokes."""
    gray = cv2.cvtColor(column, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    width = gray.shape[1]
    if width < 5 or len(gray) > 40 * width:
        return None
    used = np.flatnonzero(ink.any(axis=1))
    gaps = np.flatnonzero(np.diff(used) > 0.12 * width)
    cuts = (used[gaps] + used[gaps + 1]) // 2
    if not len(cuts) or not all(
        0.55 * width <= n <= 1.6 * width for n in np.diff(np.r_[0, cuts, len(gray)])
    ):
        # A narrow horizontal stroke can leave two large spaces inside one
        # character. Try a regular pitch, but never cut a row containing ink.
        cuts = _regular_gaps(ink)
        if cuts is None:
            return None
    cells = np.split(column, cuts)
    size = (width, max(map(len, cells)))
    return np.hstack([cv2.resize(cell, size) for cell in cells])


def _regular_gaps(ink: np.ndarray) -> np.ndarray | None:
    height, width = ink.shape
    blank = ~ink.any(axis=1)
    free = np.flatnonzero(blank[1:] & blank[:-1]) + 1
    if not len(free):
        return None
    best, result = 1.0, None
    for count in range(
        max(2, math.ceil(height / (width * 1.5))), min(32, int(height / (width * 0.66))) + 1
    ):
        pitch = height / count
        expected = np.arange(1, count) * pitch
        cuts = free[np.abs(expected[:, None] - free).argmin(axis=1)]
        error = np.abs(expected - cuts) / pitch
        if error.max() > 0.16 or np.any(np.add.reduceat(~blank, np.r_[0, cuts]) < 1):
            continue
        score = abs(pitch / width - 0.95) * 0.25 + float(error.mean())
        if score < best:
            best, result = score, cuts
    return result


# Character forms with different everyday encodings in Chinese and Japanese.
# These supply script evidence only. They never rewrite recognized glyphs.
_SIMPLIFIED = re.compile(
    "[这过们吗还为么说让会话点门车书没来见听对时从风后关应变谢开爱气头现边图场国医远龙岁两里样学长实觉认带买给问东张妈动发电读亲经间体当别县]"
)
_TRADITIONAL = re.compile(
    "[這過們嗎還為麼說讓會話點門車書沒來見聽對時從風後關應變謝開愛氣頭現邊圖場國醫遠龍歲兩裡樣學長實覺認帶買給問東張媽動發電讀親經間體當別縣]"
)
_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")


def page_script(blocks):
    """Resolve shared Han forms from the unambiguous columns on this page."""
    lines = [b for b in blocks if b.orientation == "vertical"]
    marked = [b for b in lines if b.detected_lang in ("zh-CN", "zh-TW")]
    if len(marked) < 2 or len(marked) * 2 < len(lines):
        return
    text = "".join(b.text for b in marked)
    simp, trad = len(_SIMPLIFIED.findall(text)), len(_TRADITIONAL.findall(text))
    if simp == trad:
        return
    language = "zh-CN" if simp > trad else "zh-TW"
    for block in lines:
        if (
            block.detected_lang in ("ja", "zh-CN", "zh-TW")
            and not _KANA.search(block.text)
            and _HAN.search(block.text)
        ):
            block.detected_lang = language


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

    def vertical_alternative(self, rgb, group, japanese, confidence):
        """Check upright Hangul/Han before accepting a forced Japanese reading."""
        if confidence >= 0.74 and (_KANA.search(japanese) or not _HAN.search(japanese)):
            return None
        if (
            not group.lines
            or len(group.lines) > 6
            or any(line.box.h < line.box.w * 1.4 for line in group.lines)
        ):
            return None
        if confidence < 0.78:
            korean, prob = self.recognize(rgb, group, "ko")
            length = len(korean.replace(" ", ""))
            if prob >= 0.82 and len(re.findall("[가-힣]", korean)) >= max(2, length * 0.60):
                return korean, prob, "ko"
        reading, prob = self.recognize(rgb, group, "zh-TW")
        reading = reading.replace(" ", "")
        if (
            prob < 0.78
            or _KANA.search(reading)
            or len(_HAN.findall(reading)) < max(2, len(reading) * 0.65)
        ):
            return None
        # Avoid losing characters if a CTC reader skipped a small column.
        if confidence >= 0.7 and len(_HAN.findall(reading)) < 0.80 * len(_HAN.findall(japanese)):
            return None
        trad = len(_TRADITIONAL.findall(reading))
        simp = len(_SIMPLIFIED.findall(reading))
        distinct = max(
            len(set(_TRADITIONAL.findall(reading))), len(set(_SIMPLIFIED.findall(reading)))
        )
        # Several consistent variant forms can break a close tie on tiny
        # type. For a shared spelling, leave a confident Japanese line alone.
        close = distinct >= 2 and prob >= 0.82 and confidence < 0.93 and prob >= confidence - 0.06
        if not close:
            if prob < confidence - 0.025 or (prob < 0.89 and prob < confidence + 0.05):
                return None
            if prob < confidence + 0.03 and not re.search(
                "[们們嗎吗麼么这這说說听聽你妳她您吧呢啊过让讓没沒謝谢门开气氣风图书來關覺樣见谁誰远处车]",
                reading,
            ):
                return None
        return reading, prob, "zh-TW" if trad > simp else "zh-CN"

    def _missing_letter(self, crop, text, score):
        """Require an alternate alphabet and a single insertion, never a rewrite."""
        if not 4 <= len(text) <= 40 or crop.shape[1] < 1.8 * crop.shape[0]:
            return text, score
        latin = re.fullmatch(r"[A-Z]{5,}[.,;?!]?", text)
        if latin:
            candidate, prob = self._line(crop, "en")
            if prob < max(0.94, score - 0.04):
                return text, score
        elif 0.84 < score < 0.98 and re.fullmatch(r"[\u3400-\u9fff]{4,}[，。、？！]?", text):
            candidate, prob = self._line(crop, "zh-CN")
            if prob < max(0.985, score + 0.02):
                return text, score
        else:
            return text, score
        if len(candidate) == len(text) + 1 and any(
            c.isalpha() and candidate[:i] + candidate[i + 1 :] == text
            for i, c in enumerate(candidate)
        ):
            if latin:
                other, certainty = self._line(crop, "latin")
                if other != candidate or certainty < 0.94:
                    return text, score
            return candidate, prob
        return text, score

    def _angled_sign(self, rgb, bubble):
        """Rectify a pair of parallel Han rows whose upright boxes overlap."""
        if len(bubble.lines) != 2 or bubble.box.w < 65:
            return None
        lines = sorted(bubble.lines, key=lambda d: d.box.y1)
        a, b = (small_text.geometry(d) for d in lines)
        if not a or not b:
            return None
        if not (
            0.11 <= abs(a.slope) <= 0.48
            and abs(a.slope - b.slope) < 0.055
            and abs(a.x - b.x) < 0.70 * a.height
            and 0.75 < a.height / b.height < 1.35
            and 0.68 < (b.y - a.y) / a.height < 1.55
            and min(d.box.w for d in lines) >= max(3 * a.height, 0.82 * bubble.box.w)
        ):
            return None
        rows, readings = [], []
        for line, geom in zip(lines, (a, b), strict=True):
            strip = small_text.straighten(rgb, line, geom, 1.12)
            text, score = self._line(strip, "zh-TW")
            other, prob = self._line(small_text.straighten(rgb, line, geom, 0.90), "zh-CN")
            if (
                score >= 0.88
                and prob >= 0.88
                and other == text
                and re.fullmatch(r"[\u3400-\u9fff]{3,}", text)
            ):
                readings.append((text, min(prob, score)))
            elif not readings or max(prob, score) > 0.77:
                return None
            rows.append(cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY))
        if len(readings) == 2:
            return "".join(item[0] for item in readings), min(item[1] for item in readings)
        # Relief lettering can cast a second offset, low-confidence image.
        # Ignore it only if the same strokes align with the confident row.
        top, bottom = [
            cv2.GaussianBlur(cv2.resize(row, (180, 32), interpolation=cv2.INTER_AREA), (5, 5), 0)
            for row in rows
        ]
        correlation = cv2.matchTemplate(top, bottom[6:-6, 9:-9], cv2.TM_CCOEFF_NORMED)
        if bottom.std() > 8 and correlation.max() >= 0.51:
            return readings[0]
        return None

    def _check_dots(self, crop):
        """A small handwritten Korean reply may leave only a stop after CTC."""
        if not (16 <= len(crop) <= 55 and 1.25 * len(crop) < crop.shape[1] < 220):
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        if np.mean(gray > 215) < 0.62 or np.mean(gray < 95) < 0.04:
            return None
        enlarged = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        thin = cv2.dilate(enlarged, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        answers = []
        for image in (thin, cv2.addWeighted(enlarged, 0.45, thin, 0.55, 0)):
            image = cv2.copyMakeBorder(image, 2, 2, 5, 5, cv2.BORDER_CONSTANT, value=255)
            text, score = self._line(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), "ko")
            if score < 0.90 or not re.fullmatch(r"[가-힣]{2,7}[.!?]?", text):
                return None
            answers.append((text, score))
        if answers[0][0] == answers[1][0]:
            return min(answers, key=lambda pair: pair[1])
        return None

    def _auto_line(self, crop):
        """Keep the normal CJK/English path fast. Retry ambiguous scripts only."""
        text, score = self._line(crop, "zh-TW")
        if not text or re.fullmatch(r"[.。…． ]+", text):
            reply = self._check_dots(crop)
            if reply:
                return reply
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

    def _small_hangul(self, crop, tight, text, score, margin=None):
        """Recheck faint, tightly spaced handwriting on light paper only."""
        if (
            score >= 0.95
            or not 13 <= len(crop) <= 48
            or crop.shape[1] > 640
            or not re.search("[가-힣]", text)
            or np.mean(crop[:, :, 1] > 210) < 0.60
        ):
            return text, score

        def rank(reading, probability):
            hangul = len(re.findall("[가-힣]", reading))
            letters = sum(ch.isalpha() for ch in reading)
            return probability + 0.13 * hangul / max(1, letters) + 0.006 * min(hangul, 12)

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        large = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        sharp = cv2.addWeighted(large, 1.6, cv2.GaussianBlur(large, (0, 0), 1.2), -0.6, 0)
        padded = cv2.copyMakeBorder(sharp, 2, 2, 5, 5, cv2.BORDER_CONSTANT, value=255)
        candidates = (
            self._line(tight, "ko"),
            self._line(cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB), "ko"),
        )
        other, certainty = max(candidates, key=lambda p: rank(*p))
        if (
            0.76 * len(text) <= len(other) <= 1.4 * len(text)
            and rank(other, certainty) > rank(text, score) + 0.03
        ):
            text, score = other, certainty
        # Cropping too tightly can suppress one medial or final syllable.
        # Use the wider reading only if it retains every other character.
        if margin is not None and 2 <= len(text) <= 28:
            wider, prob = self._line(margin, "ko")
            if (
                prob >= max(0.80, score - 0.10)
                and len(wider) == len(text) + 1
                and any(
                    "가" <= c <= "힣" and wider[:i] + wider[i + 1 :] == text
                    for i, c in enumerate(wider)
                )
            ):
                return wider, prob
        return text, score

    def confirm_kanji_label(self, crop, text):
        """Recover a compact kanji sign read as lookalike kana by the manga reader."""
        if not {"zh-CN", "zh-TW"} <= self.sessions.keys():
            return None
        first, score = self._line(crop, "zh-TW")
        if (
            score < 0.963
            or len(first) != len(text)
            or not re.fullmatch(r"[\u3400-\u9fff]{2,6}", first)
        ):
            return None
        other, confidence = self._line(crop, "zh-CN")
        if first == other and confidence >= 0.94:
            return first, min(score, confidence)
        return None

    def _compact_column(self, column, model, text, score):
        # A two-pixel margin is substantial on a 12-pixel kanji. Require a
        # second cut to agree, or a material improvement in script confidence.
        if column.shape[1] > 48 or score > 0.99 or min(column.shape[:2]) < 9:
            return text, score
        readings = []
        pad = 3 if model == "zh-TW" and column.shape[1] <= 20 else 1
        for sample in (
            column[1:-1, 1:-1],
            cv2.copyMakeBorder(
                column, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            ),
        ):
            row = _upright_row(sample)
            if row is not None:
                readings.append(self._line(row, model))
        if not readings:
            return text, score
        other, certainty = max(readings, key=lambda p: p[1])
        if len(other) >= max(2, len(text) * 0.8) and (
            certainty > score + 0.025
            or (
                len(readings) == 2
                and readings[0][0] == readings[1][0]
                and certainty >= max(0.79, score - 0.05)
            )
        ):
            return other, certainty
        return text, score

    def _latin_number_boundary(self, rgb, line, text, score):
        """Require two independent readings of a missing space before capital I."""
        if not re.search(r"[0-9]{2,}\s*1[A-Z]", text) or not text.isascii():
            return text, score
        crop = line.box.crop(rgb)
        proposal, certainty = self._line(crop, "latin")
        if (
            certainty < max(0.94, score)
            or not re.search(r"(?:^| )[0-9]{2,} I[A-Z]", proposal)
            or proposal.replace(" ", "").replace("I", "1")
            != text.replace(" ", "").replace("I", "1")
        ):
            return text, score
        other, confidence = self._line(crop, "zh-CN")
        if proposal == other and confidence >= 0.87:
            return proposal, certainty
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
        if model == "auto" and bubble.orientation == "horizontal":
            sign = self._angled_sign(rgb, bubble)
            if sign:
                return sign
        # A vertical sign may contain upright letters, not a rotated word.
        # Reflow only a regular stack with a confident one-letter-per-cell
        # reading. Keep the usual rotated-line reader for sideways lettering.
        if (
            model in ("en", "latin", "ru")
            and bubble.orientation == "vertical"
            and 3.2 * bubble.box.w <= bubble.box.h <= 32 * bubble.box.w
        ):
            column = bubble.box.pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb)
            if np.median(column) < 115:
                column = 255 - column
            row = _upright_row(column)
            if row is not None and row.shape[1] >= 3 * column.shape[1]:
                text, score = self._line(row, model)
                if model == "en" and score < 0.86 and "latin" in self.sessions:
                    # Sparse upright signs confuse the English model's case.
                    # Require agreement on spelling as well as the cell count.
                    other, certainty = self._line(row, "latin")
                    if (
                        certainty >= 0.95
                        and other.replace(" ", "").casefold() == text.replace(" ", "").casefold()
                    ):
                        text, score = other, certainty
                if (
                    score >= 0.86
                    and len(text.replace(" ", "")) * column.shape[1] == row.shape[1]
                    and text.replace(" ", "").isalpha()
                ):
                    return text, score
        parts, scores = [], []
        stacked = bool(bubble.stack_box and bubble.bubble_box and bubble.paper_slice)
        lines = bubble.lines
        if model == "en" and bubble.orientation == "horizontal" and not bubble.inclined_paragraph:
            lines = _overlapping_words(lines)
        for line in lines:
            crop = line.box.pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb)
            if np.mean(crop[[0, -1]]) < 115:
                crop = 255 - crop
            column = None
            if bubble.orientation == "vertical":
                column = crop
                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            if model == "auto":
                text, score = self._auto_line(crop)
                if column is None:
                    text, score = self._missing_letter(crop, text, score)
            else:
                text, score = self._line(crop, model)
                if (
                    column is not None
                    and model in ("zh-CN", "zh-TW", "ko")
                    and (score < 0.93 or model == "ko" or (model == "zh-TW" and score < 0.985))
                ):
                    row = _upright_row(column)
                    if row is not None:
                        other, other_score = self._line(row, model)
                        if other_score > score or (
                            model == "ko"
                            and other_score >= 0.96
                            and other_score >= score - 0.025
                            and len(re.findall("[가-힣]", other))
                            >= len(re.findall("[가-힣]", text))
                        ):
                            text, score, crop = other, other_score, row
                    if model in ("ko", "zh-TW"):
                        text, score = self._compact_column(column, model, text, score)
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
            if column is None and source == "ko":
                margin = line.box.pad(5, rgb.shape[1], rgb.shape[0]).crop(rgb)
                text, score = self._small_hangul(crop, line.box.crop(rgb), text, score, margin)
            if (
                model == "auto"
                and column is None
                and source in ("zh-CN", "zh-TW")
                and 0.82 < score < 0.96
                and re.fullmatch(r"[\u3400-\u9fff]{3,}", text)
                and line.box.w > 1.9 * line.box.h
            ):
                # A tight row of Han characters on signage often has similar
                # strokes. Change one glyph only when both readers agree.
                strip = line.box.pad(1, rgb.shape[1], rgb.shape[0]).crop(rgb)
                first, first_score = self._line(strip, "zh-TW")
                if (
                    len(first) == len(text)
                    and first_score > score
                    and sum(a != b for a, b in zip(text, first, strict=True)) == 1
                ):
                    other, certainty = self._line(strip, "zh-CN")
                    if other == first and certainty >= score:
                        text, score = other, min(first_score, certainty)
            if stacked and source == "en" and column is None:
                text = _capital_spaces(text, crop)
            if column is None and source == "en" and "1" in text:
                text, score = self._latin_number_boundary(rgb, line, text, score)
            if column is None and source == "tr":
                text = _turkish_dots(text, crop)
            if column is None and source == "ar":
                text = self._arabic_numbers(rgb, line, text)
                text = self._arabic_question(crop, text)
            if source == "en" and len(bubble.lines) == 1 and column is None:
                text, score = self._recheck_note(rgb, line, text, score)
            if column is None and model in ("ko", "auto"):
                text = _hangul_spaces(text, crop)
            elif (
                column is not None
                and model == "ko"
                and re.fullmatch(r"(?:[가-힣] ){2,}[가-힣]", text)
            ):
                # Cell gaps are line spacing, not evidence of word boundaries.
                text = text.replace(" ", "")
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
        text = _wrapped_english(parts) if stacked and model == "en" else separator.join(parts)
        confidence = float(np.mean(scores)) if scores else 0.0
        if model == "en" and bubble.orientation == "vertical" and "latin" in self.sessions:
            check = latin_column.reread(rgb, bubble, text, confidence, self._line)
            if check:
                text, confidence, bubble.display_sound = check
        return text, confidence
