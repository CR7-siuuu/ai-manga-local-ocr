"""End-to-end OCR. Native pixels are retained up to the API boundary."""

import base64
import binascii
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from app.config import Settings
from app.ocr import bg_blender
from app.ocr.detector import Box, Detection, Detector
from app.ocr.merger import Bubble, is_sfx, merge_detections
from app.ocr.recognizer_ja import JapaneseRecognizer
from app.ocr.recognizer_ml import MultilingualRecognizer, script
from app.ocr.runtime import Session
from app.ocr.slicer import detect_page
from app.schemas import Block, OCRRequest, OCRResponse


class InvalidImage(ValueError):
    pass


def decode_image(encoded: str) -> np.ndarray:
    if encoded.startswith("data:"):
        header, _, encoded = encoded.partition(",")
        if not re.fullmatch(r"data:image/[\w.+-]+;base64", header, re.IGNORECASE):
            raise InvalidImage("Expected a base64 image data URI")
    try:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP", "GIF", "BMP"]) as image:
            if image.width * image.height > 40_000_000:
                raise InvalidImage("Image exceeds 40 million pixels")
            image = ImageOps.exif_transpose(image)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            return np.asarray(image.convert("RGB"))
    except InvalidImage:
        raise
    except (OSError, ValueError, binascii.Error, Image.DecompressionBombError) as exc:
        raise InvalidImage("Invalid or unsupported base64 image") from exc


def normalize(box: Box, width: int, height: int) -> list[int]:
    def bounds(low, high, size):
        start = min(999, max(0, round(1000 * low / size)))
        return start, max(start + 1, min(1000, round(1000 * high / size)))

    y1, y2 = bounds(box.y1, box.y2, height)
    x1, x2 = bounds(box.x1, box.x2, width)
    return [y1, x1, y2, x2]


@dataclass
class Trace:
    raw: list[Detection] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    backgrounds_ms: list[float] = field(default_factory=list)


class Pipeline:
    def __init__(self, settings: Settings, paths: dict[str, Path], profile_dir: Path | None = None):
        self.settings = settings
        self.sessions = {
            key: Session(key, path, settings.device_mode, profile_dir)
            for key, path in paths.items()
            if path.suffix == ".onnx"
        }
        self.detector = Detector(self.sessions["detector"])
        self.ja = JapaneseRecognizer(
            self.sessions["encoder"], self.sessions["decoder"], paths["vocab"], paths["tokens"]
        )
        self.ml = MultilingualRecognizer(
            {lang: self.sessions[lang] for lang in ("en", "zh-CN", "zh-TW", "ko")}
        )

    @property
    def device(self) -> str:
        return "directml" if any(s.device == "directml" for s in self.sessions.values()) else "cpu"

    def _recognize(self, rgb: np.ndarray, bubble: Bubble, lang: str, vertical_page: bool, ms: dict):
        box = bubble.box
        if lang == "auto" and (
            bubble.orientation == "vertical"
            or box.h >= box.w * 1.3
            or (vertical_page and box.h >= box.w)
        ):
            lang = "ja"
        if lang != "ja":
            start = perf_counter()
            text, score = self.ml.recognize(rgb, bubble, lang)
            ms["multilingual"] += (perf_counter() - start) * 1000
            if lang == "auto":
                lang = script(text)
            if lang != "ja":
                return text, score, lang
        start = perf_counter()
        crop = bubble.japanese_crop().pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb)
        text, score = self.ja.recognize(crop)
        ms["japanese"] += (perf_counter() - start) * 1000
        return text, score, "ja"

    def run(self, request: OCRRequest, trace: Trace | None = None) -> OCRResponse:
        start = perf_counter()
        rgb = decode_image(request.image_base64)
        height, width = rgb.shape[:2]
        decoded = perf_counter()
        raw = detect_page(rgb, self.detector.detect, self.settings)
        detected = perf_counter()
        groups = merge_detections(
            raw, rgb, request.source_lang, request.reading_direction, request.merge_boxes
        )
        vertical_page = sum(b.orientation == "vertical" for b in groups) > len(groups) / 2
        ms = {
            "decode": (decoded - start) * 1000,
            "detect": (detected - decoded) * 1000,
            "merge": (perf_counter() - detected) * 1000,
            "japanese": 0.0,
            "multilingual": 0.0,
            "background": 0.0,
        }
        blocks = []
        for bubble in groups:
            text, score, lang = self._recognize(rgb, bubble, request.source_lang, vertical_page, ms)
            if not text:
                continue
            confidence = min(1.0, max(0.0, score * bubble.score))
            bg_start = perf_counter()
            # Leave a few pixels beyond the ink for the erasure layer and sampling ring.
            box = bubble.box.pad(5, width, height)
            bg = bg_blender.classify(rgb, box)
            candidate = is_sfx(bubble, text, confidence, bg.kind == "complex")
            skip = request.skip_sfx and candidate
            patch = None
            if (
                not skip
                and request.include_bg_info
                and request.include_bg_patch
                and bg.kind == "complex"
            ):
                patch = bg_blender.make_patch(rgb, box)
            duration = (perf_counter() - bg_start) * 1000
            ms["background"] += duration
            if skip:
                continue
            index = len(blocks)
            blocks.append(
                Block(
                    id=index,
                    reading_order=index,
                    text=text,
                    box_2d=normalize(box, width, height),
                    orientation=bubble.orientation,
                    confidence=confidence,
                    detected_lang=lang,
                    is_sfx_candidate=candidate,
                    bg_type=bg.kind if request.include_bg_info else None,
                    bg_color=bg.color if request.include_bg_info else None,
                    text_color=bg.text_color if request.include_bg_info else None,
                    bg_patch_base64=patch,
                )
            )
            if trace is not None:
                trace.boxes.append(box)
                trace.backgrounds_ms.append(duration)
        ms["total"] = (perf_counter() - start) * 1000
        if trace is not None:
            trace.raw = raw
            trace.timings = ms
        return OCRResponse(blocks=blocks, elapsed_ms=round(ms["total"]))
