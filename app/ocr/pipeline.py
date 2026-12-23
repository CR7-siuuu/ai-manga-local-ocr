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
from app.ocr import bg_blender, captions, printed, slanted, small_text
from app.ocr.detector import Box, Detection, Detector
from app.ocr.languages import READERS
from app.ocr.merger import Bubble, is_sfx, merge_detections, sort_bubbles, split_columns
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


def _plan_groups(raw, rgb, request):
    """Keep balloon merging, but recognize and lay out each printed row separately."""
    lang, direction = request.source_lang, request.reading_direction
    adaptive = request.include_bg_info and request.include_bg_patch
    groups = merge_detections(raw, rgb, lang, direction, request.merge_boxes)
    bands = {}
    if not adaptive or len(raw) < 2:
        return groups, bands
    candidates = groups if request.merge_boxes else merge_detections(raw, rgb, lang, direction)
    for index, group in enumerate(candidates):
        if printed.is_printed_band(rgb, group):
            for line in group.lines:
                bands[line.box] = index
    if not bands or not request.merge_boxes:
        return groups, bands
    split = []
    for group in groups:
        if group.lines[0].box in bands:
            split.extend(Bubble(line.box, [line], "horizontal") for line in group.lines)
        else:
            split.append(group)
    return sort_bubbles(split, direction, lang), bands


def _finish_printed_rows(rgb, rows, blocks, trace):
    """Share a single mask only across rows that survived OCR and filtering."""
    for band in rows.values():
        start = perf_counter()
        patches = printed.make_print_patches(rgb, [box for _, box in band])
        for index, box in band:
            block = blocks[index]
            patch = patches.get(box)
            if patch is not None:
                block.bg_type = "complex"
                block.bg_patch_base64 = patch.webp
                block.bg_color = patch.paper
                block.print_ink = patch.ink
                block.text_color = bg_blender.contrast_color(tuple(bytes.fromhex(patch.paper[1:])))
            elif block.bg_type == "complex":
                block.bg_patch_base64 = bg_blender.make_patch(rgb, box)
        if trace is not None:
            cost = (perf_counter() - start) * 1000 / len(band)
            for index, _ in band:
                trace.backgrounds_ms[index] += cost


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
            {lang: self.sessions[lang] for lang in READERS},
            vietnamese_chars=paths["vi_dict"].read_text(encoding="utf-8-sig").splitlines(),
        )

    @property
    def device(self) -> str:
        return "directml" if any(s.device == "directml" for s in self.sessions.values()) else "cpu"

    def _recognize(self, rgb: np.ndarray, bubble: Bubble, lang: str, vertical_page: bool, ms: dict):
        box = bubble.box
        if lang == "auto" and (
            bubble.orientation == "vertical"
            or (
                box.h >= box.w * (1 if vertical_page else 1.3)
                and not captions.horizontal_stack(bubble)
            )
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
        refine = request.merge_boxes and request.source_lang in ("auto", "en")
        paragraphs = []
        if refine:
            raw, paragraphs = small_text.refine(rgb, raw, self.detector.detect)
        detected = perf_counter()
        groups, bands = _plan_groups(raw, rgb, request)
        if refine:
            separated = [
                part
                for group in groups
                for part in ([group] if group.box in bands else split_columns(group))
            ]
            separated = captions.join_continuations(rgb, separated, bands)
            if paragraphs or separated != groups:
                groups = sort_bubbles(
                    separated + paragraphs, request.reading_direction, request.source_lang
                )
            groups = slanted.join_fragments(groups, rgb, bands)
            groups = [part for group in groups for part in captions.split_heading(rgb, group)]
        printed_rows = {}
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
        erased = []
        for bubble in groups:
            text, score, lang = self._recognize(rgb, bubble, request.source_lang, vertical_page, ms)
            if not text:
                continue
            if (
                paragraphs
                and score < 0.20
                and len(text.strip()) == 1
                and small_text.stray_mark(bubble.box, paragraphs)
            ):
                continue
            on_paper = bubble.box in bands
            slope = None
            lettering = None
            if not on_paper and lang == "en" and request.source_lang in ("auto", "en"):
                if refine:
                    check = perf_counter()
                    letter = None
                    caption = bubble
                    candidate = captions.leading_glyph(rgb, bubble)
                    if candidate and not any(
                        other is not bubble and captions.overlaps(candidate.box, other.box)
                        for other in groups
                    ):
                        letter = self.ml.leading_letter(rgb, candidate, bubble.lines[0], text)
                        if letter:
                            caption = Bubble(
                                bubble.box.union(candidate.box),
                                [candidate, *bubble.lines],
                                "horizontal",
                            )
                    lettering = captions.outlined_rows(rgb, caption)
                    if lettering is not None:
                        if letter:
                            bubble = caption
                            text = f"{letter} {text}"
                        text, score = self.ml.recheck_outlined(
                            bubble, lettering, text, score, letter
                        )
                    ms["multilingual"] += (perf_counter() - check) * 1000
                slope = slanted.expected_slope(bubble)
                if slope is not None and score <= 0.9:
                    check = perf_counter()
                    row = slanted.straighten(rgb, bubble.box, slope)
                    if row is not None:
                        text, score = self.ml.recheck_english(row, text, score)
                    ms["multilingual"] += (perf_counter() - check) * 1000
            # The multilingual pass can join capitalized words in headlines.
            # Only import spaces when the English reader confirms every character.
            if (
                on_paper
                and request.source_lang == "auto"
                and lang == "en"
                and re.search(r"[A-Z]{6}", text)
            ):
                check = perf_counter()
                english, certainty = self.ml.recognize(rgb, bubble, "en")
                ms["multilingual"] += (perf_counter() - check) * 1000
                if (
                    certainty >= 0.9
                    and english.replace(" ", "") == text.replace(" ", "")
                    and english.count(" ") > text.count(" ")
                ):
                    text = english
            confidence = min(1.0, max(0.0, score * bubble.score))
            bg_start = perf_counter()
            # Leave a few pixels beyond the ink for the erasure layer and sampling ring.
            thickness = min(bubble.box.w, bubble.box.h) if len(bubble.lines) == 1 else 0
            region = bubble.box
            if (
                lang == "en"
                and not on_paper
                and bubble.orientation == "horizontal"
                and text.endswith(("-", "–", "—"))
            ):
                region = slanted.include_dash(rgb, bubble)
            box = region.pad(max(5, min(10, thickness // 10)), width, height)
            if lettering is not None:
                box = lettering.frame
            # The small final stop in vertical Japanese often lies just beyond
            # the last detected character. Keep it inside the opaque mask.
            if lang == "ja" and bubble.orientation == "vertical" and text.endswith(("。", "、")):
                extra = min(6, min(box.w, box.h) // 16)
                box = box._replace(y2=min(height, box.y2 + extra))
            bg = bg_blender.classify(rgb, box)
            candidate = not on_paper and is_sfx(bubble, text, confidence, bg.kind == "complex")
            skip = request.skip_sfx and candidate
            patch = None
            if on_paper:
                # Snap to the same pixel boundaries the browser reconstructs.
                y1, x1, y2, x2 = normalize(box, width, height)
                frame = Box(
                    round(x1 * width / 1000),
                    round(y1 * height / 1000),
                    round(x2 * width / 1000),
                    round(y2 * height / 1000),
                )
                printed_rows.setdefault(bands[bubble.box], []).append((len(blocks), frame))
            elif (
                not skip
                and request.include_bg_info
                and request.include_bg_patch
                and bg.kind == "complex"
            ):
                use_rows = (
                    refine
                    and lang == "en"
                    and (
                        bubble.inclined_paragraph
                        or bg.color not in ("#ffffff", "#fefefe", "#fdfdfd")
                    )
                )
                patch = bg_blender.make_patch(
                    rgb,
                    box,
                    slope=slope,
                    group=bubble if use_rows else None,
                    prior=erased,
                    lettering=lettering,
                )
                erased.append(box)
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
        if printed_rows:
            bg_start = perf_counter()
            _finish_printed_rows(rgb, printed_rows, blocks, trace)
            ms["background"] += (perf_counter() - bg_start) * 1000
        ms["total"] = (perf_counter() - start) * 1000
        if trace is not None:
            trace.raw = raw + [line for group in paragraphs for line in group.lines]
            trace.timings = ms
        return OCRResponse(blocks=blocks, elapsed_ms=round(ms["total"]))
