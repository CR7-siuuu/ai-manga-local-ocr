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
from app.ocr import (
    balloon_recovery,
    balloons,
    bg_blender,
    captions,
    contact,
    joined_dialogue,
    paper,
    printed,
    scene,
    slanted,
    small_text,
)
from app.ocr.detector import Box, Detection, Detector
from app.ocr.labels import column_frame
from app.ocr.languages import READERS
from app.ocr.merger import Bubble, is_sfx, merge_detections, sort_bubbles, split_columns
from app.ocr.recognizer_ja import (
    JapaneseRecognizer,
    complete_vertical_date,
    contrast_on_paper,
    passage_bounds,
    read_upright_passage,
    reread_japanese,
)
from app.ocr.recognizer_ml import MultilingualRecognizer, page_script, script
from app.ocr.runtime import Session
from app.ocr.slicer import detect_page
from app.ocr.text_color import TextStyle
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


def _visible_room(room: Box | None, text: list[int], width: int, height: int):
    """Discard only an unusable layout hint if rounding closes a narrow overlap."""
    if room is not None:
        t, l, b, r = normalize(room, width, height)
        y, x, v, u = text
        if min(v, b) > max(y, t) and min(u, r) > max(l, x):
            return [t, l, b, r]
    return None


def _aligned_patch(box: Box, width: int, height: int) -> Box:
    """Cover the stroke margin on the 0–1000 grid, snapped as in Canvas."""

    def span(lo, hi, size):
        if size <= 1000:
            return lo, hi
        start = (lo * 1000) // size
        end = (hi * 1000 + size - 1) // size
        return (start * size + 500) // 1000, (end * size + 500) // 1000

    x1, x2 = span(box.x1, box.x2, width)
    y1, y2 = span(box.y1, box.y2, height)
    return Box(x1, y1, x2, y2)


@dataclass
class Trace:
    raw: list[Detection] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    backgrounds_ms: list[float] = field(default_factory=list)
    groups: int = 0
    recognized: int = 0
    skipped_sfx: int = 0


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
        patches = printed.make_print_patches(rgb, [box for _, box, _ in band])
        for index, box, lines in band:
            block = blocks[index]
            patch = patches.get(box)
            if patch is not None:
                block.bg_type = "complex"
                block.bg_patch_base64 = patch.webp
                block.bg_color = patch.paper
                block.print_ink = patch.ink
                block.ink_color, block.outline_color = patch.style
                block.text_color = bg_blender.contrast_color(tuple(bytes.fromhex(patch.paper[1:])))
            elif block.bg_type == "complex":
                clean, lossless = bg_blender.restore_pixels(rgb, box)
                block.ink_color, block.outline_color = bg_blender.sample_style(
                    rgb, box, lines, clean
                )
                block.bg_patch_base64 = bg_blender.encode_repair(rgb, box, clean, lossless, ())
            else:
                block.ink_color, block.outline_color = bg_blender.sample_style(
                    rgb, box, lines, block.bg_color
                )
        if trace is not None:
            cost = (perf_counter() - start) * 1000 / len(band)
            for index, _, _ in band:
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

    def _recognize(
        self,
        rgb: np.ndarray,
        bubble: Bubble,
        lang: str,
        vertical_page: bool,
        ms: dict,
        frame: Box | None = None,
        paper_mask: paper.PaperMask | None = None,
    ):
        box = bubble.box
        auto_column = lang == "auto" and bubble.orientation == "vertical"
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
                if (
                    lang in ("zh-CN", "zh-TW")
                    and 0.4 < score < 0.8
                    and bubble.orientation == "horizontal"
                    and len(bubble.lines) == 1
                    and box.w > 1.8 * box.h
                    and re.fullmatch(r"[\u3400-\u9fff]{2,8}", text)
                ):
                    # A light-on-tone kanji sign is often more legible to
                    # the manga reader. Require agreement on its length and
                    # at least one character before changing scripts.
                    start = perf_counter()
                    other, prob = self.ja.recognize(
                        box.pad(2, rgb.shape[1], rgb.shape[0]).crop(rgb)
                    )
                    ms["japanese"] += (perf_counter() - start) * 1000
                    if (
                        prob >= 0.93
                        and len(other) == len(text)
                        and re.fullmatch(r"[\u3400-\u9fff]+", other)
                        and any(a == b for a, b in zip(other, text, strict=True))
                    ):
                        return other, prob, "ja"
            if lang != "ja":
                return text, score, lang
        start = perf_counter()
        # Use the paper around a short label. Stretching a tight vertical crop
        # to the recognizer's square input can turn a kanji into several kana.
        if frame:
            inset = max(1, round(frame.w * 0.05))
            space = max(2, frame.w // 3)
            crop_box = Box(
                min(frame.x1 + inset, box.x1),
                max(box.y1 - space, min(frame.y1 + inset, box.y1)),
                max(frame.x2 - inset, box.x2),
                min(box.y2 + space, max(frame.y2 - inset, box.y2)),
            )
        else:
            crop_box = bubble.japanese_crop().pad(2, rgb.shape[1], rgb.shape[0])
            ink = paper_mask.ink if paper_mask else None
            if ink is not None and ink.y2 > box.y2 + 3:
                crop_box = crop_box.union(ink.pad(2, rgb.shape[1], rgb.shape[0]))
        if bubble.paper_slice and bubble.bubble_box:
            mask, _, x, y = bubble.paper_slice
            h, w = mask.shape
            crop_box = Box(
                max(x, box.x1 - 2),
                max(y, box.y1 - 2),
                min(x + w, box.x2 + 2),
                min(y + h, box.y2 + 2),
            )
        crop = crop_box.crop(rgb)
        if bubble.bubble_box and bubble.orientation == "vertical":
            surface = None
            if paper_mask and paper_mask.field is not None:
                local = balloons._offset(crop_box, -paper_mask.x, -paper_mask.y)
                h, w = paper_mask.interior.shape
                if local.pad(0, w, h) == local and local.crop(paper_mask.interior).all():
                    surface = local.crop(paper_mask.field)
            crop = contrast_on_paper(crop, surface)
        passage = None if frame else read_upright_passage(rgb, bubble, self.ja.recognize)
        text, score = passage or self.ja.recognize(crop)
        if not passage and score < 0.91:
            text, score = reread_japanese(rgb, bubble, text, score, self.ja.recognize)
        ms["japanese"] += (perf_counter() - start) * 1000
        if (
            not (frame or bubble.bubble_box or passage)
            and bubble.orientation == "horizontal"
            and len(bubble.lines) == 1
            and 1.05 * box.h < box.w < 6 * box.h
            and score < 0.88
            and re.fullmatch(r"[\u3400-\u9fffぁ-ヺＡ-Ｚ]{2,6}", text)
        ):
            start = perf_counter()
            confirmed = self.ml.confirm_kanji_label(box.crop(rgb), text)
            ms["multilingual"] += (perf_counter() - start) * 1000
            if confirmed:
                text, score = confirmed
            else:
                # A shop sign or a free caption need not be axis aligned.
                # Confirm with two narrow readings before changing a glyph.
                line = bubble.lines[0]
                angle = small_text.geometry(line)
                if angle and 0.14 < abs(angle.slope) < 0.82 and line.box.w > 1.5 * angle.height:
                    start = perf_counter()
                    flat = small_text.straighten(rgb, line, angle, 0.97)
                    other, certainty = self.ja.recognize(flat)
                    if certainty > max(0.90, score + 0.06) and len(other) == len(text):
                        tight = small_text.straighten(rgb, line, angle, 0.85)
                        check, prob = self.ja.recognize(tight)
                        if check == other and prob >= 0.90:
                            text, score = other, min(certainty, prob)
                    ms["japanese"] += (perf_counter() - start) * 1000
        if auto_column:
            start = perf_counter()
            alternative = self.ml.vertical_alternative(rgb, bubble, text, score)
            ms["multilingual"] += (perf_counter() - start) * 1000
            if alternative:
                return alternative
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
        vertical_balloons = request.merge_boxes and request.source_lang in (
            "auto",
            "ja",
            "zh-CN",
            "zh-TW",
        )
        if vertical_balloons:
            pending, singles, patches = balloon_recovery.partition(rgb, raw, self.detector.detect)
        else:
            pending = raw
        groups, bands = _plan_groups(pending, rgb, request)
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
        if request.merge_boxes:
            parts = paper.refine_groups(rgb, groups, bands, vertical=vertical_balloons)
            if len(parts) != len(groups) or any(
                a is not b for a, b in zip(parts, groups, strict=True)
            ):
                groups = sort_bubbles(parts, request.reading_direction, request.source_lang)
        if vertical_balloons:
            groups = balloons.refine(rgb, groups, request.reading_direction, request.source_lang)
            groups = balloon_recovery.recover(
                rgb,
                groups,
                self.detector.detect,
                request.reading_direction,
                request.source_lang,
                patches,
            )
            if singles:
                groups = sort_bubbles(
                    groups + singles, request.reading_direction, request.source_lang
                )
            groups = balloon_recovery.short_replies(
                rgb, groups, self.detector.detect, request.reading_direction, request.source_lang
            )
        if request.merge_boxes:
            groups = joined_dialogue.refine(
                rgb, groups, bands, request.reading_direction, request.source_lang
            )
            groups = contact.separate(
                rgb, groups, bands, request.reading_direction, request.source_lang
            )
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
        interiors = []
        labels = []
        unframed = []
        if trace is not None:
            trace.groups = len(groups)
            trace.recognized = trace.skipped_sfx = 0
        consumed = set()
        for group_no, bubble in enumerate(groups):
            if group_no in consumed:
                continue
            frame = None
            if (
                not bubble.bubble_box
                and request.source_lang in ("ja", "zh-CN", "zh-TW", "auto")
                and bubble.box not in bands
            ):
                frame = column_frame(rgb, bubble.box)
                if frame is not None and bubble.orientation != "vertical":
                    bubble = Bubble(bubble.box, bubble.lines, "vertical")
            on_paper = bubble.box in bands
            if (
                request.merge_boxes
                and not (on_paper or frame)
                and request.source_lang in ("ja", "zh-CN", "zh-TW", "auto")
            ):
                contact.recover_first_stroke(rgb, bubble)
            if (
                request.merge_boxes
                and not (on_paper or frame or bubble.bubble_box)
                and len(bubble.lines) == 1
                and small_text.waveform(rgb, bubble.box)
            ):
                continue
            paper_mask = None
            if bubble.paper_slice and bubble.bubble_box and request.include_bg_info:
                _, paper_mask = paper.typeset(rgb, bubble)
            elif (
                request.merge_boxes
                and request.include_bg_info
                and bubble.orientation == "vertical"
                and not (frame or bubble.bubble_box or on_paper)
            ):
                layout_start = perf_counter()
                bubble.bubble_box, paper_mask = paper.typeset(rgb, bubble)
                ms["merge"] += (perf_counter() - layout_start) * 1000
            text, score, lang = self._recognize(
                rgb,
                bubble,
                request.source_lang,
                vertical_page,
                ms,
                frame,
                paper_mask,
            )
            if not text:
                continue
            if (
                request.merge_boxes
                and lang == "ja"
                and text.startswith("月")
                and not (frame or bubble.bubble_box or on_paper or bubble.paper_slice)
                and bubble.orientation == "vertical"
                and len(bubble.lines) == 1
            ):
                check = perf_counter()
                following = (
                    (j, groups[j])
                    for j in range(group_no + 1, len(groups))
                    if j not in consumed and groups[j].box not in bands
                )
                date = complete_vertical_date(rgb, bubble.box, text, following, self.ja.recognize)
                ms["japanese"] += (perf_counter() - check) * 1000
                if date:
                    other, combined, text, score = date
                    consumed.add(other)
                    bubble.box = combined
                    bubble.lines = [Detection(combined, bubble.score)]
                    if trace is not None:
                        trace.groups -= 1
            if (
                paragraphs
                and score < 0.20
                and len(text.strip()) == 1
                and small_text.stray_mark(bubble.box, paragraphs)
            ):
                continue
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
                lang == "ja"
                and bubble.orientation == "vertical"
                and not (frame or bubble.bubble_box or on_paper)
            ):
                region = passage_bounds(rgb, bubble, groups)
            if (
                lang == "en"
                and not on_paper
                and bubble.orientation == "horizontal"
                and text.endswith(("-", "–", "—"))
            ):
                region = slanted.include_dash(rgb, bubble)
            margin = (
                balloons.erase_margin(region)
                if bubble.bubble_box
                else max(5, min(10, thickness // 10))
            )
            box = bubble.erase_box or region.pad(margin, width, height)
            if (
                request.merge_boxes
                and request.include_bg_info
                and bubble.orientation == "horizontal"
                and not (
                    frame or bubble.bubble_box or on_paper or lettering or bubble.inclined_paragraph
                )
            ):
                bubble.bubble_box, paper_mask = paper.typeset(rgb, bubble)
            if paper_mask is not None:
                # Include a detached terminal mark, never the outline around it.
                box = paper_mask.ink.pad(max(5, margin), width, height)
                if paper_mask.exclamations and not text.rstrip().endswith(("!", "！")):
                    point = "！" if lang in ("ja", "zh-CN", "zh-TW") else "!"
                    text += point * paper_mask.exclamations
            if lettering is not None:
                box = lettering.frame
            # The small final stop in vertical Japanese often lies just beyond
            # the last detected character. Keep it inside the opaque mask.
            if (
                not bubble.bubble_box
                and lang == "ja"
                and bubble.orientation == "vertical"
                and text.endswith(("。", "、"))
            ):
                extra = min(6, min(box.w, box.h) // 16)
                box = box._replace(y2=min(height, box.y2 + extra))
            if frame:
                box = Box(
                    max(frame.x1, box.x1),
                    max(frame.y1, box.y1),
                    min(frame.x2, box.x2),
                    min(frame.y2, box.y2),
                )
            if (
                request.merge_boxes
                and not (on_paper or frame or bubble.bubble_box or lettering)
                and small_text.unlikely_reading(rgb, region, text, confidence)
            ):
                ms["background"] += (perf_counter() - bg_start) * 1000
                continue
            if trace is not None:
                trace.recognized += 1
            bg = bg_blender.classify(rgb, box)
            clipped = None
            if paper_mask is not None and request.include_bg_patch:
                # A transparent contour cannot be rescaled by a few pixels
                # on export without leaving strokes or covering the rim.
                # Keep solid fills on their original, conservative bounds.
                clipped = paper.eraser(paper_mask, box, bg.kind == "complex", rgb=rgb)
                if clipped is not None and max(height, width) > 1000:
                    aligned = _aligned_patch(box, width, height)
                    if aligned != box:
                        box = aligned
                        clipped = paper.eraser(paper_mask, box, True, rgb=rgb)
            candidate = (request.merge_boxes and bubble.display_sound and not on_paper) or (
                not (on_paper or frame or bubble.bubble_box)
                and is_sfx(bubble, text, confidence, bg.kind == "complex")
            )
            skip = request.skip_sfx and candidate
            patch = None
            style = TextStyle()
            if on_paper:
                # Snap to the same pixel boundaries the browser reconstructs.
                y1, x1, y2, x2 = normalize(box, width, height)
                frame = Box(
                    round(x1 * width / 1000),
                    round(y1 * height / 1000),
                    round(x2 * width / 1000),
                    round(y2 * height / 1000),
                )
                printed_rows.setdefault(bands[bubble.box], []).append(
                    (len(blocks), frame, bubble.lines)
                )
            elif clipped is not None and not skip:
                alpha, color = clipped
                style = bg_blender.sample_style(rgb, box, bubble.lines, color, alpha)
                bg, patch = bg_blender.paper_patch(*clipped)
                erased.append(box)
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
                if request.merge_boxes and not (
                    frame or bubble.bubble_box or lettering or bubble.inclined_paragraph
                ):
                    # A later group may supply a foreground balloon or effect
                    # to protect. Delay the eraser, preserving reading order.
                    unframed.append((len(blocks), box, bubble, use_rows, slope, len(erased)))
                else:
                    clean, lossless = bg_blender.restore_pixels(
                        rgb,
                        box,
                        slope=slope,
                        group=bubble if use_rows else None,
                        lettering=lettering,
                        inside_balloon=bubble.bubble_box is not None and bubble.erase_box == box,
                    )
                    style = bg_blender.sample_style(rgb, box, bubble.lines, clean)
                    patch = bg_blender.encode_repair(rgb, box, clean, lossless, erased)
                erased.append(box)
            elif request.include_bg_info and not skip:
                # A metadata-only request needs no inpainting or image encoding.
                style = bg_blender.sample_style(rgb, box, bubble.lines, bg.color)
            duration = (perf_counter() - bg_start) * 1000
            ms["background"] += duration
            if skip:
                if trace is not None:
                    trace.skipped_sfx += 1
                continue
            index = len(blocks)
            normalized = normalize(box, width, height)
            blocks.append(
                Block(
                    id=index,
                    reading_order=index,
                    text=text,
                    box_2d=normalized,
                    label_box_2d=normalize(frame, width, height) if frame else None,
                    bubble_box_2d=_visible_room(bubble.bubble_box, normalized, width, height),
                    orientation=bubble.orientation,
                    confidence=confidence,
                    detected_lang=lang,
                    is_sfx_candidate=candidate,
                    bg_type=bg.kind if request.include_bg_info else None,
                    bg_color=bg.color if request.include_bg_info else None,
                    text_color=bg.text_color if request.include_bg_info else None,
                    ink_color=style.ink_color if request.include_bg_info else None,
                    outline_color=style.outline_color if request.include_bg_info else None,
                    bg_patch_base64=patch,
                )
            )
            if request.include_bg_info and request.include_bg_patch:
                if paper_mask is not None:
                    mask = paper_mask.interior
                    x, y = paper_mask.x, paper_mask.y
                    interiors.append((Box(x, y, x + mask.shape[1], y + mask.shape[0]), mask))
                elif (
                    bubble.orientation == "horizontal"
                    and not (frame or bubble.bubble_box or on_paper or lettering or skip)
                    and (bg.kind == "solid" or 2 <= len(bubble.lines) <= 8)
                ):
                    labels.append((blocks[-1], box, region, bubble.lines))
            if trace is not None:
                trace.boxes.append(box)
                trace.backgrounds_ms.append(duration)
        if interiors and labels:
            # Contact with another balloon is independent of reading order.
            # Clip the sign after both foreground and background are known.
            bg_start = perf_counter()
            for block, box, source, lines in labels:
                if block.bg_type == "solid":
                    result = paper.clip_label(box, source, interiors)
                    if result is None:
                        continue
                    room, alpha = result
                    color = np.frombuffer(bytes.fromhex(block.bg_color[1:]), dtype=np.uint8)
                else:
                    plate = paper.dark_sign(rgb, box, source, interiors)
                    if plate is None:
                        continue
                    room, alpha, color = plate
                block.ink_color, block.outline_color = bg_blender.sample_style(
                    rgb, box, lines, color, alpha
                )
                bg, block.bg_patch_base64 = bg_blender.paper_patch(alpha, color)
                block.bg_type = bg.kind
                block.bg_color = bg.color
                block.text_color = bg.text_color
                block.bubble_box_2d = normalize(room, width, height)
            ms["background"] += (perf_counter() - bg_start) * 1000
        if consumed:
            groups = [b for j, b in enumerate(groups) if j not in consumed]
        for index, box, bubble, use_rows, slope, prior in unframed:
            block = blocks[index]
            if block.bg_patch_base64:
                continue
            bg_start = perf_counter()
            scene.erase(
                block,
                rgb,
                box,
                bubble,
                interiors,
                groups,
                use_rows=use_rows,
                slope=slope,
                prior=erased[:prior],
            )
            duration = (perf_counter() - bg_start) * 1000
            ms["background"] += duration
            if trace is not None:
                trace.backgrounds_ms[index] += duration
        if request.source_lang == "auto":
            page_script(blocks)
        if printed_rows:
            bg_start = perf_counter()
            _finish_printed_rows(rgb, printed_rows, blocks, trace)
            ms["background"] += (perf_counter() - bg_start) * 1000
        ms["total"] = (perf_counter() - start) * 1000
        if trace is not None:
            trace.raw = raw + [line for group in paragraphs for line in group.lines]
            trace.timings = ms
        return OCRResponse(blocks=blocks, elapsed_ms=round(ms["total"]))

    # Both entry points run the same detector, readers and background processing.
    process = run
