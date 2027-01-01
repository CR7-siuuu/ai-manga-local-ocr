"""Recognize rows on shaded, textured paper and rebuild the printed area once per band."""

import base64
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from app.ocr.bg_blender import spread_color
from app.ocr.detector import Box
from app.ocr.merger import Bubble
from app.ocr.text_color import TextStyle, extract_text_style

# Bound the connected-component and float-pyramid workspaces per group.
_MAX_AREA = 1_500_000


@dataclass(frozen=True)
class PrintPatch:
    webp: str
    paper: str
    ink: str
    style: TextStyle


def _paper_sample(pixels):
    light = pixels.mean(axis=1)
    return np.median(pixels[light >= np.percentile(light, 62)], axis=0)


def _shade_and_error(rgb, paper):
    # A shadow scales the paper's RGB channels together. Colored ink changes
    # their proportions, even when its luminance matches a shaded crease.
    strength = (rgb @ paper) / max(1.0, float(paper @ paper))
    error = np.abs(rgb - strength[..., None] * paper).max(axis=-1)
    return strength, error


def _row_paper(row):
    step = max(2, int(np.ceil(np.sqrt(row.shape[0] * row.shape[1] / 24000))))
    sample = row[::step, ::step].astype(np.float32)
    pixels = sample.reshape(-1, 3)
    paper = _paper_sample(pixels)
    if paper.mean() < 140:
        return None
    shade, error = _shade_and_error(sample, paper)
    bare = (shade > 0.63) & (error < 25)
    # Require both paper and a separate population of dark or colored strokes.
    if bare.mean() < 0.46 or np.mean((shade < 0.52) | (error > 40)) < 0.045:
        return None
    # Reject flat balloons, smooth gradients and the edges of the letters.
    clean = cv2.erode(bare.astype(np.uint8), None) > 0
    if np.count_nonzero(clean) < 48:
        return None
    gray = cv2.cvtColor(row, cv2.COLOR_RGB2GRAY)
    if np.ptp(np.percentile(gray[::step, ::step][clean], [10, 90])) < 15:
        return None
    detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1.2))
    if np.mean(detail[::step, ::step][clean] > 1) < 0.14:
        return None
    return paper / paper.mean()


def is_printed_band(rgb: np.ndarray, group: Bubble) -> bool:
    """Decide locally. Do not switch a whole comic page because it has a sign."""
    if group.orientation != "horizontal" or not 2 <= len(group.lines) <= 32:
        return False
    if (group.box.w + 52) * (group.box.h + 52) > _MAX_AREA:
        return False
    boxes = sorted((line.box for line in group.lines), key=lambda b: b.y1)
    if any(b.h < 14 or b.w < max(2.6 * b.h, 0.28 * rgb.shape[1]) for b in boxes):
        return False
    for a, b in pairwise(boxes):
        overlap = min(a.x2, b.x2) - max(a.x1, b.x1)
        if overlap < 0.65 * min(a.w, b.w) or a.y2 - b.y1 > 0.45 * min(a.h, b.h):
            return False
    colors = []
    for b in boxes:
        paper = _row_paper(b.crop(rgb))
        if paper is None:
            return False
        colors.append(paper)
    return bool(np.ptp(colors, axis=0).max() < 0.16)


def _print_mask(art, lines):
    area = np.zeros(art.shape[:2], np.uint8)
    for line in lines:
        line.crop(area)[:] = 1
    sample = art[::4, ::4][area[::4, ::4] != 0].astype(np.float32)
    if len(sample) < 24:
        return None
    paper = _paper_sample(sample)
    gray = cv2.cvtColor(art, cv2.COLOR_RGB2GRAY)
    _, error = _shade_and_error(art.astype(np.float32), paper)
    dark = gray < max(65, paper.mean() * 0.51)
    seed = (dark | ((error > 35) & (gray < paper.mean() * 0.9))).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
    external = np.bincount(labels[area == 0], minlength=count)
    # Ignore a tape edge, border or inset photograph crossing the padded box.
    active = np.zeros(count, bool)
    for line in lines:
        margin = round(0.19 * line.h)
        active[line.crop(labels)[margin:-margin]] = True
    keep = active & (stats[:, cv2.CC_STAT_AREA] > 3) & (external < 8)
    keep[0] = False
    ink = keep[labels].astype(np.uint8)
    if any(not 0.012 < b.crop(ink).mean() < 0.67 for b in lines):
        return None
    radius = min(3, max(1, round(min(b.h for b in lines) * 0.04)))
    size = 2 * radius + 1
    mask = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) & area
    top, bottom = lines[0], lines[-1]
    mask[: top.y1 + round(top.h * 0.09)] = 0
    mask[bottom.y2 - round(bottom.h * 0.09) :] = 0
    good = (cv2.dilate(seed, None, iterations=radius) == 0) & (area != 0)
    if good.sum() < 0.18 * area.sum():
        return None
    return ink, mask, good


def _hex(pixels):
    return "#" + bytes(np.median(pixels, axis=0).astype(np.uint8)).hex()


def make_print_patches(rgb: np.ndarray, boxes: list[Box]) -> dict[Box, PrintPatch]:
    """Clean adjacent rows together. Overlapping padding must not repaint a neighbor."""
    if not boxes:
        return {}
    boxes = sorted(boxes, key=lambda b: b.y1)
    region = boxes[0]
    for box in boxes[1:]:
        region = region.union(box)
    region = region.pad(16, rgb.shape[1], rgb.shape[0])
    if region.w * region.h > _MAX_AREA:
        return {}
    art = region.crop(rgb)
    x, y, _, _ = region
    lines = [Box(a - x, b - y, c - x, d - y) for a, b, c, d in boxes]
    masks = _print_mask(art, lines)
    if masks is None:
        return {}
    ink, mask, good = masks
    base = spread_color(art, good.astype(np.float32), min_support=0.06)
    gray = cv2.cvtColor(art, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (7, 7), 1.3)
    strength = np.clip(np.percentile(np.abs(detail[good][::4]), 80), 1, 5)
    noise = np.random.default_rng(73).standard_normal(gray.shape, dtype=np.float32) * np.float32(
        strength
    )
    base += (noise * 0.8 + cv2.GaussianBlur(noise, (7, 7), 1.4) * 1.9)[:, :, None]
    clean = np.rint(base).clip(0, 255).astype(np.uint8)
    result = {}
    for box, line in zip(boxes, lines, strict=True):
        style = extract_text_style(line.crop(art), line.crop(clean), line.crop(mask))
        # Transparent WebP leaves all other pixels in the original photograph intact.
        patch = cv2.cvtColor(line.crop(clean), cv2.COLOR_RGB2BGRA)
        patch[:, :, 3] = line.crop(mask) * 255
        ok, encoded = cv2.imencode(".webp", patch, [cv2.IMWRITE_WEBP_QUALITY, 96])
        if not ok:
            raise RuntimeError("WebP encoding failed")
        core = line.crop(ink) != 0
        core[: round(line.h * 0.14)] = False
        core[line.h - round(line.h * 0.14) :] = False
        if core.sum() < 12:
            return {}
        result[box] = PrintPatch(
            "data:image/webp;base64," + base64.b64encode(encoded).decode("ascii"),
            _hex(line.crop(clean)[::3, ::3].reshape(-1, 3)),
            _hex(line.crop(art)[core][::3]),
            style,
        )
    return result
