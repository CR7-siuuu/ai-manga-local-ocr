"""Non-neural background sampling and text removal. All arrays are RGB."""

import base64
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from app.ocr.detector import Box


@dataclass(frozen=True)
class Background:
    kind: Literal["solid", "complex"]
    color: str
    text_color: str


def contrast_color(rgb) -> str:
    srgb = np.asarray(rgb, dtype=float) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    black = (luminance + 0.05) / 0.05
    white = 1.05 / (luminance + 0.05)
    return "#000000" if black >= white else "#ffffff"


def classify(rgb: np.ndarray, box: Box) -> Background:
    x1, y1, x2, y2 = box
    left, top, right, bottom = box.pad(4, rgb.shape[1], rgb.shape[0])
    sides = (
        rgb[top:y1, left:right],
        rgb[y2:bottom, left:right],
        rgb[y1:y2, left:x1],
        rgb[y1:y2, x2:right],
    )
    ring = np.concatenate([s.reshape(-1, 3) for s in sides])
    if not len(ring):
        roi = box.crop(rgb)
        ring = np.concatenate([roi[0], roi[-1], roi[:, 0], roi[:, -1]])
    median = np.median(ring, axis=0).astype(int)
    # Trim isolated ink tips before computing the per-channel spread.
    lo, hi = np.percentile(ring, [3, 97], axis=0)
    kind = "solid" if np.clip(ring, lo, hi).std(axis=0).max() < 13 else "complex"
    return Background(kind, "#{:02x}{:02x}{:02x}".format(*median), contrast_color(median))


def make_patch(rgb: np.ndarray, box: Box) -> str:
    padded = box.pad(10, rgb.shape[1], rgb.shape[0])
    roi = padded.crop(rgb)
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    x, y = box.x1 - padded.x1, box.y1 - padded.y1
    local = Box(x, y, x + box.w, y + box.h)
    inside = local.crop(gray)
    ring = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    # A pronounced new histogram peak inside the box is typically the ink color.
    # Comparing against the ring prevents a sky or panel fill from becoming the mask.
    delta = (
        np.bincount(inside.ravel(), minlength=256) / inside.size
        - np.bincount(ring, minlength=256) / ring.size
    )
    ink = int(delta.argmax())
    distance = abs(ink - np.median(ring))
    if delta[ink] > 0.06 and distance > 32:
        tolerance = max(10, int(distance * 0.23))
        mask = cv2.inRange(gray, ink - tolerance, ink + tolerance)
    else:
        # Textured ink: find narrow strokes of either polarity on the local gradient.
        size = min(41, max(13, (min(box.w, box.h) // 2) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        light = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        _, mask = cv2.threshold(cv2.max(dark, light), 38, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    clipped = np.zeros_like(mask)
    local.crop(clipped)[:] = local.crop(mask)
    clean = cv2.inpaint(roi, clipped, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    bgr = cv2.cvtColor(local.crop(clean), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, 85])
    if not ok:
        raise RuntimeError("WebP encoding failed")
    return "data:image/webp;base64," + base64.b64encode(encoded).decode("ascii")
