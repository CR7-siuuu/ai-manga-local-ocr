"""Vertical tiling and seam reconciliation in original page coordinates."""

from collections.abc import Callable, Iterator

import numpy as np

from app.config import Settings
from app.ocr.detector import Box, Detection


def slice_ranges(width: int, height: int, cfg: Settings) -> Iterator[tuple[int, int]]:
    if height <= cfg.slice_threshold and height / width <= cfg.slice_ratio:
        yield 0, height
        return
    start = 0
    while start < height:
        end = min(height, start + cfg.slice_height)
        yield start, end
        if end == height:
            break
        start = end - cfg.overlap


def _same_line(a: Box, b: Box) -> bool:
    dx = min(a.x2, b.x2) - max(a.x1, b.x1)
    dy = min(a.y2, b.y2) - max(a.y1, b.y1)
    return dx >= 0.65 * min(a.w, b.w) and dy >= 0.5 * min(a.h, b.h)


def detect_page(rgb: np.ndarray, detect: Callable, cfg: Settings) -> list[Detection]:
    height, width = rgb.shape[:2]
    result: list[Detection] = []
    previous_end = 0
    for start, end in slice_ranges(width, height, cfg):
        # Compare only with earlier tiles. Adjacent lines within this tile are distinct.
        candidates = [i for i, d in enumerate(result) if d.box.y2 >= start]
        current = []
        for local in detect(rgb[start:end]):
            x1, y1, x2, y2 = local.box
            box = Box(x1, y1 + start, x2, y2 + start)
            item = Detection(box, local.score, tuple((x, y + start) for x, y in local.polygon))
            if box.y1 < previous_end:
                for i in candidates:
                    old = result[i]
                    a = old.box
                    clipped_bottom = a.y2 >= previous_end - 6
                    clipped_top = box.y1 <= start + 6
                    # A long vertical column can exceed the entire overlap.
                    spans_cut = (
                        clipped_top
                        and clipped_bottom
                        and a.y1 < start
                        and box.y2 > previous_end
                        and min(a.x2, box.x2) - max(a.x1, box.x1) >= 0.7 * max(a.w, box.w)
                    )
                    if spans_cut:
                        result[i] = Detection(a.union(box), max(old.score, item.score))
                        break
                    if _same_line(a, box):
                        if (not clipped_top, item.score) > (not clipped_bottom, old.score):
                            result[i] = item
                        break
                else:
                    current.append(item)
            else:
                current.append(item)
        result.extend(current)
        previous_end = end
    return result
