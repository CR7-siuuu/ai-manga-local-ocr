"""Find the usable paper in narrow and joined vertical speech balloons."""

import cv2
import numpy as np

from app.ocr.balloon_rank import predict
from app.ocr.detector import Box
from app.ocr.labels import column_frame
from app.ocr.merger import Bubble, sort_bubbles


def _paper(rgb, box, *, wider=False):
    # Restrict connected-component analysis to a local window. A clipped
    # contour (including the blank page itself) cannot establish a safe area.
    window = box.pad(round((3.5 if wider else 1.5) * box.h), rgb.shape[1], rgb.shape[0])
    if window.w * window.h > 2_000_000:
        # On a full page the padding alone can exceed the work budget.
        window = box.pad(256, rgb.shape[1], rgb.shape[0])
    if window.w * window.h > 2_000_000:
        return None
    plane = window.crop(rgb)[:, :, 1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (plane > 180).astype(np.uint8), connectivity=4
    )
    # Tight detections of bold characters can be mostly strokes. Sample a
    # small margin too, but require a single connected region to dominate.
    sample = box.pad(max(5, min(12, box.w // 8)), rgb.shape[1], rgb.shape[0])
    x, y = sample.x1 - window.x1, sample.y1 - window.y1
    votes = np.bincount(labels[y : y + sample.h, x : x + sample.w].ravel())
    if len(votes) <= 1:
        return None
    coverage = votes[1:].max() / (sample.w * sample.h)
    if coverage < 0.42:
        return None
    index = votes[1:].argmax() + 1
    left, top, w, h, area = map(int, stats[index])
    if left == 0 or top == 0 or left + w == window.w or top + h == window.h:
        return None
    if not (1.05 * w <= h <= (6 if wider else 3) * box.h and area >= w * h * 0.5 and w >= 16):
        return None
    sheet = labels[top : top + h, left : left + w] == index
    tone = plane[top : top + h, left : left + w]
    if np.mean(tone[sheet] >= 235) < 0.86:
        return None
    contours, _ = cv2.findContours(
        sheet.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    inside = np.zeros_like(tone)
    cv2.drawContours(inside, contours, -1, 1, cv2.FILLED)
    # Only enclosed holes in the paper count as ink, never its outline.
    ink = (inside != 0) & (tone < 172)
    return inside, ink, left + window.x1, top + window.y1, coverage


def _bounds(ink, start, end):
    x, y, w, h = cv2.boundingRect(ink[:, start:end].astype(np.uint8))
    return Box(start + x, y, start + x + w, y + h)


def _indented(edge, outer, other, height):
    # A convex oval stays above the chord joining the two arcs. A step
    # dips below it. Measure from the outside edge toward the other lobe.
    a = outer.x1 if outer.x1 < other.x1 else outer.x2 - 1
    b = (other.x1 + other.x2) // 2
    if edge[a] - edge[b] < 0.14 * height:
        return False
    lo, hi = sorted((a, b))
    chord = np.linspace(edge[lo], edge[hi], hi - lo + 1)
    return (edge[lo : hi + 1] - chord).max() >= 0.045 * height


def _split(paper, ink, require_both=False):
    # Two lobes have a persistent gap in the ink, offset baselines AND a
    # corresponding step in the outline. Uneven columns alone are common.
    h, w = paper.shape
    columns = np.flatnonzero(ink.any(axis=0))
    for i in np.flatnonzero(np.diff(columns) > max(3, w * 0.02)):
        cut = int(columns[i] + columns[i + 1] + 1) // 2
        left, right = _bounds(ink, 0, cut), _bounds(ink, cut, w)
        if min(left.h, right.h) < 0.33 * h or min(left.w, right.w) < 0.065 * w:
            continue
        low, high = sorted((left, right), key=lambda b: -b.y1)
        if low.y1 - high.y1 < 0.17 * h or low.y2 - high.y2 < 0.08 * h:
            continue
        if not _indented(paper.argmax(axis=0), low, high, h):
            continue
        gap = right.x1 - left.x2
        if gap < max(erase_margin(left), erase_margin(right)):
            continue
        # Interlocking lobes can have very little space between the two
        # columns. Require the opposite indentation at the bottom as well.
        narrow = gap + 1 <= w * 0.055
        if (require_both or narrow) and not _indented(paper[::-1].argmax(axis=0), high, low, h):
            continue
        # Give a narrow single column a little more of the shared gap.
        shift = (right.x1 - left.x2) // 4
        if left.w * 1.5 < right.w:
            cut += shift
        elif right.w * 1.5 < left.w:
            cut -= shift
        return [(left, 0, cut), (right, cut, w)]
    return []


def _column_span(paper, ink):
    column = np.flatnonzero(paper[:, (ink.x1 + ink.x2) // 2])
    if not len(column):
        return None
    return int(column[0]), int(column[-1]) + 1


def _room(paper, ink, start, end, half_height=None):
    # Intersect horizontal scanlines through the middle of this lobe.
    # This excludes both tapered ends and the protruding speech tail.
    span = _column_span(paper, ink)
    if not span:
        return None
    top, bottom = span
    inset = round(0.18 * (bottom - top))
    if half_height is not None:
        inset = max(inset, (bottom - top + 1) // 2 - half_height)
        start, end = 0, paper.shape[1]
    y1, y2 = top + inset, bottom - inset
    span = paper[y1:y2, start:end].all(axis=0)
    # A serrated outline can leave small disconnected slivers. Only the
    # continuous stretch of paper containing this text can hold the result.
    center = (ink.x1 + ink.x2) // 2 - start
    if not 0 <= center < len(span) or not span[center]:
        return None
    breaks = np.flatnonzero(np.diff(np.r_[False, span, False]))
    index = breaks.searchsorted(center, side="right")
    left, right = map(int, breaks[index - 1 : index + 1])
    pad = max(2, round(0.045 * (right - left)))
    if right - left - 2 * pad < max(10, 0.68 * ink.w):
        return None
    return Box(start + left + pad, y1, start + right - pad, y2)


def _stacked_rooms(paper, parts):
    # Erase upright columns side by side, but typeset a deep step as two
    # non-overlapping rows. Intersecting scanlines still excludes the tail.
    h, w = paper.shape
    if len(parts) != 2 or h < 2 * w:
        return None
    spans = [_column_span(paper, part[0]) for part in parts]
    if not all(spans):
        return None
    distance = abs(sum(spans[0]) - sum(spans[1])) // 2
    if distance < h / 3:
        return None
    half = distance // 2 - max(2, w // 50)
    rooms = [_room(paper, *part, half) for part in parts]
    return rooms if all(rooms) else None


def _offset(box, x, y):
    return Box(box.x1 + x, box.y1 + y, box.x2 + x, box.y2 + y)


def _row_rooms(paper, parts):
    rooms = []
    for bounds, start, end in parts:
        band = paper[start:end]
        room = _room(band, _offset(bounds, 0, -start), 0, paper.shape[1])
        if room is None:
            return None
        rooms.append(_offset(room, 0, start))
    return rooms


def erase_margin(ink):
    return max(3, min(8, ink.w // 12))


def _trailing_dots(ink, last):
    """Check for at least three closely spaced, aligned dots below a column."""
    height, width = ink.shape
    if last >= height - height // 10:
        return False
    tail = ink[max(0, last - height // 40) :]
    _, _, stats, centers = cv2.connectedComponentsWithStats(tail.astype(np.uint8))
    dots = [
        center
        for (_, y, w, h, area), center in zip(stats[1:], centers[1:], strict=True)
        if y > 0 and 2 <= area and max(w, h) <= width * 0.08 and min(w, h) >= 0.5 * max(w, h)
    ]
    if not 3 <= len(dots) <= 8:
        return False
    xs, ys = np.array(dots).T
    return np.ptp(xs) < width * 0.045 and np.diff(np.sort(ys)).max() < height * 0.08


def _refine(rgb, group):
    box = group.box
    if group.orientation != "vertical" or box.h < 30 or box.h < 0.7 * box.w:
        return None
    found = _paper(rgb, box)
    # A detector can return a separate box for each short lobe. Allow more
    # paper around it only for a confident pair, never for a single crop.
    wider = found is None
    if wider and box.h <= 320:
        found = _paper(rgb, box, wider=True)
    if found is None:
        return None
    paper, ink, x, y, coverage = found
    h, w = ink.shape
    # With a deep step both empty corners count against coverage of the
    # enclosing rectangle. Allow this only when both shoulders are visible.
    choice = predict(paper, ink)
    if (wider or box.h < box.w) and not choice:
        return None
    rows = bool(choice and choice.axis)
    if choice:
        gap = choice.second.y1 - choice.first.y2 if rows else choice.second.x1 - choice.first.x2
        if gap < max(erase_margin(choice.first), erase_margin(choice.second)):
            return None
        parts = [(choice.first, 0, choice.cut), (choice.second, choice.cut, h if rows else w)]
    else:
        parts = _split(paper, ink, require_both=coverage < 0.55)
    if not parts:
        # A single narrow balloon can end in loosely spaced punctuation.
        # Never pull unrelated columns or a second paragraph into the crop.
        if coverage < 0.55 or column_frame(rgb, box) is not None:
            return None
        if h < 2 * w and (h < 1.5 * w or not _trailing_dots(ink, box.y2 - y)):
            return None
        bounds = _bounds(ink, 0, w)
        if (
            bounds.x1 + x < box.x1 - 0.09 * w
            or bounds.x2 + x > box.x2 + 0.09 * w
            or bounds.y1 + y < box.y1 - 0.08 * h
            or bounds.y2 + y > box.y2 + 0.40 * h
        ):
            return None
        # Only allow a narrow run of ink such as a trailing ellipsis or
        # question mark to continue below the last recognized glyph.
        suffix = ink[box.y2 - y + max(2, h // 22) :]
        xs = np.flatnonzero(suffix.any(axis=0))
        if len(xs) and xs[-1] - xs[0] > w * 0.32:
            return None
        parts = [(bounds, 0, w)]
    stacked = _row_rooms(paper, parts) if rows else _stacked_rooms(paper, parts)
    if rows and stacked is None:
        return None
    result = []
    for index, (bounds, start, end) in enumerate(parts):
        lines = [
            d
            for d in group.lines
            if start
            <= ((d.box.y1 + d.box.y2) / 2 - y if rows else (d.box.x1 + d.box.x2) / 2 - x)
            < end
        ]
        if not lines:
            continue
        if bounds.w < 5 or bounds.h < (0.12 if choice else 0.32) * h:
            return None
        # The eraser must be entirely inside the contour. A protruding
        # corner or an unrelated ink island is reason to keep the old crop.
        pad = erase_margin(bounds)
        margin = bounds.pad(pad, w, h)
        if (
            margin.w < bounds.w + pad * 2
            or margin.h < bounds.h + pad * 2
            or not margin.crop(paper).all()
        ):
            return None
        room = stacked[index] if stacked else _room(paper, bounds, start, end)
        if not room:
            return None
        crop = _offset(bounds, x, y)
        if min(crop.x2, box.x2) <= max(crop.x1, box.x1) or min(crop.y2, box.y2) <= max(
            crop.y1, box.y1
        ):
            return None
        result.append(Bubble(crop, lines, "vertical", bubble_box=_offset(room, x, y)))
    return result or None


def refine(rgb, groups, direction, lang):
    refined = []
    bounded = {}
    for group in groups:
        parts = _refine(rgb, group)
        if not parts:
            refined.append(group)
            continue
        for part in parts:
            # Multiple detection groups can describe the same lobe. The
            # ink rectangle is measured on the entire paper, not per line.
            if part.box not in bounded:
                bounded[part.box] = part
                refined.append(part)
            else:
                prior = bounded[part.box]
                prior.lines = sorted(
                    set(prior.lines + part.lines), key=lambda d: (-d.box.x2, d.box.y1)
                )
    if not bounded:
        return refined

    # On a large page DB may also group the tops of several upright columns
    # as horizontal rows. The paired crops already include all ink inside
    # each lobe. Keep any group that extends beyond the detector margin.
    def covered(group):
        if group.bubble_box or group.orientation != "horizontal":
            return False
        for part in bounded.values():
            area = part.box.pad(max(3, part.box.w // 9), rgb.shape[1], rgb.shape[0])
            if area.union(group.box) == area:
                return True
        return False

    return sort_bubbles([g for g in refined if not covered(g)], direction, lang)
