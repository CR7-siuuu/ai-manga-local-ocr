"""Assign detected text to the correct side of a balloon rim before recognition."""

from functools import reduce
from itertools import pairwise

import cv2
import numpy as np

from app.ocr import balloons, paper
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble, sort_bubbles


def _tints(rgb, box):
    """Offer flat colored peaks only when the box contains contrasting ink."""
    window = box.pad(min(16, max(4, min(box.w, box.h) // 2)), rgb.shape[1], rgb.shape[0])
    sample = window.crop(rgb)[:: max(1, window.h // 72), :: max(1, window.w // 72)]
    # Separate equi-luminant colors. An illustration behind the speech
    # balloon may be as dark as the paper itself.
    r, g, b = cv2.split(sample.astype(np.uint16) >> 4)
    bins = (r * 256 + g * 16 + b).ravel()
    counts = np.bincount(bins)
    values = sample.reshape(-1, 3)
    for _ in range(3):
        mode = int(counts.argmax())
        if counts[mode] < 0.075 * len(bins):
            return
        counts[mode] = 0
        color = np.median(values[bins == mode], axis=0)
        tone = float(color @ [0.299, 0.587, 0.114])
        if tone < 30 or tone > 168 or (np.ptp(color) < 11 and tone > 65):
            continue
        if np.mean(np.abs(values - color).max(axis=1) > 55) < 0.05:
            continue
        yield color, max(9, min(31, round((tone - 18) * 0.46)))


def _surfaces(rgb, box, *, reconnect=False, level=162, tint=None):
    # The full merged box is a poor seed when half the words are off paper.
    # Find bounded components occupying part of the box instead. Use a local
    # search so a large webtoon never needs an extra full-resolution label map.
    height, width = rgb.shape[:2]
    window = box.pad(min(310, max(165, box.w, box.h)), width, height)
    # If the last arc is only a few dozen pixels from the page edge,
    # include the actual crop instead of leaving an artificial open side.
    window = Box(
        0 if window.x1 < 64 else window.x1,
        0 if window.y1 < 64 else window.y1,
        width if width - window.x2 < 64 else window.x2,
        height if height - window.y2 < 64 else window.y2,
    )
    if window.w * window.h > 1_200_000:
        return
    gray = cv2.cvtColor(window.crop(rgb), cv2.COLOR_RGB2GRAY)
    local = balloons._offset(box, -window.x1, -window.y1)
    if tint is None:
        plane = (gray >= level).astype(np.uint8)
    else:
        center, radius = tint
        plane = cv2.inRange(window.crop(rgb), center - radius, center + radius)
    if reconnect:
        # An outlined word can bridge the rim and join the interior to the
        # exterior paper. Remove the narrow bridge before locating this arc.
        size = min(9, max(5, (min(box.w, box.h) // 6) | 1))
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        plane = cv2.morphologyEx(plane, cv2.MORPH_OPEN, brush)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(plane, connectivity=4)
    margin = min(16, max(4, min(box.w, box.h) // 3)) if reconnect else 0
    sample = local.pad(margin, window.w, window.h)
    support = np.bincount(sample.crop(labels).ravel(), minlength=n)
    x0, y0, widths, heights, sizes = stats.T
    possible = (
        (support > 0.055 * box.w * box.h)
        & (widths >= 30)
        & (heights >= 30)
        & (sizes > (0.23 if reconnect else 0.38) * widths * heights)
    )
    # A panel may crop *one* side of a balloon. Never treat the edge of
    # our temporary search window as a real cropped border.
    borders = (
        (x0 == 0).astype(int) + (y0 == 0) + (x0 + widths == window.w) + (y0 + heights == window.h)
    )
    possible &= borders <= 1
    if window.x1:
        possible &= x0 > 0
    if window.x2 < width:
        possible &= x0 + widths < window.w
    if window.y1:
        possible &= y0 > 0
    if window.y2 < height:
        possible &= y0 + heights < window.h
    possible = np.flatnonzero(possible)
    for k in possible[np.argsort(-support[possible])[:3]]:
        x, y, w, h, _ = map(int, stats[k])
        left, top = x + window.x1, y + window.y1
        field = (labels[y : y + h, x : x + w] == k).astype(np.uint8)
        tone = gray[y : y + h, x : x + w]
        color = int(np.median(tone[field != 0]))
        flat = cv2.inRange(tone, max(0, color - 14), min(255, color + 14))
        if cv2.countNonZero(flat & field) < 0.83 * sizes[k]:
            continue
        contours, _ = cv2.findContours(field, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        body = cv2.drawContours(np.zeros_like(field), contours, -1, 1, cv2.FILLED)
        if body.mean() < 0.42:
            continue
        if reconnect:
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            if cv2.contourArea(hull) > 1.65 * body.sum():
                continue
            body = cv2.fillConvexPoly(np.zeros_like(field), hull, 1)
        if body.mean() < 0.54:
            continue
        # Require an actual outline, not a smooth colour transition.
        padded = cv2.copyMakeBorder(body, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        edge = cv2.dilate(padded, None) - padded
        if borders[k]:
            around = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REPLICATE)[
                y : y + h + 2, x : x + w + 2
            ]
            if x == 0:
                edge[:, 0] = 0
            if y == 0:
                edge[0, :] = 0
            if x + w == window.w:
                edge[:, -1] = 0
            if y + h == window.h:
                edge[-1, :] = 0
        else:
            around = gray[y - 1 : y + h + 1, x - 1 : x + w + 1]
        rim = around < min(145, color - max(10, min(60, round(0.40 * color))))
        if tint is not None:
            rim |= around > color + 82
        if reconnect:
            # Opening can also hollow out the centre of an ordinary dense
            # paragraph. Require a real rim on both the overall perimeter
            # and the part of it away from the words.
            boundary = np.zeros_like(padded)
            area = balloons._offset(box, 1 - left, 1 - top).pad(margin // 2, w + 2, h + 2)
            area.crop(boundary)[:] = 1
            if np.mean(rim[edge > 0]) < 0.79 or np.mean((rim & (boundary == 0))[edge > 0]) < 0.70:
                continue
            body = cv2.erode(body, np.ones((3, 3), np.uint8), borderValue=0)
        elif np.mean(rim[edge > 0]) < (0.68 if tint is not None or borders[k] else 0.55):
            continue
        if not reconnect and (tint is not None or borders[k]):
            # Glyphs touching the outline can cut deep notches into the
            # connected fill. Close only inward notches on a near-convex
            # balloon and keep one pixel clear of the measured outline.
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            if cv2.contourArea(hull) < 1.14 * body.sum():
                cover = cv2.fillConvexPoly(np.zeros_like(field), hull, 1)
                body |= cv2.erode(cover, None, borderValue=0)
        if tint is not None:
            ink = (body > 0) & (np.abs(tone.astype(np.int16) - color) > 46)
        else:
            ink = (body > 0) & (tone < min(166, color - 48))
        if not 12 <= ink.sum() < 0.34 * w * h:
            continue
        yield body, ink, left, top


def _partition(line, body, x, y):
    """Split one line spanning the boundary, or assign it intact to one side."""
    h, w = body.shape
    b = line.box
    local = balloons._offset(b, -x, -y)
    clip = local.pad(0, w, h)
    if min(clip.w, clip.h) <= 0:
        return None, line
    overlap = clip.crop(body)
    fraction = cv2.countNonZero(overlap) / (b.w * b.h)
    if fraction <= 0.02:
        return None, line
    if fraction >= 0.94:
        return line, None
    upright = b.h > b.w
    if max(b.w, b.h) < 1.8 * min(b.w, b.h):
        return (line, None) if fraction >= 0.55 else (None, line)
    if upright:
        b = Box(b.y1, b.x1, b.y2, b.x2)
        start = clip.y1 - local.y1
        coverage = overlap.sum(axis=1)
    else:
        start = clip.x1 - local.x1
        coverage = overlap.sum(axis=0)
    profile = np.zeros(b.w, dtype=bool)
    profile[start : start + len(coverage)] = coverage > 0.53 * b.h
    indices = np.flatnonzero(np.diff(profile))
    if len(indices) != 1:
        return (line, None) if fraction >= 0.55 else (None, line)
    cut = int(indices[0]) + 1
    if min(cut, b.w - cut) < max(8, 0.60 * b.h) and fraction > 0.26:
        return (line, None) if fraction >= 0.55 else (None, line)

    # Avoid feeding the outline itself into the line recognizer.
    def part(a, z):
        sub = Box(a, b.y1, z, b.y2)
        if upright:
            sub = Box(sub.y1, sub.x1, sub.y2, sub.x2)
        return Detection(sub, line.score)

    mid = b.x1 + cut
    if fraction <= 0.26:
        return None, part(mid + 3, b.x2) if profile[0] else part(b.x1, mid - 3)
    if profile[0]:
        return part(b.x1, mid - 2), part(mid + 3, b.x2)
    return part(mid + 2, b.x2), part(b.x1, mid - 3)


def _owned(lines, bounds):
    """Discard a clipped piece already read by a longer, overlapping detector."""
    result = []
    for line in sorted(lines, key=lambda d: -d.box.w * d.box.h):
        b = line.box
        b = Box(
            max(bounds.x1, b.x1), max(bounds.y1, b.y1), min(bounds.x2, b.x2), min(bounds.y2, b.y2)
        )
        if min(b.w, b.h) < 3:
            continue
        for owner in result:
            a = owner.box
            dx = min(a.x2, b.x2) - max(a.x1, b.x1)
            dy = min(a.y2, b.y2) - max(a.y1, b.y1)
            if dx > 0.70 * b.w and dy > 0.68 * b.h:
                break
        else:
            result.append(Detection(b, line.score) if b != line.box else line)
    return result


def _anchored_room(inside, box):
    """A clipped oval's geometric center can be far away from the text."""
    h, w = inside.shape
    room = paper._inscribe(inside, box)
    if room is None:
        return None

    def touches(area):
        dx = min(box.x2, area.x2) - max(box.x1, area.x1)
        dy = min(box.y2, area.y2) - max(box.y1, area.y1)
        return min(dx, dy) >= min(6, min(box.w, box.h) // 2)

    if touches(room):
        return room
    short = min(box.w, box.h)
    for margin in (2 * short, short, 0):
        window = box.pad(margin, w, h)
        local = balloons._offset(box, -window.x1, -window.y1)
        clipped = paper._inscribe(window.crop(inside), local)
        if clipped is not None:
            candidate = balloons._offset(clipped, window.x1, window.y1)
            if touches(candidate):
                return candidate
    return None


def _split(group, surface):
    inside, ink, x, y = surface
    h, w = inside.shape
    members, outside = [], []
    for line in group.lines:
        a, b = _partition(line, inside, x, y)
        if a:
            members.append(a)
        if b:
            outside.append(b)
    if not members or not outside:
        return None
    if len(group.lines) == 1:
        # A narrow or jagged tip can intersect a word that never crossed
        # the outer bounds of the balloon.
        b = group.box
        if max(x - b.x1, b.x2 - x - w, y - b.y1, b.y2 - y - h) < 0.36 * min(b.w, b.h):
            return None
    # A neighbouring speck or ruby reading cannot establish an extra caption.
    a = reduce(Box.union, (d.box for d in members))
    b = reduce(Box.union, (d.box for d in outside))
    if min(a.w, a.h, b.w, b.h) < 6:
        return None
    if min(a.w * a.h, b.w * b.h) < 75:
        return None
    core = balloons._offset(a, -x, -y).pad(0, w, h)
    if core.w * core.h <= 0 or core.crop(inside).sum() < 0.72 * a.w * a.h:
        return None
    # Only give this detection pixels it actually accounts for. Otherwise
    # this could erase another reply inside the same connected contour.
    evidence = np.zeros_like(inside)
    for line in members:
        r = balloons._offset(line.box, -x, -y).pad(2, w, h)
        r.crop(evidence)[:] = 1
    n = np.count_nonzero(evidence & ink)
    if n < 0.64 * ink.sum() or n < 0.025 * a.w * a.h:
        return None
    ink = ink & (evidence != 0)
    # Isolated one-pixel debris on an overlapping effect must not enlarge
    # a reply's crop or its erasure. Retain detached punctuation elsewhere.
    count, pixels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    if count > 2:
        cx, cy, cw, ch, area = stats.T
        fringe = (cx < 3) | (cy < 3) | (cx + cw > w - 3) | (cy + ch > h - 3)
        ink &= ~((area <= 3) & fringe)[pixels]
        if not ink.any():
            return None
    local = balloons._bounds(ink, 0, w)
    room = _anchored_room(inside, local)
    if room is None:
        return None

    def build(bounds, lines):
        vertical = any(d.box.h >= 1.3 * d.box.w for d in lines)
        ordered = sorted(
            lines, key=(lambda d: -d.box.x2) if vertical else (lambda d: (d.box.y1, d.box.x1))
        )
        return Bubble(bounds, ordered, "vertical" if vertical else "horizontal")

    owned = balloons._offset(local, x, y)
    members = _owned(members, owned.pad(1, x + w, y + h))
    outside = _owned(outside, b)
    if not members or not outside:
        return None
    talk = build(owned, members)
    talk.bubble_box = balloons._offset(room, x, y)
    talk.paper_slice = (inside, ink, x, y)
    return talk, build(b, outside)


def _owned_surface(surface, owner, group, groups):
    """Remove detached ink claimed by another detector, even inside the rim."""
    inside, ink, x, y = surface
    h, w = inside.shape
    if len(groups) < 2 or owner.crop(ink).sum() == ink.sum():
        return surface
    claims = np.zeros_like(ink, dtype=bool)
    for other in groups:
        if other is group:
            continue
        for line in other.lines:
            local = balloons._offset(line.box, -x, -y).pad(0, w, h)
            if min(local.w, local.h) > 0:
                local.crop(claims)[:] = True
    if not (claims & ink).any():
        return surface
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink))
    here = np.bincount(owner.pad(1, w, h).crop(labels).ravel(), minlength=n)
    elsewhere = np.bincount(labels[claims], minlength=n)
    # Keep any component that touches the reply, including punctuation.
    # A white keyline can cover a few pixels of a dark interior from outside.
    foreign = (here == 0) & (elsewhere >= 0.75 * stats[:, cv2.CC_STAT_AREA])
    return inside, ink & ~foreign[labels], x, y


def _pair(rgb, group, *, followup=False, groups=()):
    b = group.box
    if (
        group.paper_slice
        or group.inclined_paragraph
        or min(b.w, b.h) < 8
        or max(b.w, b.h) < 34
        or (len(group.lines) == 1 and max(b.w, b.h) < 1.8 * min(b.w, b.h))
    ):
        return None

    # A second speech balloon can sit over the same tilted panel or sign.
    # In this case also try separating bright paper from light gray ink.
    def options():
        yield 162, False, None
        if followup and len(group.lines) > 2:
            yield 228, False, None
        yield 162, True, None
        for tint in _tints(rgb, b):
            yield 162, False, tint

    for level, repair, tint in options():
        enclosed = False
        for surface in _surfaces(rgb, b, reconnect=repair, level=level, tint=tint):
            inside, ink, x, y = surface
            if not repair:
                clipped = balloons._offset(b, -x, -y).pad(0, inside.shape[1], inside.shape[0])
                h, w = inside.shape
                coverage = cv2.countNonZero(clipped.crop(inside)) / (b.w * b.h)
                cropped = x == 0 or y == 0 or x + w == rgb.shape[1] or y + h == rgb.shape[0]
                # A short distance between a colored balloon and an
                # independent caption makes the former an unsafe donor
                # for background repair, even if its own ink fits easily.
                neighbor = tint is not None and any(
                    other is not group
                    and max(
                        other.box.x1 - b.x2,
                        b.x1 - other.box.x2,
                        other.box.y1 - b.y2,
                        b.y1 - other.box.y2,
                    )
                    < min(b.w, b.h)
                    for other in groups
                )
                if (
                    not group.bubble_box
                    and len(group.lines) == 1
                    and coverage > 0.80
                    and (cropped or neighbor or (tint is not None and coverage < 0.96))
                    and clipped.crop(ink).sum() > 0.83 * ink.sum()
                ):
                    # Preserve verified colored or cropped paper even if the
                    # adjacent line was already separate in the detector.
                    signed = _anchored_room(inside, clipped)
                    if signed is not None:
                        group.paper_slice = _owned_surface(surface, clipped, group, groups)
                        group.bubble_box = balloons._offset(signed, x, y)
                        return None
                # An end glyph can touch the rim and be detected twice.
                # A notch at that point must not move it off the paper
                # when the full word is still inside the outer bounds.
                contains = x <= b.x1 and y <= b.y1 and x + w >= b.x2 and y + h >= b.y2
                # An isolated line can also span an effect whose bright
                # keyline is joined to the paper. Try reconnecting its rim.
                if coverage > 0.96 or (len(group.lines) > 1 and contains and coverage > 0.90):
                    enclosed = True
                    continue
            pair = _split(group, surface)
            if pair:
                # Two parallel columns can cross the same stripe of shading.
                # If both would be cut and a bounded tinted surface encloses
                # them together, keep the verified paper as a single reply.
                if (
                    tint is not None
                    and len(group.lines) > 1
                    and sum(len(part.lines) for part in pair) >= len(group.lines) + 2
                    and paper._tinted(rgb, b) is not None
                ):
                    return None
                return pair
        if enclosed:
            break
    return None


def _label_rows(group, groups):
    """A panel of vertical labels may have the same gutters in adjacent columns."""
    if (
        group.bubble_box
        or group.paper_slice
        or group.inclined_paragraph
        or group.orientation != "vertical"
        or not 2 <= len(group.lines) <= 12
    ):
        return None
    ordered = sorted(group.lines, key=lambda d: d.box.y1)
    for a in ordered:
        if a.box.w < 9 or a.box.h < 1.6 * a.box.w:
            return None
    for a, b in pairwise(ordered):
        if b.box.y1 - a.box.y2 < 0.44 * max(a.box.w, b.box.w):
            return None
        if abs(a.box.x1 + a.box.x2 - b.box.x1 - b.box.x2) > 0.47 * max(a.box.w, b.box.w):
            return None
    # A blank gap within one sentence is not enough. For every label require
    # a corresponding independent row elsewhere on the same page.
    side = [
        other.box
        for other in groups
        if other is not group
        and other.orientation == "vertical"
        and not other.bubble_box
        and (group.box.x2 < other.box.x1 or other.box.x2 < group.box.x1)
    ]

    def peers(line):
        a = line.box
        return [
            p
            for p in side
            if 0.5 * a.h < p.h < 1.8 * a.h and abs(a.y1 + a.y2 - p.y1 - p.y2) < 0.45 * min(a.h, p.h)
        ]

    candidates = peers(ordered[0])
    for line in ordered[1:]:
        matches = peers(line)
        candidates = [
            a
            for a in candidates
            if any(min(a.x2, b.x2) - max(a.x1, b.x1) > 0.5 * min(a.w, b.w) for b in matches)
        ]
        if not candidates:
            return None
    return [Bubble(d.box, [d], "vertical") for d in ordered]


def separate(rgb, groups, bands, direction, lang):
    result = []
    for group in groups:
        if group.box not in bands:
            labels = _label_rows(group, groups)
            if labels:
                result.extend(labels)
                continue
            for depth in range(3):
                pair = _pair(rgb, group, followup=depth > 0, groups=groups)
                if not pair:
                    break
                talk, group = pair
                result.append(talk)
                if len(group.lines) == 1:
                    break
        result.append(group)
    if len(result) == len(groups):
        return groups
    return sort_bubbles(result, direction, lang)


def recover_first_stroke(rgb, bubble):
    """Include a missed 一 at the top of a vertical column, never a panel rule."""
    b = bubble.box
    if (
        bubble.orientation != "vertical"
        or len(bubble.lines) != 1
        or bubble.erase_box
        or not 12 <= b.w <= 100
        or b.h < 2.2 * b.w
        or b.y1 < b.w
    ):
        return
    pad = max(3, round(0.20 * b.w))
    crop = Box(b.x1 - pad, b.y1 - b.w, b.x2 + pad, b.y1)
    if crop.x1 < 0 or crop.x2 > rgb.shape[1]:
        return
    gray = cv2.cvtColor(crop.crop(rgb), cv2.COLOR_RGB2GRAY)
    dark = gray < 136
    row = dark[:, pad:-pad]
    peaks = np.flatnonzero(row.mean(axis=1) >= 0.68)
    if not len(peaks) or peaks[0] == 0 or peaks[-1] > 0.56 * b.w:
        return
    start, end = int(peaks[0]), int(peaks[-1]) + 1
    if end - start > 0.23 * b.w or end - start != len(peaks):
        return
    band = dark[start:end]
    if (
        band[:, :2].mean() > 0.55
        and band[:, -2:].mean() > 0.55
        or dark[end + 1 :, pad:-pad].mean() > 0.07
        or np.mean(gray[:start, pad:-pad] > 178) < 0.80
        or np.mean(gray[end:, pad:-pad] > 178) < 0.85
    ):
        return
    # Require at least one visible end and centered ink of one cell width.
    cols = np.flatnonzero(row[start:end].mean(axis=0) > 0.60)
    if not len(cols) or abs(cols[0] + cols[-1] + 1 - b.w) > 0.22 * b.w:
        return
    left = b.x1 + int(cols[0])
    right = b.x1 + int(cols[-1]) + 1
    top = crop.y1 + start
    new = b._replace(y1=top)
    if bubble.paper_slice:
        inside, ink, x, y = bubble.paper_slice
        stroke = Box(left, top, right, crop.y1 + end)
        field = balloons._offset(stroke, -x, -y)
        if field.pad(0, inside.shape[1], inside.shape[0]) != field:
            return
        # A dash may touch the rim at one end and be attached to its component.
        inside, ink = inside.copy(), ink.copy()
        field.crop(inside)[:] = 1
        field.crop(ink)[:] = 1
        bubble.paper_slice = inside, ink, x, y
    bubble.box = new
    bubble.lines = [Detection(new, bubble.lines[0].score)]
