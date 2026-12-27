"""Conservative inscribed typesetting frames for ordinary speech and narration."""

from functools import reduce
from itertools import pairwise
from typing import NamedTuple

import cv2
import numpy as np

from app.ocr import balloons, bg_blender, scene_edge
from app.ocr.balloon_rank import predict
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble


class PaperMask(NamedTuple):
    ink: Box
    mask: np.ndarray
    interior: np.ndarray
    x: int
    y: int
    color: np.ndarray
    exclamations: int = 0
    field: np.ndarray | None = None


def _compact_region(mask, ink, x, y):
    """Trim empty margins and a slender tail without losing any ink."""
    h, w = mask.shape
    rows = np.flatnonzero((mask.sum(axis=1) >= 0.20 * w) | ink.any(axis=1))
    columns = np.flatnonzero((mask.sum(axis=0) >= 0.20 * h) | ink.any(axis=0))
    if not rows.size or not columns.size:
        return mask, ink, x, y
    box = Box(int(columns[0]), int(rows[0]), int(columns[-1] + 1), int(rows[-1] + 1))
    box = box.pad(2, w, h)
    return box.crop(mask), box.crop(ink), x + box.x1, y + box.y1


def _stack_rows(rgb, group, rows, size, gaps):
    """A narrow waist in the paper must coincide with a real gap in the ink."""
    threshold = max(4, 0.32 * size)
    if len(gaps) > 1:
        # Even spacing in a single textured caption is not a new reply.
        threshold = max(threshold, float(np.median(gaps)) + 0.16 * size)
    candidates = np.flatnonzero(gaps >= threshold)
    if not len(candidates) or min(gaps) < -0.35 * size:
        return None
    region = _paper(rgb, group.box)
    if not region:
        return None
    mask, ink, x, y = region
    widths = mask.sum(axis=1)
    used = ink.any(axis=1)
    search = round(1.5 * size)
    best = [(0, 0)]
    for k in candidates:
        start, end = rows[k].y2 - y, rows[k + 1].y1 - y
        if not 0 < start < end < len(widths):
            continue
        # Account for small differences in the margin added by the detector.
        a = max(1, start - round(0.22 * size))
        b = min(len(widths) - 1, end + round(0.22 * size))
        valleys = np.flatnonzero(~used[a:b]) + a
        if not len(valleys):
            continue
        cut = int(valleys[np.argmin(widths[valleys])])
        lo, hi = max(0, cut - search), min(len(widths), cut + search)
        upper, lower = widths[lo:cut].max(), widths[cut:hi].max()
        peak = int(min(upper, lower))
        if peak - int(widths[cut]) < max(5, peak * 0.085) or widths[cut] < 0.20 * peak:
            continue
        if not (ink[best[-1][1] : cut].any() and ink[cut:].any()):
            continue
        best.append((int(k) + 1, cut))
    if len(best) == 1:
        # A diagonal step can have no local minimum in total width. If a
        # small first glyph was omitted from the lower row, require an
        # independent ink-and-contour split in the same gap before claiming it.
        if len(rows) != 2:
            return None
        top, bottom = rows[0].y2 - y, rows[1].y1 - y
        if not 0 < top < bottom < len(ink) or not ink[top:bottom].any():
            return None
        candidate = predict(mask, ink)
        if not candidate or not candidate.axis or not top <= candidate.cut < bottom:
            return None
        best.append((1, candidate.cut))
    best.append((len(rows), len(mask)))
    result = []
    for (i, top), (j, bottom) in pairwise(best):
        box = reduce(Box.union, rows[i:j])
        part = _compact_region(mask[top:bottom], ink[top:bottom], x, y + top)
        if _inscribe(part[0], balloons._offset(box, -part[2], -part[3])) is None:
            return None
        result.append(
            Bubble(box, group.lines[i:j], "horizontal", stack_box=group.box, paper_slice=part)
        )
    return result


def _run_in(rgb, group, rows):
    """A DB row can span a short bubble and the first line of its neighbor."""
    if len(rows) < 3:
        return None
    first = rows[0]
    rest = reduce(Box.union, rows[1:])
    em = float(np.median([r.h for r in rows[1:]]))
    if not (
        1.24 * em <= first.h <= 2.3 * em
        and first.w >= max(7 * em, 1.85 * rest.w)
        and rest.h >= 1.65 * em
        and abs(rest.x2 - first.x2) < em
        and abs(rest.y1 - first.y2) < 0.55 * em
    ):
        return None
    window = group.box.pad(round(3.5 * em), rgb.shape[1], rgb.shape[0])
    found = _interior(
        window.crop(rgb)[:, :, 1],
        balloons._offset(group.box, -window.x1, -window.y1),
        window,
        rgb.shape[1],
        rgb.shape[0],
        False,
    )
    if not found:
        return None
    mask, plane, x, y = found
    ink = (mask != 0) & (plane < 164)
    h, w = mask.shape
    row = balloons._offset(first, -x, -y).pad(0, w, h)
    if row.w < 0.92 * first.w or row.h < 0.9 * first.h or row.crop(mask).mean() < 0.92:
        return None
    active = row.crop(ink)
    cols = np.flatnonzero(active.any(axis=0))
    gaps = np.flatnonzero(np.diff(cols) >= max(6, 0.35 * em))
    # The transition is close to the left edge of the centered rows below.
    for k in sorted(gaps, key=lambda j: -int(cols[j + 1] - cols[j])):
        mid = int((cols[k] + cols[k + 1] + 1) // 2)
        cut = row.x1 + mid
        if abs(x + cut - rest.x1) > em or mid < 2.0 * em or row.w - mid < 1.5 * em:
            continue
        above = balloons._offset(rest, -x, -y).pad(0, w, h)
        if above.w <= 0 or above.h <= 0 or above.crop(mask).mean() < 0.85:
            continue
        if above.y2 <= row.y2 or mask[row.y2 : above.y2, row.x1 : cut].mean() > 0.45:
            continue
        left = balloons._bounds(active, 0, mid)
        right = balloons._bounds(active, mid, row.w)
        if abs(left.y2 - right.y2) < 0.16 * em or min(left.h, right.h) < 0.45 * em:
            continue
        # A long line with a hanging indent on a flat panel must stay whole.
        if min(left.w, right.w) < 1.25 * em or ink[row.y2 :, :cut].sum() > 0.04 * ink.sum():
            continue
        boxes = [
            balloons._offset(b, x + row.x1, y + row.y1).pad(2, rgb.shape[1], rgb.shape[0])
            for b in (left, right)
        ]
        a, b = boxes
        result = []
        for box, lines, start, end in (
            (a, [Detection(a, group.lines[0].score)], 0, cut),
            (b.union(rest), [Detection(b, group.lines[0].score), *group.lines[1:]], cut, w),
        ):
            part = _compact_region(mask[:, start:end], ink[:, start:end], x + start, y)
            if _inscribe(part[0], balloons._offset(box, -part[2], -part[3])) is None:
                return None
            result.append(Bubble(box, lines, "horizontal", paper_slice=part))
        return result
    return None


def _separate_below(rgb, group):
    """A short effect below a balloon can be joined to a wide DB paragraph."""
    box = group.box
    if not (
        3 <= len(group.lines) <= 24
        and 35 <= box.w <= 400
        and 1.2 * box.w < box.h <= 650
        and any(d.box.w > 0.55 * box.w and d.box.h > 0.50 * box.h for d in group.lines)
    ):
        return [group]
    width, height = rgb.shape[1], rgb.shape[0]
    window = box.pad(60, width, height)
    found = _interior(
        window.crop(rgb)[:, :, 1],
        balloons._offset(box, -window.x1, -window.y1),
        window,
        width,
        height,
        True,
    )
    if not found:
        return [group]
    mask, _, x, y = found
    h, w = mask.shape
    if y + h >= box.y2 - 0.10 * box.h or w < 0.87 * box.w or h < 0.52 * box.h:
        return [group]
    main, below = [], []
    for d in group.lines:
        r = d.box
        b = balloons._offset(r, -x, -y).pad(0, w, h)
        support = b.crop(mask).sum() / (r.w * r.h) if b.w > 0 and b.h > 0 else 0
        if support >= 0.74:
            main.append(d)
        elif support < 0.28 and r.y1 > y + 0.87 * h:
            below.append(d)
        else:
            return [group]
    if not below or len(main) < 2:
        return [group]
    first, last = [reduce(Box.union, (d.box for d in part)) for part in (main, below)]
    if last.w > 0.58 * first.w or last.h < 10 or last.y1 < first.y2 - 0.09 * first.h:
        return [group]
    return [Bubble(first, main, "vertical"), Bubble(last, below, "vertical")]


def _column_endings(rgb, groups, bands, taken, index):
    """Attach tiny isolated kana/marks below an interrupted vertical column."""
    main = groups[index]
    box = main.box
    columns = [d.box for d in main.lines if d.box.h >= 2.2 * d.box.w]
    if len(columns) < 2 or box.h < 48 or box.w < 20 or box.h > 520 or main.bubble_box:
        return main
    pitch = float(np.median([b.w for b in columns]))
    tails = []
    for i, group in enumerate(groups):
        tail = group.box
        if (
            i == index
            or i in taken
            or group.bubble_box
            or tail in bands
            or len(group.lines) != 1
            or max(tail.w, tail.h) > min(1.40 * pitch, 0.33 * box.h)
            or min(tail.w, tail.h) < 3
            or not 0 <= tail.y1 - box.y2 <= 1.8 * pitch
            or tail.x1 < box.x1 - 2
            or tail.x2 > box.x2 + 2
        ):
            continue
        tails.append(i)
    if not 1 <= len(tails) <= 3:
        return main
    # At least one fragment must extend a detected column. A neighboring
    # caption or a second lobe with its own text must keep its own eraser.
    if not any(
        col.x1 <= (groups[i].box.x1 + groups[i].box.x2) / 2 < col.x2
        and 0 <= groups[i].box.y1 - col.y2 <= 1.8 * pitch
        for i in tails
        for col in columns
    ):
        return main
    joint = reduce(Box.union, (groups[i].box for i in tails), box)
    surface = _paper(rgb, joint)
    if not surface or predict(*surface[:2]):
        return main
    inside, ink, x, y = surface
    height, width = inside.shape
    for i in tails:
        f = groups[i].box
        local = balloons._offset(f, -x, -y)
        if local.pad(0, width, height) != local or not local.crop(inside).all():
            return main
        if not local.crop(ink).any():
            return main
        # A long sound mark bridges the gap even when DB saw only its ends.
        strip = ink[box.y2 - y - 2 : local.y2, max(0, local.x1 - 3) : local.x2 + 3]
        support = np.flatnonzero(strip.any(axis=1))
        if len(support) < 2 or support[0] > pitch * 0.65 or np.diff(support).max() > 0.72 * pitch:
            return main
    bounds = balloons._offset(balloons._bounds(ink, 0, width), x, y)
    limit = joint.pad(6, rgb.shape[1], rgb.shape[0])
    if limit.union(bounds) != limit:
        return main
    taken.update(tails)
    lines = [*main.lines, *(groups[i].lines[0] for i in tails)]
    lines.sort(key=lambda d: (-d.box.x2, d.box.y1))
    return Bubble(joint.union(bounds), lines, "vertical", paper_slice=surface)


def _leading_single(rgb, groups, child, bands, taken):
    """Restore a one-glyph row detached before a connected balloon was split."""
    if child.orientation != "horizontal" or not child.paper_slice:
        return child
    paper, ink, x, y = child.paper_slice
    h, w = ink.shape
    first = child.lines[0].box
    end = first.y1 - y
    if not 8 <= end < h or first.w < 1.8 * first.h:
        return child
    above = ink[:end]
    if not above.any():
        return child
    head = balloons._bounds(above, 0, w)
    # Only one centered glyph can occupy this band. Any ink connecting it
    # to a different lobe or spanning multiple characters is ambiguous.
    if (
        not 0.42 * first.h <= head.h <= 1.24 * first.h
        or not 0.50 * head.h <= head.w <= 1.30 * head.h
        or not 1 <= end - head.y2 <= 0.55 * first.h
        or abs(2 * x + head.x1 + head.x2 - first.x1 - first.x2) > 0.75 * first.h
        or not head.pad(2, w, h).crop(paper).all()
    ):
        return child
    source = balloons._offset(head, x, y)
    for i, frag in enumerate(groups):
        box = frag.box
        if (
            i in taken
            or box in bands
            or frag.orientation != "vertical"
            or len(frag.lines) != 1
            or frag.bubble_box
            or frag.score < 0.80
            or box.h > 1.35 * head.h
            or box.w > 1.65 * head.w
        ):
            continue
        margin = box.pad(2, rgb.shape[1], rgb.shape[0])
        if margin.union(source) != margin or box.y2 > first.y1:
            continue
        # Keep the frame, but let the same horizontal reader recognize both
        # rows. Otherwise a taller-than-wide Hangul syllable is read as kana.
        cell = box.union(source).pad(2, rgb.shape[1], rgb.shape[0])
        taken.add(i)
        return Bubble(
            child.box.union(cell),
            [Detection(cell, frag.score), *child.lines],
            "horizontal",
            stack_box=child.stack_box,
            paper_slice=child.paper_slice,
        )
    return child


def refine_groups(rgb, groups, bands, *, vertical):
    """Reconcile overlapping DB fragments before assigning a separate eraser to each."""
    taken = set()
    updated = list(groups)
    eligible = [
        (i, g)
        for i, g in enumerate(groups)
        if g.orientation == "horizontal"
        and g.box not in bands
        and not g.inclined_paragraph
        and not g.bubble_box
    ]
    if vertical:
        for i, group in enumerate(groups):
            if group.orientation != "vertical" or len(group.lines) < 2 or group.box in bands:
                continue
            group = _column_endings(rgb, groups, bands, taken, i)
            updated[i] = group
            b = group.box
            for j, fragment in eligible:
                f = fragment.box
                if (
                    j in taken
                    or len(fragment.lines) > 3
                    or f.h > 0.70 * b.h
                    or f.w > 1.10 * b.w
                    or min(f.x2, b.x2) - max(f.x1, b.x1) < 0.80 * f.w
                    or min(f.y2, b.y2) <= max(f.y1, b.y1)
                ):
                    continue
                # The detector may emit a horizontal row from the first or
                # last glyph of several upright columns. Require one enclosed
                # writing surface, with no second lobe separating the two.
                joint = b.union(f)
                region = _paper(rgb, joint)
                if not region or predict(region[0], region[1]):
                    continue
                mask, _, x, y = region
                local = balloons._offset(f, -x, -y).pad(0, mask.shape[1], mask.shape[0])
                if local.w <= 0 or local.h <= 0 or local.crop(mask).sum() < 0.85 * f.w * f.h:
                    continue
                lines = [*updated[i].lines, *fragment.lines]
                lines.sort(key=lambda d: (-d.box.x2, d.box.y1))
                updated[i] = Bubble(joint, lines, "vertical")
                b = joint
                taken.add(j)
    segments = {
        i: [g] if g.box in bands else split_stacks(rgb, g)
        for i, g in enumerate(updated)
        if i not in taken
    }
    # DB sometimes stops at one of several necks in a chain. Analyze the
    # shared paper, but preserve every independently supported boundary.
    linked = set()
    for i, head in eligible:
        if i in taken or len(head.lines) > 12:
            continue
        b = head.box
        for j, foot in eligible:
            f = foot.box
            if (
                i == j
                or j in taken
                or j in linked
                or len(foot.lines) > 12
                or not 0 < f.y1 - b.y2 <= 1.6 * max(head.lines[-1].box.h, foot.lines[0].box.h)
                or min(b.x2, f.x2) - max(b.x1, f.x1) < 0.65 * min(b.w, f.w)
            ):
                continue
            joint = Bubble(b.union(f), [*head.lines, *foot.lines], "horizontal")
            slices = split_stacks(rgb, joint)
            if len(slices) < len(segments[i]) + len(segments[j]):
                continue
            ends = {item.box.y2 for item in [*segments[i], *segments[j]]}
            if all(part.paper_slice is not None for part in slices) and ends.issubset(
                {part.box.y2 for part in slices}
            ):
                segments[i] = slices
                linked.add(i)
                taken.add(j)
                break

    for i, parts in segments.items():
        if i not in taken and len(parts) > 1:
            segments[i] = [_leading_single(rgb, groups, p, bands, taken) for p in parts]
    return [part for i, batch in segments.items() if i not in taken for part in batch]


def split_stacks(rgb: np.ndarray, group: Bubble) -> list[Bubble]:
    """Separate adjacent lobes with a larger gap and two distinct text axes."""
    lines = group.lines
    if group.orientation == "vertical":
        return _separate_below(rgb, group)
    if group.inclined_paragraph or not 2 <= len(lines) <= 18:
        return [group]
    rows = [d.box for d in lines]
    joined = _run_in(rgb, group, rows)
    if joined:
        return joined
    gaps = np.array([b.y1 - a.y2 for a, b in pairwise(rows)])
    if max(gaps) < 4 or min(gaps) < -0.55 * max(b.h for b in rows):
        return [group]
    i = int(gaps.argmax()) + 1
    size = float(np.median([b.h for b in rows]))
    segments = _stack_rows(rgb, group, rows, size, gaps)
    if segments:
        return segments
    gap = gaps[i - 1] / size
    if gap < 0.36 or (len(rows) > 2 and gap < np.median(np.delete(gaps, i - 1)) / size + 0.3):
        return [group]
    first, second = rows[:i], rows[i:]
    centers = np.array([(b.x1 + b.x2) / 2 for b in rows])
    delta = abs(np.median(centers[:i]) - np.median(centers[i:])) / size
    both = min(len(first), len(second)) >= 2
    if max(np.ptp(centers[:i]), np.ptp(centers[i:])) > size:
        return [group]
    if not (
        (both and delta > 0.85)
        or (delta > 1.10 and gap >= 0.55)
        or (
            i == 1
            and len(second) >= 2
            and delta >= 0.95
            and gap >= 0.40
            and first[0].w < 0.78 * max(b.w for b in second)
            and np.ptp(centers[1:]) < 0.65 * size
        )
        or (len(rows) >= 3 and gap >= 0.80)
    ):
        return [group]
    # A wider paragraph gap or indentation on an open page is not a lobe.
    box = group.box
    tone = rgb[:, :, 1]
    if any((b.crop(tone) >= 224).mean() < 0.52 for b in (rows[i - 1], rows[i])):
        return [group]
    probe = box.pad(round(1.5 * size), rgb.shape[1], rgb.shape[0])
    white = probe.crop(tone) > 216
    left = white[:, : box.x1 - probe.x1]
    right = white[:, box.x2 - probe.x1 :]
    if all(not side.size or side.mean() > 0.92 for side in (left, right)):
        return [group]
    if min(b.w for b in rows) < max(8, 0.70 * size):
        # A lone, narrow character can begin the second reply. Require the
        # independent contour estimate to agree with the detected row gap,
        # so a short word or punctuation cannot split an ordinary paragraph.
        found = _paper(rgb, box)
        if found is None:
            return [group]
        inside, ink, _, y = found
        choice = predict(inside, ink)
        if not choice or not choice.axis or not first[-1].y2 <= y + choice.cut <= second[0].y1:
            return [group]
    return [
        Bubble(reduce(Box.union, part), batch, "horizontal")
        for part, batch in ((first, lines[:i]), (second, lines[i:]))
    ]


def _interior(tone, sample, window, width, height, repair):
    """Dominant connected paper around the strokes, including the holes they leave."""
    surface = (tone >= (236 if repair else 220)).astype(np.uint8)
    if repair:
        # A broken hairline can connect the balloon to the page. Only bridge
        # one- or two-pixel leaks. Retest support on the original paper.
        surface = cv2.erode(surface, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(surface, connectivity=4)
    votes = np.bincount(sample.crop(labels).ravel())
    if len(votes) < 2:
        return None
    k = int(np.argmax(votes[1:])) + 1
    x, y, w, h, count = map(int, stats[k])
    if x >= sample.x1 and y >= sample.y1 and x + w <= sample.x2 and y + h <= sample.y2:
        # The largest white region inside a tight crop can be the counter
        # of a single boxed glyph (口, O). Give the paper just outside the
        # strokes a vote too. It must still enclose the original text box.
        sample = sample.pad(min(6, max(3, min(sample.w, sample.h) // 6)), window.w, window.h)
        votes = np.bincount(sample.crop(labels).ravel())
        k = int(np.argmax(votes[1:])) + 1
        x, y, w, h, count = map(int, stats[k])
    if votes[k] < (0.22 if repair else 0.42) * sample.w * sample.h:
        return None
    # Physical page boundaries are usable. The crop limit is not a border.
    if (
        (x == 0 and window.x1)
        or (y == 0 and window.y1)
        or (x + w == window.w and window.x2 < width)
        or (y + h == window.h and window.y2 < height)
        or (w == width and h == height)
        or min(w, h) < 18
        or count < 0.30 * w * h
        or w * h > 28 * sample.w * sample.h
    ):
        return None
    body = (labels[y : y + h, x : x + w] == k).astype(np.uint8)
    plane = tone[y : y + h, x : x + w]
    if np.mean(plane[body > 0] >= 234) < 0.88:
        return None
    outline, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inside = np.zeros_like(body)
    cv2.drawContours(inside, outline, -1, 1, cv2.FILLED)
    density = 0.30 if repair else 0.46
    if count < density * w * h or inside.mean() < 0.52:
        # A speech tail reaching down to a character can be half the height
        # of the balloon. Measure fill on the wide portion only, keeping the
        # original mask for the pixel and ownership checks below.
        support = np.flatnonzero(inside.sum(axis=1) >= 0.24 * w)
        if not support.size:
            return None
        top, bottom = int(support[0]), int(support[-1]) + 1
        if (
            bottom - top < 0.35 * h
            or not top <= (sample.y1 + sample.y2) // 2 - y < bottom
            or max(top, h - bottom) < 0.18 * h
            or body[top:bottom].mean() < density
            or inside[top:bottom].mean() < 0.52
        ):
            return None
        if bottom - top < 0.52 * h and top + y <= sample.y1 and bottom + y >= sample.y2:
            # Keep the wide body when a curved stem extends farther than the
            # entire utterance. Retain a narrow margin for antialiasing.
            begin, end = max(0, top - 3), min(h, bottom + 3)
            inside, plane, y = inside[begin:end], plane[begin:end], y + begin
    return inside, plane, window.x1 + x, window.y1 + y


def _recover_strokes(inside, plane, core):
    """Undo an accidental bridge from the eroded contour to a nearby character."""
    dark = plane < 165
    if not np.any(core.crop(dark) & (core.crop(inside) == 0)):
        return
    # Use the unmodified scan to separate the last glyph from the outline.
    # Never admit a component continuing out of the OCR area or the window.
    h, w = inside.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    ids = np.unique(core.crop(labels)[core.crop(inside) == 0])
    recover = np.zeros_like(inside)
    area = core.pad(1, w, h)
    for k in ids[ids > 0]:
        x, y, dx, dy, count = map(int, stats[k])
        if (
            not x
            or not y
            or x + dx >= w
            or y + dy >= h
            or count < 3
            or max(dx, dy) > 0.55 * max(core.w, core.h)
            or max(dx, dy) > 6 * min(dx, dy)
        ):
            continue
        piece = Box(x, y, x + dx, y + dy)
        if piece.union(area) == area:
            piece.crop(recover)[piece.crop(labels) == k] = 1
    if recover.any():
        halo = cv2.dilate(recover, np.ones((3, 3), np.uint8))
        inside[(recover != 0) | ((halo != 0) & ~dark)] = 1


def _terminal_marks(ink, core):
    """Count a detached row of upright exclamation marks under a sentence."""
    height, width = ink.shape
    if (
        core.h < 10
        or core.w < 2 * core.h
        or core.y2 + 0.5 * core.h >= height
        or not ink[core.y2 + 3 :].any()
    ):
        return 0
    outside = ink.copy()
    core.pad(3, width, height).crop(outside)[:] = False
    if outside[: core.y2].any():
        return 0
    cols = np.flatnonzero(outside.any(0))
    if not cols.size or cols[0] < core.x1 or cols[-1] >= core.x2:
        return 0
    gaps = np.flatnonzero(np.diff(cols) >= max(4, core.h * 0.18))
    if not 1 <= len(gaps) <= 3:
        return 0
    marks = np.split(cols, gaps + 1)
    centers, tops = [], []
    for span in marks:
        if span[-1] - span[0] > 0.32 * core.h:
            return 0
        rows = np.flatnonzero(outside[:, span].any(1))
        if rows[-1] - core.y2 > 1.3 * core.h or rows[-1] - rows[0] < 0.45 * core.h:
            return 0
        # Look for a long thin stroke and a separate, centered dot.
        split = np.flatnonzero(np.diff(rows) > 1)
        if len(split) != 1 or split[0] < 0.35 * core.h or split[0] < 0.55 * len(rows):
            return 0
        centers.append(float(span.mean()))
        tops.append(int(rows[0]))
    spacing = np.diff(centers)
    if np.ptp(tops) > 0.16 * core.h or spacing.max() > 1.4 * spacing.min():
        return 0
    return len(marks)


def _stop_before_rule(ink, box):
    """Keep an aligned decorative line below a short vertical caption untouched."""
    if box.h <= 1.5 * box.w or box.h > 4 * box.w or box.w < 10:
        return None
    rows = np.flatnonzero(ink.any(axis=1))
    gaps = np.flatnonzero(np.diff(rows) >= 5)
    if not len(gaps):
        return None
    start = max(int(rows[gaps[-1]]) + 1, box.y2 + 1)
    below = ink[start:]
    if not below.any():
        return None
    rule = balloons._bounds(below, 0, ink.shape[1])
    if (
        rule.w <= max(2, 0.10 * box.w)
        and rule.h > max(10, 0.80 * box.w)
        and abs(rule.x1 + rule.x2 - box.x1 - box.x2) < 0.55 * box.w
        and rule.y1 >= 3
        and rule.crop(below).any(1).mean() > 0.85
    ):
        return start + rule.y1 - 1
    return None


def _paper(rgb, box, *, heading=False, shared=False):
    """No reliance on image-wide proportions, which vary with reader zoom and gutters."""
    height, width = rgb.shape[:2]
    if min(box.w, box.h) < 6 or max(box.w, box.h) > 900:
        return None
    # A short utterance often occupies under one third of a panel-height
    # rectangular label. Leave enough context to confirm both end rules.
    margin = 150 if box.w <= 48 and 1.5 * box.w <= box.h <= 115 else 96
    window = box.pad(max(margin, min(250, round(1.3 * max(box.w, box.h)))), width, height)
    if window.w * window.h > 900_000:
        return None
    tone = window.crop(rgb)[:, :, 1]
    sample = balloons._offset(box, -window.x1, -window.y1)
    patch = sample.crop(tone)
    if np.mean(patch >= 202) < 0.42:
        if np.mean(patch <= 53) < 0.52:
            return None
        tone = 255 - tone
    for repair in (False, True):
        found = _interior(tone, sample, window, width, height, repair)
        if found is None:
            continue
        inside, plane, x, y = found
        h, w = inside.shape
        if w < 0.78 * box.w or h < 0.78 * box.h:
            continue
        local = balloons._offset(box, -x, -y)
        core = local.pad(0, w, h)
        # The empty corners of a diagonal pair are outside the paper.
        # Only the joint detector can use the whole contour in that case.
        coverage = 0.58 if shared else 0.80
        if core.w <= 0 or core.h <= 0 or core.crop(inside).sum() < coverage * box.w * box.h:
            continue
        if repair:
            _recover_strokes(inside, plane, core)
        ink = (inside != 0) & (plane < 164)
        count = np.count_nonzero(ink)
        if not 0.02 * box.w * box.h < count < 0.39 * w * h:
            continue
        if shared:
            return inside, ink, x, y
        # Do not place a caption over a neighbor sharing the same open field.
        stop = _stop_before_rule(ink, core)
        if stop is not None:
            inside, ink, h = inside[:stop], ink[:stop], stop
            count = np.count_nonzero(ink)
        # A tilted caption above a pictogram can fill the entire header of
        # a framed sign. Stop the usable paper in the clear band between
        # them so a large icon below neither rejects nor enlarges the mask.
        if (
            heading
            and 0.78 * w <= box.w <= 1.08 * w
            and core.y1 < 0.65 * core.h
            and core.y2 < 0.53 * h
            and np.mean(inside[core.y1 : core.y2]) > 0.85
        ):
            rows = np.flatnonzero(ink.any(axis=1))
            after = int(rows.searchsorted(core.y2))
            if (
                0 < after < len(rows)
                and rows[after] - rows[after - 1] >= max(6, 0.12 * core.h)
                and np.count_nonzero(ink[: core.y2]) > 0.5 * count
            ):
                h = min(int(rows[after]) - 1, core.y2 + round(0.22 * core.h))
                inside, ink = inside[:h], ink[:h]
                count = np.count_nonzero(ink)
        owned = core.pad(4, w, h)
        if box.h >= 2 * box.w or (box.h > box.w and box.w < 0.37 * w):
            # A final vertical stop or a short suffix often falls below DB's crop.
            owned = owned._replace(y2=min(h, core.y2 + min(box.w + 3, h // 4)))
        if np.count_nonzero(owned.crop(ink)) < 0.92 * count and not _terminal_marks(ink, core):
            # Separate detector groups can already own the two sides of a
            # step. Cut the *paper* at the learned gutter too, otherwise
            # each group mistakes the other side for an extra column.
            choice = predict(inside, ink)
            if not choice:
                continue
            first = (core.y1 + core.y2 if choice.axis else core.x1 + core.x2) < 2 * choice.cut
            cut = choice.cut
            if choice.axis:
                start, end = (0, cut) if first else (cut, h)
                inside, ink, y = inside[start:end], ink[start:end], y + start
            else:
                start, end = (0, cut) if first else (cut, w)
                inside, ink, x = inside[:, start:end], ink[:, start:end], x + start
            h, w = inside.shape
            claimed = balloons._offset(box, -x, -y).pad(4, w, h)
            if (
                claimed.w <= 0
                or claimed.h <= 0
                or np.count_nonzero(claimed.crop(ink)) < 0.92 * np.count_nonzero(ink)
            ):
                continue
        return inside, ink, x, y
    return None


def _chord(values, center):
    if not 0 <= center < len(values) or not values[center]:
        return None
    edges = np.flatnonzero(np.diff(np.r_[False, values, False]))
    i = edges.searchsorted(center, side="right")
    return int(edges[i - 1]), int(edges[i])


def _inscribe(paper, box):
    """Maximize usable area near the body center. Median chords ignore tails."""
    h, w = paper.shape
    cx, cy = (box.x1 + box.x2) // 2, (box.y1 + box.y2) // 2
    if not (0 <= cx < w and 0 <= cy < h and paper[cy, cx]):
        return None

    def middle(mask, center, size, axis):
        band = mask[max(0, center - size // 3) : center + size // 3 + 1]
        span = _chord(band.mean(axis=0) >= 0.72, axis)
        return sum(span) // 2 if span else axis

    cx = middle(paper, cy, box.h, cx)
    cy = middle(paper.T, cx, box.w, cy)
    chord = _chord(paper[:, cx], cy)
    if not chord:
        return None
    top, bottom = chord
    best, room = 0, None
    for ratio in (0.54, 0.63, 0.71, 0.8, 0.9, 1.0):
        dy = round((bottom - top) * ratio * 0.5)
        y1, y2 = max(top, cy - dy), min(bottom, cy + dy)
        span = _chord(paper[y1:y2].all(axis=0), cx)
        if not span:
            continue
        x1, x2 = span
        dx = max(2, round(0.047 * (x2 - x1)))
        pad = max(2, round(0.045 * (y2 - y1)))
        candidate = Box(x1 + dx, y1 + pad, x2 - dx, y2 - pad)
        if candidate.w < max(10, box.w * 0.61) or candidate.h < max(10, box.h * 0.48):
            continue
        score = candidate.w * candidate.h
        # When a pair of upright columns fills the sides of an oval, keep
        # enough width to typeset a short reply horizontally as well.
        if box.h > 1.1 * box.w:
            score *= min(1.0, candidate.w / (1.26 * box.w))
        if score > best:
            best, room = score, candidate
    return room


def _neutral_room(rgb, inside, local, room, x, y):
    """A very pale colored scene can connect two lobes of white speech paper."""
    h, w = inside.shape
    core = local.pad(0, w, h)
    if min(core.w, core.h) < 9:
        return room
    pixels = rgb[y : y + h, x : x + w]
    sample = room.crop(pixels)
    if sample.size == 0 or np.mean(np.ptp(sample, axis=2) >= 10) < 0.025:
        return room
    # Do not whiten or resize a tinted balloon. Require neutral, nearly
    # white paper under the actual lettering before trimming the periphery.
    base = core.crop(pixels)
    if np.mean(base.min(axis=2) >= 246) < 0.54:
        return room
    tint = (np.ptp(pixels, axis=2) >= 10) & (pixels[:, :, 1] >= 190)
    if core.crop(tint).mean() > 0.12:
        return room
    broad = cv2.morphologyEx(tint.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Keep highlights inside the balloon. Only trim color connected to
    # the contour, so colored glyphs and small compression halos stay put.
    mask = np.uint8(inside != 0)
    n, regions = cv2.connectedComponents(broad & mask)
    if n <= 1:
        return room
    rim = mask != cv2.erode(mask, None, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    exterior = np.zeros(n, dtype=bool)
    exterior[regions[rim]] = True
    exterior[0] = False
    edge = exterior[regions]
    if room.crop(edge).mean() < 0.02:
        return room
    alt = _inscribe((inside != 0) & ~edge, local)
    return alt if alt and alt.w * alt.h >= 0.48 * room.w * room.h else room


def _bounded_tint(rgb, mask, x, y):
    for plane, shape, left, top in (
        (rgb, mask, x, y),
        (rgb.transpose(1, 0, 2), mask.T, y, x),
    ):
        h, w = shape.shape
        rows = np.linspace(h // 8, h - 1 - h // 8, 16, dtype=int)
        band = shape[rows]
        first = band.argmax(1) + left
        last = w - 1 - band[:, ::-1].argmax(1) + left
        points = np.r_[first, last]
        valid = (points > 1) & (points < plane.shape[1] - 2)
        if not valid.any():
            continue
        rows = np.tile(rows, 2)[valid] + top
        points = points[valid]
        # Use the strongest jump across the antialiased stroke rather
        # than comparing two distant pixels on either side of a hairline.
        strip = plane[rows[:, None], points[:, None] + np.arange(-2, 3)].astype(np.int16)
        change = np.ptp(strip, axis=1).max(axis=1)
        if np.mean(change > 24) < 0.45:
            return False
    return True


def _shaded(rgb, box, window, core, color):
    """Find strokes separately from the contour on a multitone fill.

    A diagonal highlight can have almost the same contrast as the ink.
    A broad colour band must enclose the entire detection with a margin.
    Preserve the stricter contour path when the text touches an edge.
    """
    height, width = rgb.shape[:2]
    sample = window.crop(rgb)
    near = cv2.inRange(sample, color - 94, color + 94)
    # A neutral border or page can sit within the broad range. Retain
    # overexposed highlights where the colour channels clip together.
    r, g, b = cv2.split(sample)
    peak = cv2.max(r, cv2.max(g, b))
    saturation = peak - cv2.min(r, cv2.min(g, b))
    near[(peak < 216) & (saturation < max(18, 0.32 * np.ptp(color)))] = 0
    found = _interior(near, core, window, width, height, False)
    if not found:
        return None
    inside, plane, x, y = found
    h, w = inside.shape
    anchor = balloons._offset(box, -x, -y)
    if (
        min(anchor.x1, anchor.y1, w - anchor.x2, h - anchor.y2) < 3
        or w * h > 12 * box.w * box.h
        or anchor.pad(3, w, h).crop(inside).mean() < 0.998
        or not _bounded_tint(rgb, inside, x, y)
    ):
        return None
    # A stroke is narrow in at least one direction. Thick glyphs can
    # also have a solid core outside the colour band, even on dark paper.
    region = rgb[y : y + h, x : x + w]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright = cv2.morphologyEx(region, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(region, cv2.MORPH_BLACKHAT, kernel)
    detail = cv2.max(bright, dark).max(axis=2)
    interior = cv2.erode(inside, np.ones((7, 7), np.uint8), borderValue=0) != 0
    ink = ((detail >= 32) | (plane == 0)) & interior
    # Require the prominent strokes to belong to this detection before
    # lowering the threshold locally to include lighter strokes within it.
    owner = anchor.pad(max(4, min(10, box.w // 8)), w, h)
    count = ink.sum()
    if not 0.015 * box.w * box.h < count < 0.37 * w * h or owner.crop(ink).sum() < 0.90 * count:
        return None
    signal = anchor.crop(detail)
    threshold = np.clip(0.24 * np.percentile(signal, 94), 12, 32)
    if threshold < 32:
        anchor.crop(ink)[:] |= (signal >= threshold) & anchor.crop(interior)
    return inside, ink, x, y


def _tinted(rgb, box, *, shared=False, shaded_only=False):
    """Find a bounded fill by colour, independent of the luminance of its ink."""
    height, width = rgb.shape[:2]
    if min(box.w, box.h) < 7 or max(box.w, box.h) > 900:
        return None
    sample = box.crop(rgb)[:: max(1, box.h // 64), :: max(1, box.w // 64)].reshape(-1, 3)
    color = np.median(sample, axis=0)
    if color.min() > 237 or color.max() < 18:
        return None
    distance = np.max(np.abs(sample - color), axis=1)
    spread, contrast = np.percentile(distance, (50, 96))
    window = box.pad(max(85, min(260, round(1.4 * max(box.w, box.h)))), width, height)
    if window.w * window.h > 900_000:
        return None
    core = balloons._offset(box, -window.x1, -window.y1)
    if not shared and np.ptp(color) >= 34 and spread <= 58 and contrast >= 50:
        field = _shaded(rgb, box, window, core, np.rint(color))
        if field is not None:
            return field
    if shaded_only or spread > 37 or contrast < max(39, spread * 2):
        return None
    # Allow a gradient but keep a dark outline distinct from a deep tint.
    tolerance = min(72, max(26, 2.3 * spread + 14), max(18, color.max() * 0.45))
    near = cv2.inRange(window.crop(rgb), color - tolerance, color + tolerance)
    found = _interior(near, core, window, width, height, False)
    if not found and shared:
        # Dense text in two diagonal lobes can leave little connected fill.
        # Verify the retraced interior against the original colour and rim.
        found = _interior(near, core, window, width, height, True)
    if not found:
        return None
    inside, plane, x, y = found
    h, w = inside.shape
    anchor = balloons._offset(box, -x, -y).pad(0, w, h)
    if anchor.w <= 0 or anchor.h <= 0 or anchor.crop(inside).sum() < 0.75 * box.w * box.h:
        return None
    # A search tolerance can carve a fictitious rectangle out of a smooth
    # gradient. Check for a physical colour edge across both axes, so a
    # sound effect over dark artwork is not promoted to dialogue.
    if not _bounded_tint(rgb, inside, x, y):
        return None
    # A printed stroke can meet the rim in a downsampled image. Only
    # bridge small inward dents inside the detection, with a pixel of
    # clearance from the convex envelope. Never bridge a balloon waist.
    if not shared and not anchor.crop(inside).all():
        hull = cv2.convexHull(cv2.findNonZero(inside))
        envelope = cv2.fillConvexPoly(np.zeros_like(inside), hull, 1)
        if envelope.sum() <= 1.10 * inside.sum():
            safe = cv2.erode(envelope, np.ones((3, 3), np.uint8), borderValue=0)
            core = anchor.pad(1, w, h)
            # The outside shoulders of a stepped bubble can lie within
            # its convex hull as well. Reject any pocket extending much
            # beyond the OCR anchor, even if the total missing area is small.
            holes = safe & (inside == 0)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(holes)
            votes = np.bincount(core.crop(labels).ravel(), minlength=n)
            sizes = stats[:, cv2.CC_STAT_AREA]
            keep = (votes >= 0.90 * sizes) & (sizes <= 0.055 * w * h)
            keep[0] = False
            inside[keep[labels]] = 1
    ink = (inside > 0) & (plane == 0)
    if not 0.015 * box.w * box.h < ink.sum() < 0.37 * w * h:
        return None
    # Holes in a panel, or the lettering in a neighbouring lobe, must not
    # be silently attributed to this detection.
    owner = anchor.pad(max(4, min(10, box.w // 8)), w, h)
    if not shared and owner.crop(ink).sum() < 0.91 * ink.sum():
        return None
    return inside, ink, x, y


def typeset(rgb: np.ndarray, group: Bubble) -> tuple[Box | None, PaperMask | None]:
    """Return an independent layout rectangle and an optional verified eraser mask."""
    box = group.box
    heading = (
        group.orientation == "horizontal"
        and len(group.lines) == 1
        and group.score >= 0.90
        and box.w >= max(65, 2.6 * box.h)
    )
    paired = group.paper_slice is not None and group.bubble_box is not None
    tinted = paired
    found = group.paper_slice or _paper(rgb, box, heading=heading)
    if not found:
        found = _tinted(rgb, box)
        tinted = found is not None
    if not found:
        return None, None
    inside, ink, x, y = found
    local = balloons._offset(box, -x, -y)
    if (
        tinted
        and not paired
        and group.orientation == "horizontal"
        and len(group.lines) == 1
        and max(-local.x1, local.x2 - inside.shape[1]) > max(4, 0.14 * box.h)
    ):
        # A brick or a strip between panel lines can resemble tinted
        # paper. If it would cut off the end of one detected line, leave
        # the full caption to the outside-text eraser instead.
        return None, None
    if paired:
        room = group.bubble_box
    else:
        room = _inscribe(inside, local)
        if room is None:
            return None, None
        if group.paper_slice:
            room = _neutral_room(rgb, inside, local, room, x, y)
        room = balloons._offset(room, x, y)
    if min(room.x2, box.x2) <= max(room.x1, box.x1) or min(room.y2, box.y2) <= max(room.y1, box.y1):
        return None, None
    # Only strokes attributed to the detected group may be removed. Exclude
    # the outline even if a corner of the eraser extends beyond the contour.
    h, w = inside.shape
    mask = np.zeros_like(inside)
    owned = local.pad(3, w, h)
    if group.orientation == "vertical" and (box.h >= 2 * box.w or box.w < 0.37 * w):
        owned = owned._replace(y2=min(h, local.y2 + min(box.w + 3, h // 4)))
    marks = _terminal_marks(ink, local.pad(0, w, h)) if group.orientation == "horizontal" else 0
    if marks or paired:
        mask[:] = ink
    else:
        owned.crop(mask)[:] = owned.crop(ink)
    if group.orientation == "vertical" and local.h > 1.5 * local.w:
        # A separate vertical ellipsis may occupy a narrow column on the
        # left. Include only an aligned series of tiny, evenly spaced dots.
        extra = ink & (mask == 0)
        if extra.any():
            dot_box = balloons._bounds(extra, 0, w)
            if (
                dot_box.w <= max(3, 0.22 * local.w)
                and dot_box.x2 < local.x1
                and local.x1 - dot_box.x2 < 1.25 * local.w
                and dot_box.y1 >= local.y1 - 5
                and dot_box.y2 <= owned.y2
                and balloons._trailing_dots(extra, 0)
            ):
                mask[extra] = 1
    if not mask.any():
        return room, None
    margin = cv2.dilate(mask, np.ones((5, 5), np.uint8)) & inside
    # Neutral interiors keep the existing strict white/black fill contract.
    surface = rgb[y : y + h, x : x + w][(inside != 0) & (margin == 0)]
    if len(surface) < 0.30 * w * h:
        return room, None
    color = np.median(surface, axis=0).astype(int)
    flat = np.mean(np.max(np.abs(surface - color), axis=1) <= 6) >= 0.88
    if not tinted and (not (color.min() >= 241 or color.max() <= 14) or not flat):
        return room, None
    bounds = balloons._offset(balloons._bounds(mask, 0, w), x, y)
    field = None
    if tinted and not flat:
        # Reconstruct shading only from the verified interior. A sample
        # across the outline would pull the surrounding artwork into the fill.
        known = ((inside != 0) & (margin == 0)).astype(np.float32)
        region = rgb[y : y + h, x : x + w]
        field = bg_blender.spread_color(region, known)
        field = np.rint(field).clip(0, 255).astype(np.uint8)
        if not paired and owned.crop(inside).mean() < 0.998:
            field = bg_blender.refine_shading(region, inside, margin, field)
    return room, PaperMask(bounds, margin, inside, x, y, color, marks, field)


def clip_label(box: Box, text: Box, regions, *, stacked=False):
    """Protect foreground paper when it overlaps the corner of a solid sign."""
    min_ratio = 0.72 if stacked else 1.45
    if text.h < 8 or text.w < text.h * min_ratio or box.w * box.h > 400_000:
        return None
    occupied = None
    for bounds, inside in regions:
        if bounds.w * bounds.h < 1.5 * box.w * box.h:
            continue
        overlap = Box(
            max(box.x1, bounds.x1),
            max(box.y1, bounds.y1),
            min(box.x2, bounds.x2),
            min(box.y2, bounds.y2),
        )
        if min(overlap.w, overlap.h) < 2:
            continue
        if occupied is None:
            occupied = np.zeros((box.h, box.w), np.uint8)
        target = balloons._offset(overlap, -box.x1, -box.y1)
        source = balloons._offset(overlap, -bounds.x1, -bounds.y1)
        target.crop(occupied)[:] |= source.crop(inside)
    if occupied is None or not 0.015 < occupied.mean() < 0.48:
        return None
    pad = max(2, min(6, round(0.10 * text.h)))
    block = cv2.dilate(occupied, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    local = balloons._offset(text, -box.x1, -box.y1).pad(0, box.w, box.h)
    if min(local.w, local.h) <= 0 or not local.crop(block).any():
        return None
    # Only erase on the sign. Leave narrow rules in the outer margin intact.
    alpha = np.zeros_like(occupied)
    local.pad(2, box.w, box.h).crop(alpha)[:] = 255
    # Dark plates also have their own measured contour. Keep a narrow
    # two-pixel stroke guard there, with wider breathing room for the type.
    edge = cv2.dilate(occupied, np.ones((5, 5), np.uint8)) if stacked else block
    alpha[edge > 0] = 0
    # Reserve a typesetting rectangle on the remaining side of the contour.
    best = 0
    room = None
    for inset in (0, round(0.10 * local.h), round(0.19 * local.h)):
        y1, y2 = local.y1 + inset, local.y2 - inset
        span = ~block[y1:y2, local.x1 : local.x2].any(axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False, span, False]))
        for start, end in edges.reshape(-1, 2):
            if end - start < max(15, 0.42 * local.w):
                continue
            size = int(end - start) * (y2 - y1)
            if size > best:
                best = size
                lft = box.x1 + local.x1 + int(start)
                room = Box(lft, box.y1 + y1, lft + int(end - start), box.y1 + y2)
    if room is None:
        return None
    return room, alpha


def dark_sign(rgb, box, text, regions):
    """Recognize a single continuous black plate behind a white speech bubble."""
    result = clip_label(box, text, regions, stacked=True)
    if result is None:
        return None
    room, alpha = result
    pixels = box.crop(rgb)
    valid = alpha != 0
    if valid.sum() < 0.37 * box.w * box.h:
        return None
    # Trace the plate before clipping against the balloon. Clipping first
    # can open the white letters onto the outside of the contour.
    dark = pixels.max(axis=2) < 40
    if dark[valid].mean() < 0.50 or (pixels.min(axis=2)[valid] > 202).mean() < 0.05:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < 0.81 * dark.sum():
        return None
    plate = np.uint8(labels == k)
    contours, _ = cv2.findContours(plate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(plate, contours, -1, 1, cv2.FILLED)
    shape = balloons._offset(room, -box.x1, -box.y1)
    if shape.crop(plate).mean() < 0.90:
        return None
    alpha[plate == 0] = 0
    color = np.median(pixels[labels == k], axis=0).astype(int)
    return room, alpha, color


def eraser(data: PaperMask, box: Box, complex_bg: bool, *, rgb=None):
    """Align a verified stroke mask to the source box. Keep solid paper cheap."""
    _, mask, inside, x, y, color, _, field = data
    h, w = mask.shape
    local = balloons._offset(box, -x, -y)
    if (
        field is None
        and not complex_bg
        and local.pad(0, w, h) == local
        and local.crop(inside).all()
    ):
        return None
    clipped = local.pad(0, w, h)
    target = balloons._offset(clipped, -local.x1, -local.y1)
    alpha = np.zeros((box.h, box.w), np.uint8)
    target.crop(alpha)[:] = clipped.crop(mask) * 255
    fill = color
    if field is not None:
        fill = np.empty((*alpha.shape, 3), np.uint8)
        fill[:] = color
        target.crop(fill)[:] = clipped.crop(field)
    if rgb is not None and color.max() <= 165 and alpha.size <= 170_000:
        surface = np.zeros_like(alpha)
        target.crop(surface)[:] = clipped.crop(inside)
        fill = scene_edge.close_light_strokes(box.crop(rgb), surface, alpha, color, fill)
    return alpha, fill
