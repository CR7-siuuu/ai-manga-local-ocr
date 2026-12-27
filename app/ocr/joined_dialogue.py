"""Split a joined contour only when OCR strokes support both passages."""

import cv2
import numpy as np

from app.ocr import balloons, joints, paper
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble, sort_bubbles


def _overlap(a, b):
    return max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))


def _surface(rgb, box):
    neutral = balloons._paper(rgb, box, wider=True)
    if neutral:
        return neutral[:4]
    return paper._tinted(rgb, box, shared=True)


def _cut_lines(lines, region):
    """Keep ordinary column detections. Clip a detector spanning the boundary."""
    retained = []
    for item in lines:
        b = item.box
        if _overlap(b, region) < 0.16 * b.w * b.h:
            continue
        cut = Box(
            max(b.x1, region.x1), max(b.y1, region.y1), min(b.x2, region.x2), min(b.y2, region.y2)
        )
        if min(cut.w, cut.h) >= 4:
            retained.append(item if b == cut else Detection(cut, item.score))
    return retained


def _lateral(inside, ink):
    """Two offset stacks of horizontal lines sharing a balloon outline."""
    h, w = inside.shape
    for candidate in joints.options(inside, ink):
        if candidate.axis:
            continue
        left, right = candidate.first, candidate.second
        # The weaker of the opposing notches relative to the paper height.
        # A lone tail or a column of wide word spaces is insufficient.
        if candidate.features[1] < 0.045 or left.x2 >= right.x1:
            continue
        if min(left.w, right.w) < 0.15 * w or min(left.h, right.h) < 0.23 * h:
            continue
        top, bottom = left.y1 - right.y1, left.y2 - right.y2
        if top * bottom > 0 and min(abs(top), abs(bottom)) >= 0.075 * h:
            return candidate
    return None


def _horizontal_rows(lines, ink, x, y):
    """Require recurring rows on both sides, even if DB joined a pair."""
    retained = [
        line for line in lines if balloons._offset(line.box, -x, -y).crop(ink).any()
    ]
    retained.sort(key=lambda line: line.box.y1)
    rows = [line.box for line in retained if line.box.w >= 1.1 * line.box.h]
    if len(rows) < 2 or rows[-1].y1 - rows[0].y1 < 0.75 * rows[0].h:
        return None
    return retained


def _parts(inside, ink, x, y, cut, lines, vertical):
    h, w = inside.shape
    parts = []
    # Text near the junction can extend a few pixels into the opposite
    # half above or below its neighbour. The immutable OCR crops stay
    # separate. Give those pixels to the only passage occupying that row.
    ownership = None
    if not cut.axis and cut.first.x2 == cut.second.x1:
        rows, cols = np.ogrid[:h, :w]
        first = (rows >= cut.first.y1) & (rows < cut.first.y2)
        second = (rows >= cut.second.y1) & (rows < cut.second.y2)
        on_left = np.broadcast_to(cols < cut.cut, (h, w)).copy()
        close = np.abs(cols - cut.cut) <= max(2, round(0.04 * w))
        np.copyto(on_left, first, where=close & (first != second))
        ownership = (on_left, ~on_left)
    for i, bounds in enumerate((cut.first, cut.second)):
        if min(bounds.w, bounds.h) < 5:
            return None
        if cut.axis:
            region = Box(0, cut.cut if i else 0, w, h if i else cut.cut)
        else:
            region = Box(cut.cut if i else 0, 0, w if i else cut.cut, h)
        area = balloons._offset(region, x, y)
        mask = region.crop(inside)
        pixels = region.crop(ink)
        local = balloons._offset(bounds, -region.x1, -region.y1)
        supported = _cut_lines(lines, area)
        if not vertical and not cut.axis:
            supported = _horizontal_rows(supported, pixels, area.x1, area.y1)
        if not supported:
            return None
        # The supporting line can be a single detector box spanning the
        # junction. Never assign another lobe on the basis of a dot alone.
        evidence = np.zeros_like(mask)
        for line in supported:
            a = balloons._offset(line.box, -area.x1, -area.y1).pad(3, area.w, area.h)
            a.crop(evidence)[:] = 1
        if (evidence & pixels).sum() < 0.82 * pixels.sum():
            return None
        room = paper._inscribe(mask, local)
        if room is None:
            room = balloons._room(mask, local, 0, mask.shape[1])
        if room is None:
            return None
        # OCR may merge a whole Japanese column, but never read that
        # same uncut column for both IDs. Keep each pixel on one side.
        text = balloons._offset(bounds, x, y)
        layout = balloons._offset(room, area.x1, area.y1)
        if ownership is not None:
            # Keep the two alpha masks mutually exclusive even where the
            # padded rectangles overlap. Avoid allocating page-sized masks.
            margin = max(3, round(0.045 * w))
            expanded = region.pad(margin, w, h)
            area = balloons._offset(expanded, x, y)
            own = expanded.crop(ownership[i])
            mask = expanded.crop(inside) & own
            pixels = expanded.crop(ink) & own
        parts.append(
            Bubble(
                text,
                supported,
                "vertical" if vertical else "horizontal",
                bubble_box=layout,
                paper_slice=(mask, pixels, area.x1, area.y1),
            )
        )
    return parts


def _bridge(mask, pixels, area, other):
    """Continue a smooth interior boundary behind a single touching glyph.

    Coordinates face the seam, so the same test works above and below.
    Only extrapolate between two observed edges. Never paint the rule.
    """
    h, w = mask.shape
    if area.w > w * 0.42 or area.y1 > min(h // 3, other + area.w):
        return
    left, right = area.x1, area.x2
    border = min(max(6, area.w // 2), left - 1, w - right - 1)
    if border < 5:
        return
    edge = mask.argmax(0)
    if not mask[:, left - border : right + border].any(axis=0).all():
        return
    cols = np.r_[left - border : left, right : right + border]
    known = edge[cols]
    if known.max() > h * 0.30 or np.max(np.abs(np.diff(known.reshape(2, -1), axis=1))) > 3:
        return
    # Approximate a short arc only when the samples on both sides agree.
    mid = (left + right) / 2
    polynomial = np.polyfit(cols - mid, known, 2)
    error = np.abs(np.polyval(polynomial, cols - mid) - known)
    if error.max() > 1.4 or abs(polynomial[0]) * area.w > 0.7:
        return
    xs = np.arange(left, right)
    expected = np.ceil(np.polyval(polynomial, xs - mid)).astype(int)
    limit = edge[xs]
    bridge = (limit > expected) & (limit - expected <= 1.1 * area.w) & (expected >= 0)
    if not bridge.any():
        return
    # A character counter can leave a tiny island of paper in front of
    # the rest of its strokes. Fill behind it as far as the first cell only.
    rows = np.arange(h)[:, None]
    band = (rows >= expected) & (rows < expected + min(area.w, h // 5))
    missing = band & (mask[:, left:right] == 0)
    mask[:, left:right][missing] = 1
    pixels[:, left:right][missing] = True


def _separate_rims(rgb, group):
    """Two distinct interiors, even if a curved shared edge crosses a glyph."""
    if len(group.lines) != 2 or group.box.h < 3 * group.box.w:
        return None
    lines = sorted(group.lines, key=lambda line: line.box.y1)
    a, b = [line.box for line in lines]
    if (
        min(a.h, b.h) < 0.20 * group.box.h
        or min(a.h / a.w, b.h / b.w) < 1.6
        or b.y1 < a.y2 - 0.3 * min(a.h, b.h)
    ):
        return None
    fields = []
    for box in (a, b):
        core = box._replace(y1=box.y1 + box.h // 5, y2=box.y2 - box.h // 5)
        field = _surface(rgb, core)
        if not field:
            return None
        fields.append(field)
    top, bottom = fields
    if (
        top[3] >= bottom[3]
        or top[3] + len(top[0]) >= bottom[3] + len(bottom[0])
        or abs(top[3] + len(top[0]) - bottom[3]) > 0.34 * min(len(top[0]), len(bottom[0]))
    ):
        return None
    # Build independent masks from the visible interiors of both lobes.
    x, y = min(top[2], bottom[2]), top[3]
    w = max(xx + mask.shape[1] for mask, _, xx, _ in fields) - x
    h = bottom[3] + len(bottom[0]) - y
    inside = np.zeros((h, w), np.uint8)
    ink = np.zeros((h, w), bool)
    for i, (mask, pixels, xx, yy) in enumerate(fields):
        if top[3] + len(top[0]) > bottom[3] and b.y1 < top[3] + len(top[0]) + 2:
            limit = top[3] + len(top[0]) - bottom[3]
            local = balloons._offset(b, -xx, -yy)
            if i == 0:
                local = Box(local.x1, len(mask) - local.y2, local.x2, len(mask) - local.y1)
                _bridge(mask[::-1], pixels[::-1], local, limit)
            else:
                _bridge(mask, pixels, local, limit)
        roi = Box(xx - x, yy - y, xx - x + mask.shape[1], yy - y + len(mask))
        if np.count_nonzero(roi.crop(inside) & mask) > 0.01 * mask.sum():
            return None
        roi.crop(inside)[:] |= mask
        roi.crop(ink)[:] |= pixels
    cut = (a.y2 + b.y1) // 2 - y
    if not h // 4 < cut < 3 * h // 4:
        return None
    parts = []
    for i, line in enumerate(lines):
        area = Box(0, 0 if not i else cut, w, cut if not i else h)
        source = area.crop(inside)
        strokes = area.crop(ink)
        local = balloons._offset(line.box, -x, -(y + area.y1)).pad(0, w, area.h)
        if (
            local.w <= 0
            or local.h <= 0
            or local.crop(strokes).sum() < 0.74 * strokes.sum()
            or strokes.sum() < 15
        ):
            return None
        room = paper._inscribe(source, local)
        if not room:
            return None
        layout = balloons._offset(room, x, y + area.y1)
        parts.append(
            Bubble(
                line.box,
                [line],
                "vertical",
                bubble_box=layout,
                paper_slice=(source, strokes, x, y + area.y1),
            )
        )
    return parts


def _same_fill(rgb, a, b):
    """An oblique shadow through one coloured balloon can look like a gutter."""
    right, left = sorted((a, b), key=lambda box: -box.x1)
    height = min(left.y2, right.y2) - max(left.y1, right.y1)
    if (
        not 0.60 <= right.w / left.w <= 1.70
        or not 3 <= right.x1 - left.x2 <= 1.15 * max(left.w, right.w)
        or height < 0.55 * max(left.h, right.h)
    ):
        return False
    field = paper._tinted(rgb, a.union(b), shaded_only=True)
    if not field:
        return False
    inside, ink, x, y = field
    # A waist, a thin rule or another text run must still keep the IDs separate.
    hull = cv2.convexHull(cv2.findNonZero(inside))
    if inside.sum() < 0.955 * cv2.contourArea(hull):
        return False
    gap = ink[
        max(left.y1, right.y1) - y : min(left.y2, right.y2) - y,
        left.x2 - x + 1 : right.x1 - x - 1,
    ]
    return gap.mean() <= 0.09 and gap.mean(axis=0).max() <= 0.48


def _column_body(group):
    # Compression can attach the faint first glyph of the neighbouring
    # column to this one. Use the tall detection to measure their gap.
    if len(group.lines) == 2:
        body, mark = sorted((line.box for line in group.lines), key=lambda b: -b.h)
        if body.h >= 0.75 * group.box.h and max(mark.w, mark.h) <= 0.60 * body.w:
            return body
    return group.box


def _shaded_columns(rgb, groups, bands, direction, lang):
    columns = []
    for i, g in enumerate(groups):
        if (
            g.orientation == "vertical"
            and not (g.bubble_box or g.paper_slice or g.box in bands)
            and len(g.lines) <= 3
        ):
            body = _column_body(g)
            if 2.75 * body.w <= body.h < 13 * body.w:
                columns.append((i, g, body))
    taken, found = set(), []
    for n, (i, a, first) in enumerate(columns):
        if i in taken:
            continue
        for j, b, second in columns[n + 1 :]:
            if j in taken or not _same_fill(rgb, first, second):
                continue
            area = first.union(second)
            if area != a.box.union(b.box):
                continue
            # A detector can break off the top character of a faint column.
            # Only accept a small fragment contained in that same column.
            extra = [
                (k, g) for k, g in enumerate(groups) if k not in (i, j) and _overlap(g.box, area)
            ]
            if any(
                k in taken
                or g.bubble_box
                or g.paper_slice
                or g.box in bands
                or g.box.union(area) != area
                or max(g.box.w, g.box.h) > max(first.w, second.w)
                or not any(c.x1 <= g.box.x1 and g.box.x2 <= c.x2 for c in (first, second))
                for k, g in extra
            ):
                continue
            taken.update((i, j))
            taken.update(k for k, _ in extra)
            lines = a.lines + b.lines + [line for _, g in extra for line in g.lines]
            found.append(Bubble(area, lines, "vertical"))
            break
    if not found:
        return groups
    remaining = [g for i, g in enumerate(groups) if i not in taken]
    return sort_bubbles(remaining + found, direction, lang)


def refine(rgb, groups, bands, direction, lang):
    claimed = set()
    taken = set()
    found = []
    for index, group in enumerate(groups):
        box = group.box
        if (
            index in taken
            or group.paper_slice
            or box in bands
            or group.inclined_paragraph
            or not 44 <= box.h <= 920
            or box.w < 7
            or box.w > 650
            or box.h < 0.63 * box.w
        ):
            continue
        vertical = group.orientation == "vertical"
        if not vertical and len(group.lines) < 2:
            continue
        if vertical and len(group.lines) == 1 and not group.bubble_box:
            # Some detectors already return separate lines despite a
            # touching rule. Share the seam estimate, never the text IDs.
            for j, other in enumerate(groups):
                lower = other.box
                if (
                    j in taken
                    or len(other.lines) != 1
                    or other.orientation != "vertical"
                    or other.bubble_box
                    or other.paper_slice
                    or lower in bands
                    or not box.y2 - 2 <= lower.y1 <= box.y2 + 2.0 * box.w
                    or min(box.x2, lower.x2) - max(box.x1, lower.x1) < -0.8 * min(box.w, lower.w)
                ):
                    continue
                halves = _separate_rims(
                    rgb, Bubble(box.union(lower), group.lines + other.lines, "vertical")
                )
                if halves:
                    taken.update((index, j))
                    found.extend(halves)
                    break
            if index in taken:
                continue
        if vertical and len(group.lines) == 2 and not group.bubble_box:
            halves = _separate_rims(rgb, group)
            if halves:
                taken.add(index)
                found.extend(halves)
                continue
        # A horizontally typeset pair can be wider than it is high. Its
        # outline also need not fill the rectangle between the two voices.
        field = _surface(rgb, box)
        lateral = not vertical and len(group.lines) >= 3
        broad = lateral and not field
        if broad:
            field = paper._paper(rgb, box, shared=True)
        if not field:
            continue
        inside, ink, x, y = field
        h, w = inside.shape
        area = Box(x, y, x + w, y + h)
        if area in claimed:
            continue
        claimed.add(area)
        centers = [(d.box.x1 + d.box.x2) / 2 - x for d in group.lines if d.box.h > 1.6 * d.box.w]
        side = _lateral(inside, ink) if lateral else None
        if broad and side is None:
            continue
        option = side or joints.select(inside, ink, column_centers=centers)
        if option is None and vertical:
            boundary = None
            if len(group.lines) == 2:
                a, b = sorted([line.box for line in group.lines], key=lambda b: b.y1)
                if b.y1 >= a.y2 - 1:
                    boundary = (a.y2 + b.y1) // 2 - y
            option = joints.aligned_gap(inside, ink, boundary)
        if option is None:
            continue
        matched = [
            j for j, g in enumerate(groups) if _overlap(g.box, area) >= 0.80 * g.box.w * g.box.h
        ]
        if (
            index not in matched
            or len(matched) > 2
            or any(j in taken or groups[j].paper_slice or groups[j].box in bands for j in matched)
        ):
            continue
        if len(matched) == 2 and all(groups[j].bubble_box for j in matched):
            continue
        lines = [line for j in matched for line in groups[j].lines]
        if (
            not vertical
            and lang in ("ja", "zh-CN", "zh-TW", "auto")
            and not option.axis
            and len(lines) >= 4
            and all(b.h > 1.7 * b.w for b in (option.first, option.second))
            and sum(l.box.w < 0.48 * box.w and l.box.w < 1.8 * l.box.h for l in lines)
            >= (2 / 3) * len(lines)
        ):
            # Tiny columns often arrive as a grid of separate square glyphs.
            vertical = True
        if not vertical and not option.axis and side is None:
            continue
        parts = _parts(inside, ink, x, y, option, lines, vertical)
        if parts:
            if side and not vertical:
                # Preserve the order from the high lobe to the low lobe
                # even if both occupy the same band on an LTR page.
                for part in parts:
                    part.stack_box = area
            taken.update(matched)
            found.extend(parts)
    if taken:
        groups = sort_bubbles(
            [g for j, g in enumerate(groups) if j not in taken] + found, direction, lang
        )
    if lang in ("auto", "ja", "zh-CN", "zh-TW", "ko"):
        return _shaded_columns(rgb, groups, bands, direction, lang)
    return groups
