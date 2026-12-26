"""Recover small stepped bubbles and white balloons cut by the actual page edge."""

from functools import reduce

import cv2
import numpy as np

from app.ocr import balloons, small_text
from app.ocr.balloon_rank import predict
from app.ocr.detector import Box
from app.ocr.merger import Bubble, sort_bubbles


def _seal(edge, limit):
    # Ink that touches the actual image edge is an open hole. Only bridge
    # short gaps flanked by paper; never extend the outside of a balloon.
    positions = np.flatnonzero(edge)
    widths = np.diff(positions)
    for i in np.flatnonzero((widths > 1) & (widths <= limit)):
        edge[positions[i] : positions[i + 1]] = True


def _patches(rgb, *, short=False, bright=False):
    # Stripe the connected-component map so a scrolling page does not
    # allocate a whole second page of int32 labels. Overlap covers small pairs.
    height, width = rgb.shape[:2]
    if width < 32 or height < 48:
        return
    # Some readers add a white spacer above a panel clipped through the
    # top of a balloon. Ignore just that empty strip for connectivity. All
    # boxes below are still in the coordinates of the unmodified page.
    threshold = 251 if bright else (216 if short else 180)
    rows = np.flatnonzero((rgb[: min(320, height), :, 1] <= threshold).any(axis=1))
    first = int(rows[0]) if len(rows) and rows[0] >= 3 else 0
    stride = max(512, 1_500_000 // width)
    for start in range(first, height, stride):
        end = min(height, start + stride + 256)
        plane = rgb[start:end, :, 1]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (plane > threshold).astype(np.uint8), connectivity=4
        )
        x, y, w, h, area = stats.T
        edge = (x == 0) | (x + w == width) | (start + y == first) | (start + y + h == height)
        valid = (
            (w >= 22)
            & (h >= 46)
            & (h >= (0.90 if short else 1.08) * w)
            & (h <= 6 * w)
            # A thin outline can close just below the page edge.
            & (h <= np.where(edge | (start + y - first <= w // 3), 580, 210))
            & (area >= 0.44 * w * h)
            & (area <= 0.94 * w * h)
            & (w < width)
            & (h < height)
        )
        valid[0] = False
        if short:
            valid &= (w <= 190) & (h <= 210) & (area >= 0.54 * w * h) & ~edge
        if start != first:
            valid &= y > 0
        if end < height:
            valid &= (y < stride) & (y + h < end - start)
        for k in np.flatnonzero(valid):
            a, b, dx, dy = map(int, stats[k, :4])
            sheet = labels[b : b + dy, a : a + dx] == k
            tone = plane[b : b + dy, a : a + dx]
            if np.mean(tone[sheet] >= 235) < 0.86:
                continue
            if edge[k]:
                limit = max(3, dx // 5)
                if not a:
                    _seal(sheet[:, 0], limit)
                if a + dx == width:
                    _seal(sheet[:, -1], limit)
                if start + b == first:
                    _seal(sheet[0], limit)
                if start + b + dy == height:
                    _seal(sheet[-1], limit)
            contour, _ = cv2.findContours(
                sheet.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            inside = np.zeros_like(tone)
            cv2.drawContours(inside, contour, -1, 1, cv2.FILLED)
            ink = (inside != 0) & (tone < 172)
            if not 0.012 <= ink.mean() < 0.35:
                continue
            # A white gutter may enclose the entire balloon as a hole.
            if np.count_nonzero(inside) - area[k] > 0.36 * dx * dy:
                continue
            region = Box(a, b + start, a + dx, b + start + dy)
            yield region, inside, ink, bool(edge[k])
        if end == height:
            break


def _padded(paper, box, source, width, height):
    # Preserve the visible border. At a real page edge ink may have zero
    # padding. Never demand three white pixels beyond the image boundary.
    h, w = paper.shape
    for pad in range(balloons.erase_margin(box), 0, -1):
        margin = box.pad(pad, w, h)
        if (
            (margin.x1 == 0 and source.x1 > 0 and box.x1 < pad)
            or (margin.y1 == 0 and source.y1 > 0 and box.y1 < pad)
            or (margin.x2 == w and source.x2 < width and box.x2 + pad > w)
            or (margin.y2 == h and source.y2 < height and box.y2 + pad > h)
        ):
            continue
        if margin.crop(paper).all():
            return balloons._offset(margin, source.x1, source.y1)
    return None


def _belongs(line, box):
    x = (line.box.x1 + line.box.x2) / 2
    y = (line.box.y1 + line.box.y2) / 2
    return box.x1 <= x < box.x2 and box.y1 <= y < box.y2


def short_replies(rgb, groups, detect, direction, lang):
    """Recheck a tiny upright reaction in a wider, otherwise empty balloon.

    Some scans lose the main kana, ellipsis and question mark together.
    A brighter paper threshold seals fine rules, but the local detector
    must confirm at least one character before any new text is admitted.
    """
    if not any(g.orientation == "vertical" for g in groups):
        return groups
    height, width = rgb.shape[:2]
    found = []
    retries = 0
    # On almost-white scans a hairline may disappear into the gutter at
    # the ordinary cutoff. Require centered upright ink and independent
    # detector evidence on both sides of the long gap on the second pass.
    for region, paper, ink, confirm_pair in _reply_patches(rgb, groups, lang):
        if retries >= 4:
            break
        if paper.mean() < 0.70 or any(
            small_text._coverage(region, g.box) > 0.12 or small_text._coverage(g.box, region) > 0.16
            for g in (*groups, *found)
        ):
            continue
        local = balloons._bounds(ink, 0, region.w)
        if not (
            6 <= local.w <= 0.58 * region.w
            and max(1.55 * local.w, 0.22 * region.h) <= local.h <= min(8 * local.w, region.h - 5)
            and 0.04 < local.crop(ink).mean() < 0.50
            and abs(local.x1 + local.x2 - region.w) < 0.34 * region.w
            and abs(local.y1 + local.y2 - region.h) < 0.43 * region.h
        ):
            continue
        room = balloons._room(paper, local, 0, region.w)
        erase = _padded(paper, local, region, width, height)
        if not room or not erase:
            continue
        retries += 1
        box = balloons._offset(local, region.x1, region.y1)
        evidence = [
            d
            for d in small_text._rescan(rgb, region.pad(1, width, height), 2, detect)
            if d.score >= 0.78 and _belongs(d, box) and d.box.h >= local.w * 0.60
        ]
        if not evidence or not any(
            d.box.w >= 0.54 * local.w and d.box.y1 < box.y1 + 0.5 * box.h for d in evidence
        ):
            continue
        if confirm_pair or local.h > 6 * local.w:
            strong = [d.box for d in evidence if d.score >= 0.90]
            if not any(
                b.y1 - a.y2 >= 0.55 * local.w and abs(b.x1 + b.x2 - a.x1 - a.x2) <= 0.65 * local.w
                for a in strong
                for b in strong
            ):
                continue
        layout = balloons._offset(room, region.x1, region.y1)
        found.append(Bubble(box, evidence, "vertical", bubble_box=layout, erase_box=erase))
    return sort_bubbles(groups + found, direction, lang) if found else groups


def _reply_patches(rgb, groups, lang):
    for region, paper, ink, _ in _patches(rgb, short=True):
        yield region, paper, ink, False
    if lang not in ("ja", "auto", "zh-CN", "zh-TW", "ko"):
        return
    if sum(g.orientation == "vertical" for g in groups) < 2:
        return
    # Pure-white paper, a thin column and a trailing ellipsis. The first
    # pass handles gray paper, so don't label a whole image of textured art.
    if np.mean(rgb[::7, ::7, 1] > 251) < 0.10:
        return
    for region, sheet, ink, _ in _patches(rgb, short=True, bright=True):
        if ink.mean() > 0.10:
            continue
        local = balloons._bounds(ink, 0, region.w)
        if local.w <= 0.42 * region.w and local.h > 3.5 * local.w:
            yield region, sheet, ink, True


def _single(rgb, patch, lines, detect, budget):
    """Claim isolated vertical ink before an adjacent illustration can join it."""
    region, paper, ink, edge = patch
    height, width = rgb.shape[:2]
    near_edge = (
        min(region.y1, height - region.y2) <= 2 * region.h
        or min(region.x1, width - region.x2) <= 2 * region.w
    )
    if region.h < 1.65 * region.w or not near_edge:
        return None
    local = balloons._bounds(ink, 0, region.w)
    # A short caption centered in a large, intact oval already has room
    # for horizontal text. Keep its original centered layout.
    if not edge and region.h > 210 and local.h < 0.65 * region.h:
        return None
    if not (
        5 <= local.w <= 0.78 * region.w
        and local.h >= max(2 * local.w, 0.44 * region.h)
        and local.crop(paper).all()
    ):
        return None
    # Don't preempt stepped lobes or the rectangular label path.
    box = balloons._offset(local, region.x1, region.y1)
    if predict(paper, ink) or balloons._split(paper, ink):
        return None
    if paper.mean() > 0.97 and balloons.column_frame(rgb, box):
        return None
    erase = _padded(paper, local, region, width, height)
    room = balloons._room(paper, local, 0, region.w)
    if not erase or not room:
        return None
    evidence = [d for d in lines if _belongs(d, region) and small_text._coverage(d.box, box)]

    def anchored():
        if not evidence:
            return False
        anchor = reduce(Box.union, (d.box for d in evidence))
        return (
            anchor.w <= 1.5 * region.w
            and anchor.h <= 1.5 * region.h
            and small_text._coverage(anchor.pad(max(5, box.w // 3), width, height), box) >= 0.90
        )

    if not anchored() and region.h <= 160 and local.w <= 24 and next(budget, None) is not None:
        # Never infer dialogue just from dark specks on white. Recheck the
        # narrow ink strip without giving the surrounding art a second vote.
        window = box.pad(min(10, max(5, local.w)), width, height)
        evidence.extend(d for d in small_text._rescan(rgb, window, 2, detect) if _belongs(d, box))
    if not anchored():
        return None
    layout = balloons._offset(room, region.x1, region.y1)
    # Tall, nearly rectangular balloons can use more than the middle 64%.
    # Extend along full white scanlines only. Never include the tail.
    span = paper[:, room.x1 : room.x2].all(axis=1)
    top, bottom = room.y1, room.y2
    inset = max(3, round(region.h * 0.09))
    while top > inset and span[top - 1]:
        top -= 1
    while bottom < region.h - inset and span[bottom]:
        bottom += 1
    layout = layout._replace(y1=region.y1 + top, y2=region.y1 + bottom)
    return Bubble(box, evidence, "vertical", bubble_box=layout, erase_box=erase)


def _possible_art(rgb, box, singles):
    # Only challenge broad, predominantly mid-tone patches next to verified paper.
    if not (28 <= box.w <= 300 and 0.85 * box.w < box.h < 2 * box.w):
        return False
    if not any(
        min(b.box.y2, box.y2) - max(b.box.y1, box.y1) > box.h * 0.45
        and 0 < max(box.x1 - b.box.x2, b.box.x1 - box.x2) < box.w * 1.3
        for b in singles
    ):
        return False
    crop = box.crop(rgb)
    green = crop[:, :, 1]
    return (
        np.mean(green < 110) < 0.1
        and np.mean(green > 235) < 0.06
        and np.mean(np.ptp(crop, axis=2) > 24) > 0.38
    )


def partition(rgb, raw, detect):
    """Keep paper ownership independent of transitive box adjacency."""
    pending, singles, deferred = list(raw), [], []
    height, width = rgb.shape[:2]
    budget = iter(range(4))
    for patch in _patches(rgb):
        single = _single(rgb, patch, pending, detect, budget)
        if single is None:
            if patch[3] or patch[0].h <= 210:
                deferred.append(patch)
            continue
        singles.append(single)
        pending = [d for d in pending if d not in single.lines]
    if singles:
        checked = []
        retries = 0
        for line in pending:
            if retries < 3 and _possible_art(rgb, line.box, singles):
                retries += 1
                window = line.box.pad(6, width, height)
                # A mouth and eye can independently score very highly. They
                # still don't form a continuous column on the second pass.
                repeated = small_text._rescan(rgb, window, 2, detect)
                if sum(small_text._coverage(d.box, line.box) for d in repeated) < 0.42:
                    continue
            checked.append(line)
        pending = checked
    return pending, singles, deferred


def recover(rgb, groups, detect, direction, lang, patches=None):
    height, width = rgb.shape[:2]
    pending = list(groups)
    recovered = []
    retries = 0
    for region, paper, ink, edge in _patches(rgb) if patches is None else patches:
        matched = [g for g in pending if all(_belongs(d, region) for d in g.lines)]
        if matched and all(g.bubble_box for g in matched) and len(matched) >= 2:
            continue
        option = predict(paper, ink)
        if option:
            limit = region.h if option.axis else region.w
            parts = [(option.first, 0, option.cut), (option.second, option.cut, limit)]
            rooms = (
                balloons._row_rooms(paper, parts)
                if option.axis
                else balloons._stacked_rooms(paper, parts)
            )
        elif (
            edge
            and len(matched) == 1
            and matched[0].orientation == "vertical"
            and not matched[0].bubble_box
        ):
            # A single open balloon still needs an OCR anchor. Do not erase
            # unrelated marks in the same component.
            box = balloons._bounds(ink, 0, region.w)
            absolute = balloons._offset(box, region.x1, region.y1)
            anchor = matched[0].box
            if (
                small_text._coverage(anchor.pad(max(5, anchor.w // 3), width, height), absolute)
                < 0.95
            ):
                continue
            parts = [(box, 0, region.w)]
            rooms = None
        else:
            continue
        if rooms is None:
            if option and option.axis:
                continue
            rooms = [balloons._room(paper, *part) for part in parts]
        if not all(rooms):
            continue
        lines = [d for g in matched for d in g.lines]
        boxes = [balloons._offset(part[0], region.x1, region.y1) for part in parts]
        if any(min(box.w, box.h) < 5 for box in boxes):
            continue
        # A weak response on a full page can miss an entire lobe. Ask the
        # existing detector for real evidence, only in that small neighborhood.
        if not all(any(_belongs(d, b) for d in lines) for b in boxes):
            if not option or retries >= 4 or region.h > 240:
                continue
            retries += 1
            lines = small_text._rescan(
                rgb, region.pad(5, width, height), min(4, 420 / region.h), detect
            )
        pair = []
        for box, (local, _, _), room in zip(boxes, parts, rooms, strict=True):
            evidence = [d for d in lines if _belongs(d, box)]
            erase = _padded(paper, local, region, width, height)
            if not evidence or not erase:
                break
            layout = balloons._offset(room, region.x1, region.y1)
            if not small_text._coverage(layout, box):
                break
            pair.append(Bubble(box, evidence, "vertical", bubble_box=layout, erase_box=erase))
        if len(pair) != len(parts):
            continue
        if len(pair) == 2 and any(
            small_text._coverage(other.erase_box, part.box) > 0
            for part, other in (pair, pair[::-1])
        ):
            continue
        pending = [g for g in pending if g not in matched]
        recovered.extend(pair)
    return sort_bubbles(pending + recovered, direction, lang) if recovered else groups
