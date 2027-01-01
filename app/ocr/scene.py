"""Erase lettering printed directly over artwork without painting an entire box."""

import cv2
import numpy as np

from app.ocr import artwork, balloons, bg_blender, caption_ink, captions, scene_edge


def _screen(residual, valid, y, x):
    """Estimate a repeating ink pattern *after* subtracting the color ramp."""
    detail = cv2.cvtColor(residual, cv2.COLOR_RGB2GRAY)

    def pitch(data, known, a, b):
        reference = data[a, b]
        first = None
        for step in range(1, 17):
            shifted = b + step
            inside = shifted < data.shape[1]
            u, v = a[inside], shifted[inside]
            right = known[u, v]
            if right.sum() < 72:
                return None
            error = np.minimum(np.abs(reference[inside] - data[u, v]), 45)[right].mean()
            if step == 1:
                first = error
                if first < 3:
                    return None
            elif error < min(6.5, 0.56 * first):
                # JPEG can shift individual dots. Validate all phases in
                # both axes below before accepting a noisy local repeat.
                return step
        return None

    w = pitch(detail, valid, y, x)
    h = pitch(detail.T, valid.T, x, y) if w else None
    if not h:
        return None
    b, a = np.nonzero(valid)
    key = (b % h) * w + a % w
    n = np.bincount(key, minlength=h * w)
    if n.min() < 3:
        return None
    # Ignore isolated strokes that crossed a sample of the periodic texture.
    tile = np.column_stack([np.bincount(key, channel) / n for channel in residual[b, a].T])
    ok = np.abs(residual[b, a] - tile[key]).max(axis=1) < 16
    n = np.bincount(key[ok], minlength=h * w)
    if n.min() < 2 or ok.mean() < 0.90:
        return None
    tile = np.column_stack(
        [np.bincount(key[ok], channel) / n for channel in residual[b[ok], a[ok]].T]
    )
    if np.abs(tile - tile.mean(axis=0)).max() < 9:
        return None
    return np.tile(
        tile.astype(np.float32).reshape(h, w, 3), (len(valid) // h + 1, valid.shape[1] // w + 1, 1)
    )[: len(valid), : valid.shape[1]]


def _field(image, valid):
    # Use only nearby pixels outside the detection and neighboring balloons.
    y, x = np.nonzero(valid)
    if len(x) < 72:
        return None
    if len(x) > 2600:
        j = np.random.default_rng(0).choice(len(x), 2600, replace=False)
        y, x = y[j], x[j]
    design = np.column_stack((x, y, np.ones_like(x)))
    color = image[y, x].astype(np.float32)
    good = np.ones(len(x), bool)
    for _ in range(5):
        plane, _, rank, _ = np.linalg.lstsq(design[good], color[good], rcond=None)
        if rank != 3:
            return None
        delta = np.abs(design @ plane - color).max(axis=1)
        if delta.max() <= 4:
            break
        good = delta <= max(5, np.percentile(delta, 66))
    if (delta > 20).mean() > 0.35 or np.median(delta) > 11:
        return None
    u, v, c = plane.astype(np.float32)
    field = np.arange(image.shape[1], dtype=np.float32)[:, None] * u + c
    field = field + np.arange(len(image), dtype=np.float32)[:, None, None] * v
    # Reconstruct the phase of an actual screen. A flat fill still leaves
    # an obvious hole even after every source letter was removed.
    screen = None
    if np.mean(delta > 24) > 0.045:
        screen = _screen(image - field, valid, y, x)
        if screen is not None:
            field += screen
    return np.rint(field).clip(0, 255).astype(np.uint8), screen is not None


def _surroundings(window, interiors, neighbors, group):
    paper = np.zeros((window.h, window.w), np.uint8)
    other = np.zeros_like(paper)
    for region, mask in interiors:
        if not captions.overlaps(window, region):
            continue
        local = balloons._offset(region, -window.x1, -window.y1)
        target = local.pad(0, window.w, window.h)
        area = balloons._offset(target, -local.x1, -local.y1)
        target.crop(paper)[:] |= area.crop(mask)
    for candidate in neighbors:
        if candidate is group or not captions.overlaps(window, candidate.box):
            continue
        for line in candidate.lines:
            local = balloons._offset(line.box, -window.x1, -window.y1).pad(0, window.w, window.h)
            if min(local.w, local.h) > 0:
                local.crop(other)[:] = 1
    return paper, other


def _mask(rgb, field, support, valid):
    """Select confident glyphs, then grow to anti-aliasing and keylines."""
    distance = cv2.absdiff(rgb, field).max(axis=2)
    foreground = caption_ink.ink_score(rgb, field)
    n = np.count_nonzero(support)
    if n < 50:
        return None
    core = (foreground > 0.45) & support
    # Reject unexpected changes in background under the text. A fit to
    # sky behind a character must never paint over the face.
    if core.sum() < 0.023 * n or core.sum() > 0.81 * n:
        return None
    if (distance[support] < 28).mean() < 0.14:
        return None
    if (foreground[valid] > 0.45).mean() > min(0.095, 0.42 * core.sum() / n):
        return None
    grown = cv2.dilate(core.astype(np.uint8), None, iterations=2)
    strokes = (grown != 0) & support & ((foreground > -2.1) | (distance > 28))
    if np.mean(field[:, :, 1] < 78) > 0.70:
        strokes |= support & (distance > 9) & (cv2.dilate(grown, None, iterations=2) != 0)
    mask = cv2.dilate(strokes.astype(np.uint8), None)
    mask[~support] = 0
    return mask


def _continue_lines(image, field, mask, known):
    """Carry thin, consistently shaded rules through covered parts only."""
    if mask.size > 120_000 or mask.sum() < 90:
        return
    diff = field.astype(np.int16) - image.astype(np.int16)
    delta = diff[:, :, 1]
    # Restrict to coherent, achromatic shading; do not extend the high
    # contrast outline of the balloon, type, or a foreground figure.
    marks = (delta >= 25) & (delta < 114) & (np.ptp(diff, axis=2) < 16)
    anchors = marks & known
    if anchors.sum() < 25 or marks.sum() > 0.24 * marks.size:
        return
    lines = cv2.HoughLines(np.uint8(marks), 1, np.pi / 180, threshold=19)
    if lines is None:
        return
    y, x = np.nonzero(marks)
    y0, x0 = np.nonzero(mask)
    intensity = delta[y, x]
    outside = known[y, x]
    used = np.zeros(len(y), bool)
    dark = np.zeros(len(y0), np.float32)
    for rho, angle in lines[:36, 0]:
        vx, vy = np.cos(angle), np.sin(angle)
        along = -vy * x + vx * y
        gap = vx * x + vy * y - rho
        near = (np.abs(gap) < 2.55) & ~used
        if np.sum(near & outside) < 12:
            continue
        amount = np.median(intensity[near & outside])
        near &= np.abs(intensity - amount) < 10
        # Refine subpixel direction from the exposed section of the line.
        if np.sum(near) < 20 or np.ptp(along[near]) < 23:
            continue
        t = along[near]
        tilt, offset = np.polyfit(t, gap[near], 1)
        fit = gap - (tilt * along + offset)
        radius = np.percentile(np.abs(fit[near]), 89) + 0.16
        if radius > 2.42 or abs(tilt) > 0.085:
            continue
        support = near & (np.abs(fit) <= radius)
        ends = along[support]
        if not len(ends) or len(np.unique(np.rint(ends))) < 0.52 * np.ptp(t):
            continue
        dest = -vy * x0 + vx * y0
        loc = vx * x0 + vy * y0 - rho - tilt * dest - offset
        sel = (np.abs(loc) <= radius) & (dest >= ends.min()) & (dest <= ends.max())
        used |= near
        if sel.any():
            dark[sel] = np.maximum(dark[sel], amount)
    field[y0, x0] = np.maximum(0, field[y0, x0] - dark[:, None]).astype(np.uint8)


def _protect_rules(image, mask, known):
    """Keep long connected strokes that continue beyond a white caption."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    k, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 153))
    _, _, w, h, area = stats.T
    outside = np.bincount(labels[known], minlength=k)
    keep = (outside >= 5) & ((np.maximum(w, h) > 2.5 * np.minimum(w, h)) | (area < 0.17 * w * h))
    keep |= (outside >= 16) & (np.maximum(w, h) >= 0.64 * min(mask.shape)) & (area < 0.3 * w * h)
    keep[0] = False
    if keep.any():
        mask[cv2.dilate(np.uint8(keep[labels]), None) != 0] = 0


def erase(block, rgb, box, group, interiors, neighbors, *, use_rows, slope, prior):
    """Finish a free caption once both its neighbors and paper masks are known."""
    fill = repair(rgb, box, group, interiors, neighbors)
    if fill is None:
        clean, lossless = bg_blender.restore_pixels(
            rgb, box, slope=slope, group=group if use_rows else None
        )
        shield = None
        if box.w * box.h <= 168000 and 18 <= min(box.w, box.h) and max(box.w, box.h) <= 1300:
            pad = min(75, max(21, round(0.82 * min(box.w, box.h))))
            window = box.pad(pad, rgb.shape[1], rgb.shape[0])
            local = balloons._offset(box, -window.x1, -window.y1)
            paper, other = _surroundings(window, interiors, neighbors, group)
            protected = cv2.dilate(paper, None, iterations=3) | other
            shield = local.crop(protected) != 0
            if block.confidence >= 0.58 and artwork.needs_repair(box.crop(rgb), clean):
                valid = cv2.dilate(protected, None, iterations=2) == 0
                local.crop(valid)[:] = False
                fill = artwork.repair(rgb, box, group, protected, window, valid)
        if fill is None:
            block.ink_color, block.outline_color = bg_blender.sample_style(
                rgb, box, group.lines, clean, None if shield is None else ~shield
            )
            block.bg_patch_base64 = bg_blender.encode_repair(
                rgb, box, clean, lossless, prior, shield
            )
            return
    alpha, color = fill
    block.ink_color, block.outline_color = bg_blender.sample_style(
        rgb, box, group.lines, color, alpha
    )
    bg, block.bg_patch_base64 = bg_blender.paper_patch(alpha, color)
    block.bg_color = bg.color
    block.text_color = bg.text_color


def repair(rgb, box, group, interiors, neighbors):
    """Return lossless alpha and RGB only with enough surrounding evidence."""
    if (
        not group.lines
        or len(group.lines) > 6
        or max(box.w, box.h) > 1200
        or min(box.w, box.h) < 13
        or box.w * box.h > 170_000
    ):
        return None
    thickness = min(min(line.box.w, line.box.h) for line in group.lines)
    if thickness < 6:
        return None
    pad = min(23, max(12, round(0.65 * thickness)))
    window = box.pad(pad, rgb.shape[1], rgb.shape[0])
    image = window.crop(rgb)
    local = balloons._offset(box, -window.x1, -window.y1)
    paper, other = _surroundings(window, interiors, neighbors, group)
    rim = scene_edge.boundary(rgb, window, group, neighbors)
    if rim is not None:
        # Outlined captions may create a bridge to the paper or bite a gap
        # in it. Both sides of the edge must agree before replacing its map.
        paper = rim.paper.astype(np.uint8)
    avoid = cv2.dilate(paper, None, iterations=4) | cv2.dilate(other, None, iterations=2)
    valid = avoid == 0
    local.crop(valid)[:] = False
    estimate = _field(image, valid)
    if estimate is None:
        return None
    field, screen = estimate
    # The outer rim may fall on completely different colors than the
    # interior of an unrecognized, narrow balloon. Keep that eraser local.
    samples = local.crop(image)
    middle = np.median(samples[::2, ::2], axis=(0, 1))
    spread = np.max(np.abs(samples - middle), axis=2)
    if (
        rim is None
        and np.mean(spread < 6) > 0.48
        and np.mean(np.max(np.abs(local.crop(field) - middle), axis=2) > 18) > 0.28
    ):
        return None
    on_light = np.mean(field[:, :, 1] > 226) > 0.86
    if not screen and rim is None and on_light and len(group.lines) > 1:
        # A dense paragraph with a white margin usually has an existing
        # row mask or a curved outline at the edge of the box.
        return None
    support = np.zeros_like(paper)
    for line in group.lines:
        region = balloons._offset(line.box, -window.x1, -window.y1).pad(3, window.w, window.h)
        if min(region.w, region.h) > 0:
            region.crop(support)[:] = 1
    protected = (paper | rim.line if rim else cv2.dilate(paper, None, iterations=3)) | other
    support = (support != 0) & (protected == 0)
    mask = _mask(image, field, support, valid)
    if mask is None:
        return None
    if rim is None and paper.any():
        # The dark edge of a tinted balloon can be thicker than the
        # default three pixels. Keep only pixels matching its measured
        # color, so the neighboring caption still erases up to the line.
        edge = scene_edge.border(image, paper)
        if edge is not None and edge.width >= 3:
            mask[edge.matches & (edge.distance <= min(6, edge.width + 1))] = 0
    if not screen and on_light:
        _protect_rules(image, mask, valid)
    if not screen:
        _continue_lines(image, field, mask, valid)
        detail = image[valid].astype(np.int16) - field[valid]
        good = np.abs(detail).max(axis=1) < 30
        if np.median(np.abs(detail[good])) > 2:
            # Resample only high-frequency deviations, never whole patches
            # from another part of a drawing. Use a fixed seed for export.
            rng = np.random.default_rng(0)
            donor = detail[good]
            sel = mask != 0
            field[sel] = np.clip(
                field[sel] + 0.78 * donor[rng.integers(len(donor), size=sel.sum())], 0, 255
            )
    if rim is not None:
        # Fill only a break in a verified outline covered by this lettering.
        touch = cv2.dilate(mask, None, iterations=3) != 0
        missing = rim.line & touch & (image.min(axis=2) > int(rim.color.max()) + 42)
        mask[missing] = 1
        field[missing] = rim.color
        # A keyline or a dark stroke sometimes straddles the outline.
        # Refill only its narrow extension on verified, flat paper.
        near = (
            rim.paper
            & (other == 0)
            & (cv2.dilate(rim.line.astype(np.uint8), None, iterations=5) != 0)
        )
        inner = image[near & (image.min(axis=2) > 145)]
        if len(inner) > 20:
            color = np.median(inner, axis=0)
            if (np.abs(inner - color).max(axis=1) < 12).mean() > 0.84:
                join = cv2.dilate(mask, None, iterations=5) != 0
                stain = near & join & (image.max(axis=2) < 120)
                mask[stain] = 1
                field[stain] = color
    return local.crop(mask) * 255, local.crop(field)
