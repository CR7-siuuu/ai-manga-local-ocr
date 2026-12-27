"""Last-resort masks for outlined captions on stippled art and slanted signs."""

import cv2
import numpy as np

from app.ocr import balloons, bg_blender


def _lines(shape, group, window):
    result = np.zeros(shape, np.uint8)
    widths = []
    for line in group.lines:
        local = balloons._offset(line.box, -window.x1, -window.y1).pad(0, shape[1], shape[0])
        if min(local.w, local.h) < 4:
            continue
        if len(line.polygon) != 4:
            local.crop(result)[:] = 1
            widths.append(min(local.w, local.h))
            continue
        p = np.int32(line.polygon) - np.int32(window[:2])
        cv2.fillConvexPoly(result, p, 1)
        widths.append(float(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).min()))
    return result, int(np.median(widths)) if widths else 0


def _detail(gray):
    # Isolated screen dots rarely fill a 3x3 area, even if they are jet
    # black. Keep the two polarities independent for outlined lettering.
    dark = cv2.blur(np.float32(gray < 64), (3, 3)) > 0.58
    bright = cv2.blur(np.float32(gray > 205), (3, 3)) > 0.58
    return dark, bright


def _strokes(image, allowed, surround, thickness, vertical):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    dark, bright = _detail(gray)
    reach = min(8, max(3, round(0.13 * thickness)))
    a = cv2.dilate(np.uint8(dark), None, iterations=reach) > 0
    b = cv2.dilate(np.uint8(bright), None, iterations=reach) > 0
    keyline = (dark & b) | (bright & a)
    ink, ground = gray[allowed], gray[surround]
    if not len(ink) or len(ground) < 50:
        return None
    lower, upper = np.percentile(ink, (8, 92))
    color = np.mean(np.ptp(image[allowed], axis=1) > 22) > 0.34
    outline = keyline[allowed].mean()
    if (
        not color
        and outline > 0.06
        and outline > 1.55 * keyline[surround].mean() + 0.017
        and lower < 50
        and upper > 205
    ):
        # Require the contrasting edge throughout the label. A single line
        # in the art, or a border at one end, is not a repeated keyline.
        core = keyline & allowed
        axis = 1 if vertical else 0
        if np.sum(np.any(core, axis=axis)) > 0.52 * np.sum(np.any(allowed, axis=axis)):
            fat = cv2.dilate(np.uint8(core), None, iterations=reach)
            return fat, True
    # Plain type on a colored board. Reject midtones with no supporting
    # variation in the original stroke width.
    median = float(np.median(ink))
    if not color and lower > 98 and upper > 242 and np.mean(ink > 250) > 0.07:
        # White lettering can have lower raw contrast than a field of
        # newsprint dots. Look for contiguous highlights in the source.
        core = cv2.blur(np.float32(gray > 240), (3, 3)) > 0.72
        if not 0.035 < core[allowed].mean() < 0.64:
            return None
    elif color:
        distance = max(42, min(86, (upper - lower) * 0.55))
        signed = gray.astype(np.float32) - median
        core = signed < -distance
        if (
            core[allowed].mean() < 0.032
            or (signed[allowed] > distance).mean() > 2 * core[allowed].mean()
        ):
            core = signed > distance
        if (
            core[allowed].mean() < 0.028
            or core[allowed].mean() > 0.48
            or (np.abs(signed[allowed]) < 30).mean() < 0.25
        ):
            return None
        if (signed[allowed] > distance).mean() > 0.04 and (
            signed[allowed] < -distance
        ).mean() > 0.04:
            # Light type with a dark keyline.
            together = cv2.dilate(np.uint8(signed < -distance), None, iterations=3)
            intact = (signed > distance) & (together > 0) & allowed
            if intact.sum() > 0.018 * len(ink) or (
                upper - lower < 155 and intact.sum() > 0.008 * len(ink)
            ):
                core = np.abs(signed) > distance * 0.73
    elif (
        0.018 < dark[allowed].mean() < 0.55
        and dark[allowed].mean() > 2.4 * dark[surround].mean() + 0.01
        and np.mean(ground < 125) > 0.09
    ):
        core = dark
    elif (
        0.018 < bright[allowed].mean() < 0.55
        and bright[allowed].mean() > 2.4 * bright[surround].mean() + 0.01
        and np.mean(ground > 125) < 0.9
    ):
        core = bright
    else:
        return None
    core &= allowed
    radius = min(6, max(2, round(thickness * 0.088)))
    mask = cv2.dilate(np.uint8(core), None, iterations=radius)
    if color and radius >= 3 and core.sum() >= 90:
        _keep_art_at_edges(mask, core, allowed, np.abs(signed), radius)
    return mask, False


def _keep_art_at_edges(mask, core, allowed, contrast, radius):
    """Do not expand a few stray sign-border pixels into a square patch."""
    count, labels = cv2.connectedComponents(mask)
    if count <= 2:
        return
    # Measure the *original* evidence of each expanded component. Keep
    # attached marks and dots with the same contrast as the lettering.
    votes = np.bincount(labels[core], minlength=count)
    strong = core & (contrast >= 0.80 * np.median(contrast[core]))
    interior = cv2.erode(np.uint8(allowed), None, iterations=min(3, radius)) != 0
    anchored = np.bincount(labels[core & interior], minlength=count)
    bold = np.bincount(labels[strong], minlength=count)
    stray = (votes <= 0.01 * core.sum()) & (anchored * 3 < votes) & (bold == 0)
    mask[stray[labels]] = 0


def _sample_texture(detail, low, known, missing, local, width):
    """Transfer small source patches matched by tone and local contrast."""
    y, x = np.nonzero(missing)
    if not len(x):
        return np.empty(0, np.float32)
    stride = 6
    rows, cols = detail.shape
    y0, x0 = np.mgrid[4 : rows - 4 : stride, 4 : cols - 4 : stride]
    safe = cv2.erode(known.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    keep = safe[y0, x0]
    yy, xx = y0[keep], x0[keep]
    if len(yy) < 8:
        return np.zeros(len(x), np.float32)
    # Anchor every 6x6 cell to a measured donor. A low-weight spatial
    # term breaks ties so neighboring cells rarely reuse a single texture.
    key = y // stride * (cols // stride + 1) + x // stride
    ids, index = np.unique(key, return_inverse=True)
    ty = np.minimum(rows - 1, ids // (cols // stride + 1) * stride + 3)
    tx = np.minimum(cols - 1, ids % (cols // stride + 1) * stride + 3)

    def descriptor(a, b):
        dist = min(0.45, 9 / max(12, width))
        return np.column_stack((low[a, b], local[a, b], dist * a, dist * b)).astype(np.float32)

    _, choices = cv2.batchDistance(
        descriptor(ty, tx), descriptor(yy, xx), cv2.CV_32F, normType=cv2.NORM_L2, K=3
    )
    rng = np.random.default_rng(0)
    k = choices[np.arange(len(ids)), rng.integers(3, size=len(ids))][index]
    sy = yy[k] + y % stride - 3
    sx = xx[k] + x % stride - 3
    return detail[sy, sx] * np.clip((local[y, x] + 4) / (local[sy, sx] + 4), 0, 1.12)


def _tone_transfer(gray, missing, known, vertical, width):
    # Match a screen phase across intact segments on both sides. Copy
    # deviations only; the shading is estimated independently of the dots.
    if not vertical:
        gray, missing, known = gray.T, missing.T, known.T
    smooth = cv2.blur(gray.astype(np.float32), (9, 9))
    detail = gray - smooth
    ys, xs = np.nonzero(known)
    if len(xs) < 80:
        return None
    if len(xs) > 1500:
        j = np.random.default_rng(1).choice(len(xs), 1500, replace=False)
        xs, ys = xs[j], ys[j]
    results = []
    for dx in range(3, min(2 * width + 6, 185, gray.shape[1] - 3)):
        valid = xs + dx < gray.shape[1]
        y, x = ys[valid], xs[valid]
        sel = known[y, x + dx]
        if sel.sum() < 40:
            continue
        d1 = detail[y, x][sel]
        d2 = detail[y, x + dx][sel]
        corr = (d1 @ d2) / max(1, np.sqrt((d1 @ d1) * (d2 @ d2)))
        if corr > 0.42:
            results.append((float(corr), dx))
    dev = cv2.blur(np.abs(detail), (9, 9))
    vals = bg_blender.spread_color(cv2.merge((smooth, dev, smooth)), np.float32(known))
    low = vals[:, :, 0].copy()
    local = vals[:, :, 1]
    y, x = np.nonzero(missing)
    cost = np.full(len(x), -np.inf)
    overlay = _sample_texture(detail, low, known, missing, local, width)
    for corr, dx in sorted(results, reverse=True)[:14]:
        for move in (-dx, dx):
            target = x + move
            legal = (target >= 0) & (target < gray.shape[1])
            target = target.clip(0, gray.shape[1] - 1)
            legal &= known[y, target]
            diff = np.abs(smooth[y, target] - low[y, x])
            quality = corr - 0.22 * dx / width - np.minimum(1, diff / 85)
            use = legal & (quality > cost) & (diff < 26)
            cost[use] = quality[use]
            overlay[use] = detail[y[use], target[use]]
    low[y, x] += overlay
    return low if vertical else low.T


def needs_repair(source, clean):
    """Revisit an unchanged caption or a strong unremoved printed keyline."""
    delta = cv2.absdiff(source, clean).max(axis=2)
    changed = (delta > 30).mean()
    if changed < 0.064:
        return True
    if changed > 0.43 or np.mean(np.ptp(source, axis=2) < 10) < 0.92:
        return False
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    # Isolated black-on-white strokes need no additional tone fitting.
    smooth = cv2.blur(gray, (7, 7))
    if np.median(gray) > 250 or np.mean((smooth < 24) | (smooth > 230)) > 0.42:
        return False
    if np.mean(cv2.absdiff(gray, smooth) > 46) < 0.31:
        return False
    dark, bright = _detail(gray)
    if min(dark.mean(), bright.mean()) < 0.03:
        return False
    return max((delta[dark] < 29).mean(), (delta[bright] < 29).mean()) > 0.65


def repair(rgb, box, group, protected, window, valid):
    """Confine recovery to detected lines, including oblique polygon edges."""
    if group.score < 0.87 or min(box.w, box.h) < 18 or box.w * box.h > 168000:
        return None
    image = window.crop(rgb)
    band, thickness = _lines(image.shape[:2], group, window)
    if thickness < 9 or thickness > 210:
        return None
    allowed = (band > 0) & (protected == 0)
    vertical = group.orientation == "vertical"
    selected = _strokes(image, allowed, valid, thickness, vertical)
    if selected is None:
        return None
    mask, outlined = selected
    margin = min(5, max(2, round(0.14 * thickness)))
    support = (cv2.dilate(band, None, iterations=margin) > 0) & (protected == 0)
    mask[~support] = 0
    if mask.sum() < 40:
        return None
    # Keep the sampling guard beyond the last anti-aliased pixel.
    known = (cv2.dilate(mask, None, iterations=3) == 0) & (protected == 0)
    if np.count_nonzero(known) < 160:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    clean = None
    gray_ink = gray[allowed]
    if np.mean(gray_ink < 12) > 0.39 and np.mean(gray_ink > 225) > 0.05:
        # A white word printed on a small black plaque. Do not pull in
        # the surrounding paper or the border of the sign.
        dark = np.uint8(gray < 42)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        if np.mean(labels[allowed] == k) > 0.33:
            contours, _ = cv2.findContours(
                np.uint8(labels == k), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            shape = cv2.drawContours(np.zeros_like(dark), contours, -1, 1, cv2.FILLED)
            if (
                np.mean(shape[allowed]) > 0.84
                and np.mean(shape[valid]) < 0.83
                and np.mean(gray[shape != 0] < 32) > 0.54
            ):
                mask[shape == 0] = 0
                clean = np.full_like(image, np.median(image[labels == k], axis=0))
    if clean is None and np.mean(np.ptp(image[allowed], axis=1) < 10) > 0.94:
        # A long rule can have higher correlation than the screen itself.
        # Never use a panel border as a texture exemplar.
        strong = np.uint8(cv2.absdiff(gray, cv2.blur(gray, (9, 9))) > 46)
        horizontal = cv2.morphologyEx(strong, cv2.MORPH_OPEN, np.ones((1, 19), np.uint8))
        upright = cv2.morphologyEx(strong, cv2.MORPH_OPEN, np.ones((19, 1), np.uint8))
        valid = known & (cv2.dilate(horizontal | upright, None, iterations=4) == 0)
        if valid.sum() > 160:
            known = valid
        # Inside a bright textured panel, sample its own tone, not the
        # white margin or the thin black line at the edge of the board.
        if np.mean(gray_ink < 100) < 0.02 and np.mean(gray_ink > 248) > 0.06:
            lowpass = cv2.blur(gray, (9, 9))
            donors = known & allowed
            if donors.sum() > 100:
                dominant = np.median(lowpass[donors])
                stable = known & (np.abs(lowpass.astype(np.float32) - dominant) < 9)
                if stable[donors].mean() > 0.65:
                    known = stable
        low = _tone_transfer(gray, mask != 0, known, vertical, thickness)
        if low is not None:
            clean = cv2.merge((low, low, low))
    if clean is None:
        if not outlined:
            # Work mainly inside the plane of the sign. The color outside
            # can be quite different even a few pixels past its border.
            donors = known & (cv2.dilate(band, None, iterations=2) > 0)
            if donors.sum() > 0.14 * band.sum():
                known = donors
        clean = bg_blender.spread_color(image, np.float32(known))
        # Restore fine grain without transferring the adjacent sign edge.
        high = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        detail = high - cv2.blur(high, (5, 5))
        noise = detail[known & (np.abs(detail) < 16)]
        if len(noise) > 50 and np.median(np.abs(noise)) > 1:
            clean[mask > 0] += np.random.default_rng(0).choice(noise, size=(mask.sum(), 1)) * 0.7
    local = balloons._offset(box, -window.x1, -window.y1)
    return local.crop(mask) * 255, np.clip(np.rint(local.crop(clean)), 0, 255).astype(np.uint8)
