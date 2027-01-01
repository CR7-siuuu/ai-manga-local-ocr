"""Non-neural background sampling and text removal. All arrays are RGB."""

import base64
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from app.ocr import captions, slanted, small_text
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.ocr.text_color import TextStyle, extract_text_style


@dataclass(frozen=True)
class Background:
    kind: Literal["solid", "complex"]
    color: str
    text_color: str


def sample_style(
    rgb: np.ndarray,
    box: Box,
    lines: list[Detection],
    clean: np.ndarray | str,
    alpha: np.ndarray | None = None,
) -> TextStyle:
    """Use the eraser's native RGB surface, before compositing or WebP encoding."""
    original = box.crop(rgb)
    if isinstance(clean, str):
        clean = np.frombuffer(bytes.fromhex(clean[1:]), np.uint8)
    surface = np.asarray(clean, dtype=np.uint8)
    solid = surface if surface.ndim == 1 else None
    local = [
        Box(x - box.x1, y - box.y1, r - box.x1, b - box.y1)
        for x, y, r, b in (line.box for line in lines)
    ]
    if solid is not None:
        surface = np.full_like(original, solid)
    return extract_text_style(original, surface, alpha, local, solid)


def contrast_color(rgb) -> str:
    srgb = np.asarray(rgb, dtype=float) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    black = (luminance + 0.05) / 0.05
    white = 1.05 / (luminance + 0.05)
    return "#000000" if black >= white else "#ffffff"


def _rim(image: np.ndarray, box: Box) -> np.ndarray:
    return np.concatenate(
        [
            image[box.y1, box.x1 : box.x2],
            image[box.y2 - 1, box.x1 : box.x2],
            image[box.y1 : box.y2, box.x1],
            image[box.y1 : box.y2, box.x2 - 1],
        ]
    )


def classify(rgb: np.ndarray, box: Box) -> Background:
    padded = box.pad(4, rgb.shape[1], rgb.shape[0])
    x1, y1, x2, y2 = box
    left, top, right, bottom = padded
    strips = (
        rgb[top:y1, left:right],
        rgb[y2:bottom, left:right],
        rgb[y1:y2, left:x1].transpose(1, 0, 2),
        rgb[y1:y2, x2:right].transpose(1, 0, 2),
    )
    sides = [s for s in strips if s.size]
    if not sides:
        sides = [_rim(rgb, box)[None]]
    ring = np.concatenate([s.reshape(-1, 3) for s in sides])
    median = np.median(ring, axis=0).astype(int)
    # One contiguous piece of outline may interrupt a flat rim. Repeated
    # interruptions around the perimeter are more likely a printed tone.
    distance = np.abs(ring - median).max(axis=1)
    flat = np.mean(distance <= 5) >= 0.84
    if flat:
        changes = 0
        for strip in sides:
            delta = np.abs(strip - median).max(axis=2)
            near = strip[delta <= 22]
            if len(near) and np.abs(np.median(near, axis=0) - median).max() > 4:
                flat = False
                break
            changes += np.count_nonzero(np.diff(delta > 9, axis=1)) / len(strip)
        if changes >= 12 and np.mean(distance > 9) > 0.025:
            flat = False
    if flat and np.any(distance > 20):
        # A line that actually enters the box needs a mask, even when
        # almost all samples outside the box have the same color.
        edge = np.abs(_rim(rgb, box) - median).max(axis=1) > 20
        if 2 <= edge.sum() < len(edge) / 2:
            flat = False
    if not flat:
        # A narrow balloon can put the entire rim in dark panel art. Determine
        # text contrast from the paper, but still use a masked patch at the edge.
        sample = box.crop(rgb)[:: max(1, box.h // 64), :: max(1, box.w // 64)]
        paper = _paper_color(sample.reshape(-1, 3))
        if paper is not None:
            median = paper
    return Background(
        "solid" if flat else "complex",
        "#{:02x}{:02x}{:02x}".format(*median),
        contrast_color(median),
    )


def _tone(roi, outside, y, x):
    """Only copy a dot lattice if both pitches repeat on the unlettered rim."""

    def pitch(dy, dx):
        initial = None
        for step in range(1, 13):
            yy, xx = y + dy * step, x + dx * step
            valid = (yy < roi.shape[0]) & (xx < roi.shape[1])
            yy, xx = yy[valid], xx[valid]
            keep = outside[yy, xx]
            if keep.sum() < 64:
                return None
            diff = cv2.absdiff(roi[y[valid], x[valid]], roi[yy, xx])
            error = diff[keep].mean()
            if step == 1:
                if error < 3:
                    return None
                initial = error
            elif error < min(3, initial * 0.22):
                return step
        return None

    w = pitch(0, 1)
    h = pitch(1, 0) if w else None
    if not h:
        return None
    phase = (y % h) * w + x % w
    n = np.bincount(phase, minlength=h * w)
    if n.min() < 3:
        return None
    tile = np.column_stack([np.bincount(phase, c) / n for c in roi[y, x].T])
    if np.abs(roi[y, x] - tile[phase]).mean() > 3:
        return None
    return np.tile(
        np.rint(tile).astype(np.uint8).reshape(h, w, 3),
        (roi.shape[0] // h + 1, roi.shape[1] // w + 1, 1),
    )[: roi.shape[0], : roi.shape[1]]


def _surface(roi, outside):
    """Estimate a smooth RGB ramp from all four sides, trimming stray ink."""
    y, x = np.nonzero(outside)
    if len(x) < 24:
        return None
    if len(x) > 3072:
        # A fixed stride can skip an entire phase of the printed dot grid.
        sample = np.random.default_rng(0).choice(len(x), 3072, replace=False)
        y, x = y[sample], x[sample]
    design = np.column_stack((x, y, np.ones_like(x)))
    colors = roi[y, x].astype(np.float32)
    keep = np.ones(len(x), bool)
    for _ in range(3):
        fit, _, rank, _ = np.linalg.lstsq(design[keep], colors[keep], rcond=None)
        if rank < 3:
            return None
        residual = np.abs(design @ fit - colors).max(axis=1)
        if residual.max() <= 4:
            break
        keep = residual <= max(4, np.percentile(residual, 75))
    if (residual > 9).mean() > 0.025:
        tone = _tone(roi, outside, y, x)
        if tone is not None:
            return tone
    if (residual > 6).mean() > 0.14 or np.median(residual) > 3:
        return None
    # No dense coordinate grids for long strips of dialogue.
    sx, sy, offset = fit.astype(np.float32)
    row = np.arange(roi.shape[1], dtype=np.float32)[:, None] * sx + offset
    col = np.arange(roi.shape[0], dtype=np.float32)[:, None] * sy
    return np.rint(row + col[:, None]).clip(0, 255).astype(np.uint8)


def _ink(lab, outside, short):
    # Quantize Lab, then look for several new colors including the opposite
    # polarity of an outline. Suppress colors also prevalent on the rim.
    luma, a, b = cv2.split(lab)
    bins = (luma.astype(np.uint16) >> 4) * 256 + (a >> 4) * 16 + (b >> 4)
    counts = np.bincount(bins[~outside], minlength=4096)
    ring = np.bincount(bins[outside], minlength=4096)
    support = counts / max(1, counts.sum()) - 3 * ring / max(1, ring.sum())
    mask = np.zeros_like(luma)
    palette = np.array(np.unravel_index(np.flatnonzero(ring > ring.sum() * 0.008), (16,) * 3)).T
    for index in np.argsort(support)[-10:]:
        if support[index] < 0.012:
            continue
        color = np.array(np.unravel_index(index, (16,) * 3))
        if len(palette) and np.any(np.sum((palette - color) ** 2, axis=1) <= 3):
            continue
        center = color * 16.0 + 8
        mask |= cv2.inRange(lab, center - 23, center + 23)
    # A white keyline can be common in the outer art and therefore absent
    # from the new colors above. Grow only into a continuous bright rim.
    if cv2.countNonZero(mask) and np.mean(luma[mask != 0] > 212) < 0.2:
        # White fill can match a light patch of the surrounding art. Recover
        # only bright islands enclosed by the new, dark strokes. Otherwise
        # their pixels become donors and the repair leaves white lettering.
        bright = cv2.inRange(lab, (248, 121, 121), (255, 135, 135))
        if mask.size <= 600_000 and cv2.countNonZero(bright) and np.median(luma[mask != 0]) < 85:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            enclosed = cv2.drawContours(np.zeros_like(mask), contours, -1, 255, cv2.FILLED)
            mask |= bright & enclosed
        white = cv2.inRange(lab, (198, 103, 103), (255, 153, 153))
        near = cv2.subtract(cv2.dilate(mask, None, iterations=3), mask)
        if cv2.countNonZero(near & white) > 0.45 * cv2.countNonZero(near):
            reach = min(12, max(3, short // 13))
            # Bridge the one-pixel antialiasing band between ink and keyline.
            mask |= white & cv2.dilate(mask, None, iterations=2)
            # Follow the keyline itself. A single large dilation could jump
            # across a dark gap into the next balloon.
            for _ in range(reach - 2):
                mask |= white & cv2.dilate(mask, None)
    if not cv2.countNonZero(mask):
        # No dominant ink. Restrict the fallback to narrow local contrasts.
        size = min(35, max(9, (short // 3) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            detail = cv2.morphologyEx(lab, op, kernel)
            mask |= cv2.inRange(detail.max(axis=2), 36, 255)
    return mask


def _paper_color(inside):
    # Estimate from the interior when an outline or adjacent panel contaminates
    # the rim. Require a dominant fill and a contrasting ink population.
    if not len(inside):
        return None
    white = np.min(inside, axis=1) >= 242
    if white.mean() >= 0.48 and (np.max(inside, axis=1) < 150).mean() > 0.025:
        return np.median(inside[white], axis=0).astype(np.uint8)
    center = np.median(inside, axis=0).astype(np.int16)
    if np.ptp(center) <= 14 and center.max() < 200:
        return None  # Preserve textured dark hatching around reversed text.
    distance = np.abs(inside - center).max(axis=1)
    close = distance <= 17
    if close.mean() >= 0.47 and (distance > 90).mean() > 0.04:
        return np.median(inside[close], axis=0).astype(np.uint8)
    return None


def _balloon_ink(roi, outside):
    """Estimate ink polarity inside a tight balloon, independent of the outer art."""
    inside = roi[~outside]
    color = _paper_color(inside[:: max(1, len(inside) // 4096)])
    if color is not None:
        center = color.astype(float)
        return cv2.bitwise_not(cv2.inRange(roi, center - 52, center + 52)), color
    if not len(inside) or (np.ptp(inside, axis=1) > 14).mean() > 0.08:
        return None, None
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    pixels = gray[~outside]
    # White narration over dark hatching often shares its palette with
    # highlights on the rim. Do not combine both polarities into one mask.
    mid, high = np.percentile(pixels, [50, 95])
    if mid < 100 and high > mid + 105:
        return cv2.inRange(gray, max(115, (mid + high) / 2), 255), None
    return None, None


def _letter_mask(roi, outside, short, surface, *, try_paper=True):
    seed, paper = None, None
    if surface is None and try_paper:
        seed, paper = _balloon_ink(roi, outside)
    if seed is None:
        lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)
        if surface is None:
            seed = _ink(lab, outside, short)
        else:
            diff = cv2.absdiff(lab, cv2.cvtColor(surface, cv2.COLOR_RGB2LAB))
            seed = cv2.inRange(diff.max(axis=2), 13, 255)
    # Label *before* clipping. A balloon edge continues well beyond the
    # detection, unlike a glyph near that same edge.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
    area = stats[:, cv2.CC_STAT_AREA]
    external = np.bincount(labels[outside], minlength=count)
    if surface is not None and short >= 20 and seed.size <= 600_000:
        # A keyline can join every letter in a word and extend a few pixels
        # beyond a tight detection. Keep a mostly internal component only
        # when both the fill and its opposite rim differ from the fitted
        # surface. Long strokes reaching the padded crop are still protected.
        x, y, w, h, _ = stats.T
        inset = (x > 0) & (y > 0) & (x + w < seed.shape[1]) & (y + h < seed.shape[0])
        candidates = inset & (external > 1) & (external < 0.05 * area)
        candidates &= (np.minimum(w, h) > short * 0.22) & (area > w * h * 0.22)
        if candidates.any():
            delta = (
                lab[:, :, 0].astype(np.int16) - cv2.cvtColor(surface, cv2.COLOR_RGB2LAB)[:, :, 0]
            )
            dark = np.bincount(labels[delta < -13], minlength=count)
            bright = np.bincount(labels[delta > 13], minlength=count)
            core = np.bincount(labels[np.abs(delta) > 95], minlength=count)
            keylined = (np.minimum(dark, bright) > 0.10 * area) & (core > 0.15 * area)
            external[candidates & keylined] = 0
    minimum = 2 if paper is not None else max(3, min(12, short * short // 260))
    keep = (external <= 1) & (area >= minimum)
    keep &= area < (outside.size - outside.sum()) * 0.8
    keep[0] = False
    if paper is not None and not keep.any() and np.ptp(paper) > 24 and seed.size <= 600_000:
        # A repeating coloured texture can look like tinted paper until all
        # its strokes connect to the rim. Retry with the rim palette excluded.
        return _letter_mask(roi, outside, short, surface, try_paper=False)
    radius = min(3, max(1, round(short * 0.035)))
    size = 2 * radius + 1
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.dilate(keep[labels].astype(np.uint8), brush)
    protect = external > 1
    protect[0] = False
    if protect.any():
        mask[cv2.dilate(protect[labels].astype(np.uint8), None) != 0] = 0
    mask[outside] = 0
    return mask, paper


def _directional_fill(roi, mask):
    """Continue parallel line art through gaps using the dominant edge tangent."""
    # A single highlight at a gap endpoint would otherwise turn into a
    # long streak. Filter the donors only, never the unmasked artwork.
    donors = cv2.medianBlur(roi, 5)
    gray = cv2.cvtColor(donors, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.1)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    known = (cv2.dilate(mask, None, iterations=3) == 0) & (gx * gx + gy * gy > 50**2)
    if known.sum() < 24:
        return None
    dx, dy = gx[known], gy[known]
    values, vectors = np.linalg.eigh([[dx @ dx, dx @ dy], [dx @ dy, dy @ dy]])
    if values[1] < 6 * values[0]:
        return None
    vx, vy = vectors[:, 0]
    vertical = abs(vy) > abs(vx)
    if vertical:
        donors, mask = donors.transpose(1, 0, 2), mask.T
        vx, vy = vy, vx
    # Shear only the masked coordinates, so no rotation resamples the artwork.
    y, x = np.nonzero(mask)
    shift = np.rint(np.arange(mask.shape[1]) * (vy / vx)).astype(int)
    key = (y - shift[x]) * (mask.shape[1] + 1) + x
    order = np.argsort(key)
    cut = np.flatnonzero(np.diff(key[order]) != 1) + 1
    runs = np.diff(np.r_[0, cut, len(order)])
    lo = np.repeat(x[order[np.r_[0, cut]]] - 1, runs)
    hi = lo + np.repeat(runs, runs) + 1
    x, y = x[order], y[order]
    if lo.min() < 0 or hi.max() >= mask.shape[1]:
        return None
    left, right = y - shift[x] + shift[lo], y - shift[x] + shift[hi]
    if min(left.min(), right.min()) < 0 or max(left.max(), right.max()) >= mask.shape[0]:
        return None
    t = ((x - lo) / (hi - lo))[:, None]
    result = roi.copy()
    view = result.transpose(1, 0, 2) if vertical else result
    view[y, x] = np.rint(donors[left, lo] * (1 - t) + donors[right, hi] * t)
    return result


def _restore_texture(color, mask):
    """Blend fine detail from similarly shaded patches of nearby unmasked art."""
    # Use overlapping 17px windows. Only the high frequencies are transferred.
    # Reject donors touching the mask, including the blur kernel's support.
    step = 8
    span = 2 * step + 1
    if min(mask.shape) < 2 * span or mask.size > 200_000:
        return
    valid = cv2.dilate(mask, None, iterations=step + 3) == 0
    y, x = np.mgrid[step : mask.shape[0] - step : 4, step : mask.shape[1] - step : 4]
    source = valid[y, x]
    if source.sum() < 8:
        return
    sy, sx = y[source], x[source]
    ty, tx = y[::2, ::2], x[::2, ::2]
    # Stagger overlapping windows so strong edges cannot tile periodically.
    rng = np.random.default_rng(0)
    ty = np.clip(ty + rng.integers(-2, 3, ty.shape), step, mask.shape[0] - step - 1)
    tx = np.clip(tx + rng.integers(-2, 3, tx.shape), step, mask.shape[1] - step - 1)
    target = mask[ty, tx] != 0
    ty, tx = ty[target], tx[target]
    if not len(ty):
        return
    low = cv2.GaussianBlur(color, (7, 7), 1.7)
    detail = (color - low).clip(-30, 30)

    def features(ys, xs):
        return np.column_stack((low[ys, xs], 0.36 * ys, 0.36 * xs)).astype(np.float32)

    # Reusing the exact same donor across a smooth gap creates a visible
    # grid. Select among nearby candidates, reproducibly across requests.
    distances, nearest = cv2.batchDistance(
        features(ty, tx), features(sy, sx), cv2.CV_32F, normType=cv2.NORM_L2, K=8
    )
    choice = np.arange(len(ty)), rng.integers(8, size=len(ty))
    window = cv2.createHanningWindow((span, span), cv2.CV_32F)[:, :, None] ** 2
    residual = np.zeros_like(color)
    for y0, x0, j, distance in zip(ty, tx, nearest[choice], distances[choice], strict=True):
        if distance < 75:
            sample = detail[sy[j] - step : sy[j] + step + 1, sx[j] - step : sx[j] + step + 1]
            residual[y0 - step : y0 + step + 1, x0 - step : x0 + step + 1] += (
                sample * window * (0.45 - distance * 0.006)
            )
    color += residual * mask[:, :, None]


def _fill_gaps(roi, mask):
    """Propagate color from coarse to fine for thick lettering without Telea ridges."""
    if mask.size > 1_000_000:
        return cv2.inpaint(roi, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    radius = cv2.distanceTransform(mask, cv2.DIST_L2, 3).max()
    if radius < 7:
        return cv2.inpaint(roi, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    color = spread_color(roi, (mask == 0).astype(np.float32))
    if radius > 12:
        _restore_texture(color, mask)
    return np.rint(color).clip(0, 255).astype(np.uint8)


def spread_color(roi, known, min_support=0.2):
    """Propagate measured RGB and support together so ink never enters the averages."""
    levels = [np.dstack((roi * known[:, :, None], known))]
    while min(levels[-1].shape[:2]) > 2 and levels[-1][:, :, 3].min() < min_support:
        levels.append(cv2.pyrDown(levels[-1]))
    coarse = levels.pop()
    color = coarse[:, :, :3] / np.maximum(coarse[:, :, 3:], 1e-6)
    for level in reversed(levels):
        up = cv2.pyrUp(color, dstsize=level.shape[1::-1])
        color = level[:, :, :3] + up * (1 - level[:, :, 3:])
    return color


def refine_shading(roi, inside, mask, field):
    """Recover bands of shading hidden by a tight balloon's stroke margin."""
    if mask.size > 180_000:
        return field
    r, g, b = cv2.split(cv2.absdiff(roi, field))
    delta = cv2.max(cv2.max(r, g), b)
    strong = mask & (delta > 56)
    count = int(mask.sum())
    if not 0.12 * count < strong.sum() < 0.68 * count:
        return field
    # A white outline against dark lettering can also form a narrow band.
    # Keep the conservative estimate for ink with two opposite polarities.
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)[strong != 0]
    if min(np.count_nonzero(gray < 50), np.count_nonzero(gray > 220)) > 0.03 * len(gray):
        return field
    protected = cv2.dilate(strong, None)
    free = mask & (protected == 0)
    band = cv2.morphologyEx(free & (delta > 24), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if band.sum() < max(12, 0.018 * free.sum()):
        return field
    # Hold the source shading fixed. Diffuse only across the remaining
    # strokes. Never copy exterior samples or enlarge the erase mask.
    known = inside & ((mask == 0) | (protected == 0))
    fixed = roi.astype(np.float32)
    smooth = field.astype(np.float32)
    for _ in range(24):
        cv2.copyTo(fixed, known, smooth)
        cv2.blur(smooth, (3, 3), dst=smooth)
    cv2.copyTo(fixed, known, smooth)
    return np.rint(smooth).astype(np.uint8)


def _outlined_ink(roi, outside, short, *, sparse):
    """Find keylined glyphs lost in tone, or printed next to a dark rule."""
    if short < 20 or outside.size > 600_000 or not outside.any():
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    mid = (gray >= 88) & (gray < 239)
    if mid[~outside].mean() < 0.18 or mid[outside].mean() < 0.22:
        return None
    if (np.ptp(roi[~outside], axis=1) > 18).mean() > 0.09:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(gray, 0, 86))
    external = np.bincount(labels[outside], minlength=n)
    w, h, area = stats[:, 2:].T
    # Avoid replacing an adequate standard mask unless a thin line runs
    # through its support. The line should not tint the reconstructed paper.
    rules = (external > 1) & (np.maximum(w, h) > 6 * np.minimum(w, h))
    rules[0] = False
    if not sparse and not rules.any():
        return None
    keep = (external <= 1) & (area >= 2) & (area < 0.16 * np.count_nonzero(~outside))
    keep[0] = False
    if keep.sum() < 6:
        return None
    height = np.percentile(h[keep], 70)
    if height < 6:
        return None
    keep &= (h <= height * 2.1) & (w < height * 5)
    seed = keep[labels].astype(np.uint8)
    reach = min(16, max(2, round(height * 0.17)))
    ring = cv2.dilate(seed, None, iterations=reach) - seed
    if seed[~outside].mean() < 0.04 or not ring.any():
        return None
    # Rescaled keylines include a wider band of partially covered pixels.
    bright = gray[ring != 0]
    if (bright > 232).mean() < 0.23 or (bright > 210).mean() < 0.38:
        return None
    # Exclude isolated dots without a white surround, but keep joined letter shapes.
    white = (gray > 226).astype(np.uint8)
    density = cv2.blur(white.astype(np.float32), (2 * reach + 3,) * 2)
    fraction = np.bincount(labels.ravel(), weights=density.ravel(), minlength=n) / np.maximum(
        area, 1
    )
    keep &= fraction > 0.10
    if keep.sum() < 6:
        return None
    seed = keep[labels].astype(np.uint8)
    radius = min(18, max(5, round(height * 0.48)))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    mask = cv2.dilate(seed, brush)
    protect = (external > 1) | (h > height * 2.1) | (w >= height * 5)
    protect[0] = False
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, brush)
    mask[outside | protect[labels]] = 0
    if not mask.any():
        return None
    return mask, rules[labels]


def _tone_rows(roi, mask, rules):
    # Propagate tone across each row from nearby intact side strips.
    k = (11, 3)
    safe = cv2.erode((mask == 0).astype(np.uint8), None).astype(np.float32)
    safe[rules] = 0
    smooth = cv2.medianBlur(roi, 3).astype(np.float32)
    support = cv2.boxFilter(safe, -1, k, normalize=False)
    side = cv2.boxFilter(smooth * safe[:, :, None], -1, k, normalize=False) / np.maximum(
        1, support[:, :, None]
    )
    valid = (support >= 12) & (mask == 0)
    w = mask.shape[1]
    x = np.arange(w, dtype=np.int32)
    left = np.maximum.accumulate(np.where(valid, x, -1), axis=1)
    right = np.minimum.accumulate(np.where(valid, x, w)[:, ::-1], axis=1)[:, ::-1]
    y, x = np.nonzero(mask)
    a, b = left[y, x], right[y, x]
    t = (x - a) / np.maximum(1, b - a)
    t[a == -1] = 1
    t[b == w] = 0
    color = roi.astype(np.float32)
    color[y, x] = (1 - t[:, None]) * side[y, a.clip(0, w - 1)] + t[:, None] * side[
        y, b.clip(0, w - 1)
    ]
    neither = (a == -1) & (b == w)
    if np.any(neither):
        backup = spread_color(roi, safe)
        color[y[neither], x[neither]] = backup[y[neither], x[neither]]
    weights = (~rules).astype(np.float32)
    blur = cv2.GaussianBlur(color * weights[:, :, None], (7, 5), 1.2)
    blur /= np.maximum(0.01, cv2.GaussianBlur(weights, (7, 5), 1.2)[:, :, None])
    color[y, x] = blur[y, x]
    # Transfer only low-amplitude texture from intact row segments.
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (7, 7), 1.35)
    valid = (safe > 0) & (abs(detail) < 24)
    rows, cols = np.where(valid)
    counts = valid.sum(axis=1)
    if len(cols):
        donors = (np.cumsum(counts) - counts)[y] + x % np.maximum(1, counts[y])
        tex = detail[rows, cols][np.minimum(donors, len(cols) - 1)]
        tex[counts[y] < 6] = 0
        color[y, x] += tex[:, None] * 0.83
    return np.rint(color).clip(0, 255).astype(np.uint8)


def _slanted_mask(roi, slope):
    """Restrict erasure to a narrow stripe through the actual glyph centers."""
    height, width = roi.shape[:2]
    if width < 2.15 * height or width < 50 or width * height > 180_000:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    line = slanted.fit(gray, slope)
    if line is None or line.height < 5 or abs(line.slope) < 0.14:
        return None
    if height < 2.25 * line.height or abs(line.slope) * width < 1.2 * line.height:
        return None
    y, x = np.ogrid[:height, :width]
    band = np.abs(y - line.intercept - x * line.slope) < 0.76 * line.height
    if not band.any() or np.median(gray[band]) < 192:
        return None
    # Label the entire patch before intersecting the slanted band. A rule
    # crossing just the tip of the band otherwise looks like punctuation.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(gray, 0, 165))
    w, h = stats[:, 2:4].T
    protect = (w > 5 * line.height) | (h > 2.5 * line.height)
    protect[0] = False
    ink = (labels != 0) & band & ~protect[labels]
    if ink.mean() < 0.02 or ink.sum() > 0.48 * band.sum():
        return None
    mask = cv2.dilate(ink.astype(np.uint8), None, iterations=max(1, round(line.height * 0.17)))
    mask[protect[labels]] = 0
    return mask


def _row_repair(roi, local, clean, group, origin):
    """Recover fragmented ink inside detected rows after the normal fill.

    A run of broken strokes may have a component height of only two or three
    pixels. Derive the brush radius from the OCR polygons in that case.
    """
    if (
        group.orientation != "horizontal"
        or not 2 <= len(group.lines) <= 48
        or roi.shape[0] * roi.shape[1] > 500_000
    ):
        return None
    dense = group.inclined_paragraph
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    if not dense:
        old = local.crop(gray)
        filled = cv2.cvtColor(local.crop(clean), cv2.COLOR_RGB2GRAY)
        dark = old <= 100
        if not dark.any() or np.count_nonzero(dark & (filled < 128)) < 0.16 * dark.sum():
            return None
        if np.mean(np.ptp(local.crop(roi), axis=2) > 18) > 0.09:
            return None

    rows = np.zeros_like(gray)
    heights = []
    offset = np.int32(origin)
    for line in group.lines:
        geom = small_text.geometry(line)
        if not geom or abs(geom.slope) > 0.55:
            return None
        heights.append(geom.height)
        cv2.fillConvexPoly(rows, np.int32(line.polygon) - offset, 1)
    scale = float(np.median(heights))
    if not 4 <= scale <= 60:
        return None
    rows = cv2.dilate(rows, None, iterations=1)
    if not dense and np.mean((rows == 0) & (gray > 90) & (gray < 239)) < 0.10:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.inRange(gray, 0, 182 if dense else 135)
    )
    outside = np.bincount(labels[rows == 0], minlength=n)
    w, h, area = stats[:, 2:].T
    protect = (outside > 1) | (h > 1.6 * scale) | (w >= 4.5 * scale)
    ink = ~protect
    ink[0] = False
    seed = ink[labels].astype(np.uint8)
    if ink.sum() < 6 or not 0.035 <= seed.sum() / max(1, rows.sum()) <= 0.5:
        return None
    if not dense:
        # A dark gradient may satisfy the coarse residual test even after all
        # lettering has gone. Do not flatten it unless actual glyph positions
        # still contain dark strokes or bright keyline remnants.
        cores = local.crop(seed).astype(bool) & dark
        if not cores.any() or np.mean((filled[cores] < 85) | (filled[cores] > 245)) < 0.02:
            return None
    shell = cv2.dilate(seed, None, iterations=max(1, round(scale * 0.15))) - seed
    if not shell.any() or (gray[shell != 0] > 220).mean() < 0.3:
        return None

    radius = max(1, round(scale * (0.10 if dense else 0.29)))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    if dense:
        # Closely spaced rows often share antialias pixels. Retain components
        # that continue well beyond the entire paragraph, such as its frame.
        protect = (outside > np.maximum(6, area * 0.22)) | (h > scale * 4.2) | (w > scale * 9)
        protect[0] = False
        seed = ((gray < 209) & (rows != 0) & ~protect[labels]).astype(np.uint8)
    protect[0] = False
    protected = protect[labels]
    mask = cv2.dilate(seed, brush)
    if not dense:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, brush)
    mask[protected] = 0
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    mask[protected] = 0
    if not mask.any():
        return None
    if dense:
        valid = ((gray > 213) & (mask == 0)).astype(np.float32)
        if valid.mean() < 0.05:
            return None
        weight = cv2.blur(valid, (17, 17))
        color = cv2.blur(roi * valid[:, :, None], (17, 17))
        fill = np.rint((color + 250 * 0.12) / (weight[:, :, None] + 0.12))
    else:
        # Interpolate the midtones without dragging either the white outline
        # or the black strokes into the repaired area.
        valid = (
            (gray > 85) & (gray < 239) & (cv2.dilate(mask, None, iterations=2) == 0) & ~protected
        )
        if valid.mean() <= 0.06:
            return _tone_rows(roi, mask, protected)
        fill = spread_color(roi, valid.astype(np.float32), 0.04)
        fill = cv2.GaussianBlur(fill, (5, 5), 1.05)
        _restore_texture(fill, mask)
    result = roi.copy()
    cv2.copyTo(fill.clip(0, 255).astype(np.uint8), mask, result)
    return result


def _erase_keyline(roi, mask, size):
    # Leave a small transition outside the white rim. Spread only surrounding
    # colors into the missing strokes, avoiding a ring of light pixels.
    radius = max(2, round(0.114 * size))
    keyline = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2))
    distance = cv2.distanceTransform(255 - keyline, cv2.DIST_L2, 3)
    known = np.minimum(distance / max(2, 0.12 * size), 1.0)
    known *= known * (3 - 2 * known)
    color = spread_color(roi, known)
    return np.rint(color).clip(0, 255).astype(np.uint8)


def _corner_alpha(rgb, box, clean, prior):
    """Do not restore a previous erasure where two patch corners overlap."""
    alpha = None
    for other in prior:
        if not captions.overlaps(box, other):
            continue
        left, top = max(box.x1, other.x1), max(box.y1, other.y1)
        right, bottom = min(box.x2, other.x2), min(box.y2, other.y2)
        # A smaller overlap is entirely inside the detection's padding.
        if min(right - left, bottom - top) <= 5:
            continue
        if right - left > 0.45 * min(box.w, other.w) or bottom - top > 0.45 * min(box.h, other.h):
            continue
        local = Box(left - box.x1, top - box.y1, right - box.x1, bottom - box.y1)
        same = np.all(local.crop(clean) == rgb[top:bottom, left:right], axis=2)
        if same.any():
            if alpha is None:
                alpha = np.full(clean.shape[:2], 255, np.uint8)
            local.crop(alpha)[same] = 0
    return alpha


def _encode_patch(clean, lossless, alpha=None):
    bgr = cv2.cvtColor(clean, cv2.COLOR_RGB2BGR)
    if alpha is not None:
        bgr = np.dstack([bgr, alpha])
    quality = 101 if lossless else 92
    ok, encoded = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError("WebP encoding failed")
    return "data:image/webp;base64," + base64.b64encode(encoded).decode("ascii")


def paper_patch(alpha: np.ndarray, color: np.ndarray) -> tuple[Background, str]:
    """A lossless transparent patch leaves the panel art and balloon edge intact."""
    solid = np.broadcast_to(color, (*alpha.shape, 3)).astype(np.uint8)
    if color.ndim == 3:
        visible = solid[alpha > 0]
        color = np.median(visible if len(visible) else solid.reshape(-1, 3), axis=0).astype(
            np.uint8
        )
    bg = Background("complex", "#{:02x}{:02x}{:02x}".format(*color), contrast_color(color))
    return bg, _encode_patch(solid, True, alpha)


def _finish_balloon(original: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Repair leftover strokes only inside verified, flat white paper."""
    ink = original[:, :, 1] < 172
    if not np.any(ink & (clean[:, :, 1] < 190)):
        return clean
    # An outside sampling ring can include the balloon outline. Check the
    # unprinted pixels inside the contour instead. Leave tones and gradients.
    white = original[~ink]
    if len(white) < 0.60 * ink.size:
        return clean
    paper = np.median(white, axis=0)
    if paper.min() < 246 or np.mean(np.max(np.abs(white - paper), axis=1) <= 5) < 0.82:
        return clean
    retry = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    repaired = clean.copy()
    repaired[retry != 0] = paper
    return repaired


def make_patch(
    rgb: np.ndarray,
    box: Box,
    *,
    slope: float | None = None,
    group: Bubble | None = None,
    prior: tuple[Box, ...] | list[Box] = (),
    lettering: captions.Lettering | None = None,
    inside_balloon: bool = False,
) -> str:
    clean, lossless = restore_pixels(
        rgb, box, slope=slope, group=group, lettering=lettering, inside_balloon=inside_balloon
    )
    return encode_repair(rgb, box, clean, lossless, prior)


def encode_repair(rgb, box, clean, lossless, prior, protected=None):
    alpha = _corner_alpha(rgb, box, clean, prior)
    if protected is not None and protected.any():
        if alpha is None:
            alpha = np.full(clean.shape[:2], 255, np.uint8)
        alpha[protected] = 0
        lossless = True
    return _encode_patch(clean, lossless, alpha)


def restore_pixels(rgb, box, *, slope=None, group=None, lettering=None, inside_balloon=False):
    """Keep source resolution through mask validation and encode only once."""
    if lettering is not None:
        return _erase_keyline(box.crop(rgb), lettering.mask, lettering.size), True
    if slope is not None and min(box.w, box.h) >= 20:
        region = box.crop(rgb)
        tilted = _slanted_mask(region, slope)
        if tilted is not None:
            return cv2.inpaint(region, tilted, 3, cv2.INPAINT_TELEA), True
    padded = box.pad(12, rgb.shape[1], rgb.shape[0])
    roi = padded.crop(rgb)
    x, y = box.x1 - padded.x1, box.y1 - padded.y1
    local = Box(x, y, x + box.w, y + box.h)
    outside = np.ones(roi.shape[:2], bool)
    local.crop(outside)[:] = False
    if not outside.any() and min(roi.shape[:2]) > 2:
        outside[[0, -1], :] = True
        outside[:, [0, -1]] = True
    surface = _surface(roi, outside)
    mask, paper = _letter_mask(roi, outside, min(box.w, box.h), surface)
    clean = roi
    pixels = cv2.countNonZero(mask)
    lossless = surface is not None and box.w * box.h <= 100_000
    # Only intervene when the fallback missed most of the glyphs. Keep known
    # paper, exact periodic screens and ordinary colorful art on their own paths.
    if surface is None and paper is None:
        outlined = _outlined_ink(
            roi, outside, min(box.w, box.h), sparse=pixels < 0.24 * box.w * box.h
        )
        if outlined is not None:
            clean = _tone_rows(roi, *outlined)
            lossless = True
    if clean is roi and 0 < pixels < mask.size:
        if paper is not None and mask.size <= 1_000_000:
            clean = roi.copy()
            # Rebuild the slight shading of pastel paper using only nearby
            # confirmed fill pixels, without sampling the outline or the text.
            center = paper.astype(float)
            valid = cv2.inRange(roi, center - 25, center + 25)
            valid[outside | (mask != 0)] = 0
            valid = (valid != 0).astype(np.float32)
            kernel = (31, 31)
            weight = cv2.blur(valid, kernel)
            colors = cv2.blur(roi * valid[:, :, None], kernel)
            blend = (colors + 0.06 * paper) / (weight[:, :, None] + 0.06)
            cv2.copyTo(np.rint(blend).clip(0, 255).astype(np.uint8), mask, clean)
        elif surface is not None:
            clean = roi.copy()
            cv2.copyTo(surface, mask, clean)
        else:
            # Bound scratch storage for unusually large merged boxes.
            clean = _directional_fill(roi, mask) if pixels <= 250_000 else None
            if clean is None:
                clean = _fill_gaps(roi, mask)
    if group is not None:
        refined = _row_repair(roi, local, clean, group, padded[:2])
        if refined is not None:
            clean = refined
            lossless = True
    # Preserve thin lines and screen dots without re-quantizing small patches.
    output = local.crop(clean)
    if inside_balloon:
        output = _finish_balloon(box.crop(rgb), output)
        lossless = True
    return output, lossless
