"""Colour, ownership, alignment and vertical reading regressions without model files."""

import base64

import cv2
import numpy as np
import pytest

from app.ocr import bg_blender, joined_dialogue, joints, paper
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.ocr.pipeline import _aligned_patch, normalize
from app.ocr.recognizer_ja import (
    contrast_on_paper,
    passage_bounds,
    read_upright_passage,
    reread_japanese,
    trailing_stop,
)
from app.ocr.recognizer_ml import _capital_spaces, _overlapping_words, _wrapped_english
from benchmarks.balloons.train_joints import evaluate


def column(box):
    return Bubble(box, [Detection(box, 0.96)], "vertical")


def strokes(image, box, ink, spacing=19):
    for y in range(box.y1, box.y2 - 12, spacing):
        cv2.rectangle(image, (box.x1, y), (box.x2 - 1, y + 12), ink, 1)
        cv2.line(image, (box.x1 + 3, y + 6), (box.x2 - 3, y + 6), ink, 1)


@pytest.mark.parametrize(
    "tone,pen",
    [
        ((255, 255, 255), (10, 10, 10)),
        ((243, 153, 175), (44, 12, 38)),
        ((24, 73, 151), (253, 251, 241)),
    ],
)
def test_pinched_two_lobes_one_ocr_detection(tone, pen):
    pic = np.full((440, 310, 3), 108, np.uint8)
    for cy in [126, 312]:
        cv2.ellipse(pic, (155, cy), (70, 112), 0, 0, 360, tone, -1)
    strokes(pic, Box(147, 75, 164, 215), pen)
    strokes(pic, Box(147, 225, 164, 365), pen)
    original = column(Box(145, 72, 167, 369))
    upper, lower = joined_dialogue.refine(pic, [original], {}, "auto", "ja")
    assert upper.box.y2 < lower.box.y1 and upper.bubble_box.y2 <= lower.bubble_box.y1
    assert upper.box.y1 < 80 and lower.box.y2 > 343
    assert upper.lines[0].box.y2 <= lower.lines[0].box.y1
    assert original.lines[0].box == original.box
    for part in [upper, lower]:
        room, mask = paper.typeset(pic, part)
        assert room == part.bubble_box and mask
        assert bg_blender.contrast_color(mask.color) == bg_blender.contrast_color(tone)


def test_blank_gutter_does_not_split_a_single_caption_or_unbounded_text():
    pic = np.full((440, 310, 3), 108, np.uint8)
    cv2.ellipse(pic, (155, 219), (84, 204), 0, 0, 360, (240, 148, 168), -1)
    for y in [75, 234]:
        strokes(pic, Box(147, y, 165, y + 112), (30, 30, 30))
    group = column(Box(144, 70, 169, 350))
    for source in [pic, np.full_like(pic, (240, 148, 168))]:
        assert joined_dialogue.refine(source, [group], {}, "auto", "ja") == [group]


def test_staircase_keeps_neighbour_dilations_disjoint_at_one_pixel_gap():
    pic = np.full((420, 280, 3), 113, np.uint8)
    fill = (206, 145, 184)
    pic[20:252, 102:231] = fill
    pic[138:370, 50:185] = fill
    right, left = Box(144, 64, 163, 225), Box(124, 162, 143, 325)
    for b in (right, left):
        strokes(pic, b, (36, 32, 33))
    group = Bubble(right.union(left), [Detection(b, 0.94) for b in [right, left]], "vertical")
    one, two = joined_dialogue.refine(pic, [group], {}, "auto", "ja")
    assert one.box.x1 >= two.box.x2 and one.box.y1 < two.box.y1
    assert one.bubble_box.x1 >= two.bubble_box.x2
    paints = []
    for side in (one, two):
        _, mask = paper.typeset(pic, side)
        rect = mask.ink.pad(5, 280, 420)
        alpha, color = paper.eraser(mask, rect, True)
        combined = np.zeros(pic.shape[:2], np.uint8)
        rect.crop(combined)[:] = alpha
        assert np.array_equal(color, fill)
        paints.append(combined > 0)
    assert not (paints[0] & paints[1]).any()
    assert np.all((paints[0] | paints[1])[pic[:, :, 0] == 36])
    assert not (paints[0] | paints[1])[pic[:, :, 0] == 113].any()


@pytest.mark.parametrize("shade", [False, True])
def test_tinted_interior_repairs_the_first_glyph_but_excludes_the_rim(shade):
    h, w = 256, 132
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (66, 128), (48, 111), 0, 0, 360, 1, -1)
    pic = np.full((h, w, 3), 40, np.uint8)
    surface = np.full_like(pic, (245, 161, 201))
    if shade:
        surface[:, :, 1] = np.linspace(136, 181, h).astype(np.uint8)[:, None]
    pic[mask > 0] = surface[mask > 0]
    source = pic.copy()
    # Contact with one point of the contour should not exclude the whole glyph.
    pen = (20, 28, 34)
    first = int(np.flatnonzero(mask[49])[-1])
    cv2.rectangle(pic, (first - 12, 49), (first, 63), pen, 1)
    strokes(pic, Box(71, 68, 87, 174), pen)
    strokes(pic, Box(45, 65, 61, 211), pen)
    group = column(Box(44, 46, first + 2, 212))
    _, data = paper.typeset(pic, group)
    assert data
    box = data.ink.pad(5, w, h)
    alpha, color = paper.eraser(data, box, True)
    bg, encoded = bg_blender.paper_patch(alpha, color)
    patch = cv2.imdecode(np.frombuffer(base64.b64decode(encoded.split(",")[1]), np.uint8), -1)
    assert bg.kind == "complex" and bg.text_color == "#000000"
    assert patch.shape == (box.h, box.w, 4)
    assert not alpha[box.crop(mask) == 0].any()
    strong = box.crop(pic)[:, :, 0] == 20
    assert (alpha[strong] == 255).mean() > 0.97
    clean = patch[:, :, :3][:, :, ::-1]
    assert np.mean(cv2.absdiff(clean, box.crop(source))[strong & (alpha > 0)]) < 3
    assert (data.field is not None) == shade


def test_smooth_coloured_gradient_has_no_balloon_boundary():
    im = np.full((310, 520, 3), (27, 38, 112), np.uint8)
    im[:, :, 0] = np.linspace(5, 168, 520).astype(np.uint8)
    box = Box(251, 73, 271, 267)
    strokes(im, box, (252, 252, 252))
    assert paper._tinted(im, box) is None


@pytest.mark.parametrize("width,height", [(800, 600), (1440, 2100), (1300, 14400), (2049, 12307)])
def test_eraser_covers_its_input_on_the_canvas_grid(width, height):
    original = Box(17, 123, width - 11, height - 17)
    new = _aligned_patch(original, width, height)
    assert new.union(original) == new and new.pad(0, width, height) == new
    t, l, b, r = normalize(new, width, height)
    assert new == Box(
        *[
            (n * size + 500) // 1000
            for n, size in zip((l, t, r, b), (width, height, width, height), strict=True)
        ]
    )


@pytest.mark.parametrize("reverse", [True, False])
def test_tall_passage_packs_columns_in_order_without_extra_ids(reverse):
    im = np.full((615, 64, 3), 255, np.uint8)
    for i in range(29):
        cv2.rectangle(im, (25, 17 + i * 20), (36, 29 + i * 20), (15,) * 3, -1 if i < 14 else 1)
    box = Box(22, 16, 40, 592)
    cv2.circle(im, (28, 601), 3, (15,) * 3, 1)
    if reverse:
        im = 255 - im
    calls = []

    def read(crop):
        calls.append(crop.shape)
        assert crop.shape[1] > 2 * box.w
        assert (crop[:, crop.shape[1] // 2 :] < 60).sum() > (
            crop[:, : crop.shape[1] // 2] < 60
        ).sum()
        return "あいうえお" * 5, 0.999

    group = column(box)
    stop = trailing_stop(im, box)
    assert stop and stop.y2 == 605
    assert passage_bounds(im, group, [group]) == stop
    assert read_upright_passage(im, group, read) == ("あいうえお" * 5 + "。", 0.999)
    assert len(calls) == 1
    # A solid dot does not establish a punctuation ring.
    cv2.circle(im, (28, 601), 3, ((255 if reverse else 15),) * 3, -1)
    assert trailing_stop(im, box) is None


def test_reject_unbroken_strokes_and_invalid_partial_readings():
    im = np.full((560, 106, 3), 250, np.uint8)
    box = Box(44, 13, 61, 533)
    im[13:533, 51:55] = 8
    assert not read_upright_passage(im, column(box), lambda _: pytest.fail("cut through a stroke"))
    im[:] = 250
    strokes(im, box, (10, 10, 10))
    assert read_upright_passage(im, column(box), lambda _: ("?", 0.1)) is None


@pytest.mark.parametrize("rule", [False, True])
def test_a_highlight_is_not_a_divider_but_a_rule_keeps_its_columns(rule):
    h, w = 265, 190
    image = np.full((h, w, 3), 62, np.uint8)
    shape = np.zeros((h, w), np.uint8)
    cv2.ellipse(shape, (95, 132), (76, 121), 0, 0, 360, 1, -1)
    rows, cols = np.ogrid[:h, :w]
    image[shape > 0] = (18, 61, 106)
    image[(shape > 0) & (cols + rows * 0.56 < 165)] = (68, 111, 156)
    if rule:
        image[13:252, 94:97] = 0
    first, last = Box(104, 58, 122, 208), Box(66, 60, 85, 208)
    blank = image.copy()
    strokes(image, first, (238, 229, 181))
    strokes(image, last, (155, 178, 202))
    groups = [column(first), column(last)]
    result = joined_dialogue.refine(image, groups, {}, "auto", "ja")
    if rule:
        assert result == groups
        return
    (merged,) = result
    assert merged.box == first.union(last)
    # A fragment detected on the left but grouped with the right must
    # not cause the left sentence to be read a second time.
    mark = Detection(Box(71, 62, 79, 70), 0.73)
    partial = Bubble(first.union(mark.box), [*groups[0].lines, mark], "vertical")
    lower = column(last._replace(y1=106))
    (combined,) = joined_dialogue.refine(image, [partial, lower], {}, "auto", "ja")
    assert combined.box == merged.box
    _, mask = paper.typeset(image, merged)
    assert mask and mask.field is not None
    alpha, field = paper.eraser(mask, Box(0, 0, w, h), True)
    stroke = np.any(image != blank, axis=2)
    assert (alpha[stroke] == 255).all()
    assert not alpha[shape == 0].any()
    assert np.mean(cv2.absdiff(blank, field)[stroke]) < 12
    # Don't absorb a neighbour or a manually excluded band.
    assert joined_dialogue.refine(image, groups, {first: 1}, "auto", "ja") == groups


def test_shading_does_not_reinstate_opposite_ink_or_change_the_original():
    surface = np.full((96, 72, 3), (62, 81, 119), np.uint8)
    surface[:, :35] = (27, 46, 84)
    original = surface.copy()
    mask = np.zeros(surface.shape[:2], np.uint8)
    mask[15:80, 13:55] = 1
    inside = np.ones_like(mask)
    estimate = surface.copy()
    estimate[mask > 0] = (62, 81, 119)
    original[15:80, 29:48] = 251
    result = bg_blender.refine_shading(original, inside, mask, estimate)
    before = cv2.absdiff(estimate, surface)[mask != 0]
    after = cv2.absdiff(result, surface)[mask != 0]
    assert after.mean() < before.mean() / 2
    assert np.max(result) <= np.max(surface)
    assert np.all(original[15:80, 29:48] == 251)
    original[15:80, 29:33] = 0
    assert bg_blender.refine_shading(original, inside, mask, estimate) is estimate


def test_staggered_short_columns_stay_in_one_reading_and_require_confidence():
    image = np.full((285, 210, 3), 255, np.uint8)
    boxes = [Box(40, 93, 62, 188), Box(83, 79, 104, 232), Box(124, 29, 148, 163)]
    for i, box in enumerate(boxes):
        box.crop(image)[:] = 200 + 10 * i
    group = Bubble(Box(40, 29, 148, 232), [Detection(b, 0.95) for b in boxes], "vertical")
    text = "天気がとてもいいね"

    def read(crop):
        return {220: "天気が", 210: "とても", 200: "いいね"}[crop.min()], 0.994

    assert reread_japanese(image, group, "天気がとしてもいいね", 0.87, read)[0] == text
    assert reread_japanese(image, group, text, 0.87, lambda _: ("別", 0.8))[0] == text
    assert reread_japanese(image, group, text, 0.98, None)[0] == text
    assert len(group.lines) == 3
    group.lines[1] = Detection(Box(58, 79, 83, 232), 0.95)
    assert reread_japanese(image, group, text, 0.87, None)[0] == text


def test_equal_luminance_tinted_ink_is_visible_to_the_grayscale_reader():
    image = np.full((160, 52, 3), (60, 170, 120), np.uint8)
    strokes(image, Box(18, 8, 34, 150), (190, 100, 140))
    original = image.copy()
    assert np.ptp(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)) < 3
    enhanced = contrast_on_paper(image)
    assert np.ptp(cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)) == 255
    assert np.array_equal(image, original)
    neutral = np.full_like(image, 234)
    assert contrast_on_paper(neutral) is neutral


def test_overlapping_words_are_read_once_but_rows_and_nearby_words_stay_separate():
    words = [
        Detection(Box(11, 14, 75, 37), 0.9),
        Detection(Box(62, 14, 180, 37), 0.8),
        Detection(Box(177, 22, 181, 26), 0.6),
        Detection(Box(187, 14, 245, 38), 0.8),
        Detection(Box(12, 32, 248, 55), 0.94),
    ]
    assert _overlapping_words(words) == [Detection(Box(11, 14, 181, 37), 0.9), *words[-2:]]


def paired_caption(tone, reverse=False, convex=False):
    image = np.full((280, 292, 3), 83, np.uint8)
    if convex:
        cv2.ellipse(image, (146, 138), (140, 134), 0, 0, 360, tone, -1)
    else:
        for cx, cy in [(88, 169), (204, 106)]:
            cv2.ellipse(image, (cx, cy), (79, 99), 0, 0, 360, tone, -1)
    rows = []
    for start, center in [(1, 204), (4, 88)]:
        for n in range(start, start + 6):
            b = Box(center - 45, 30 + 20 * n, center + 45, 43 + 20 * n)
            strokes(image, b, (8, 8, 8))
            if n == 4:
                b = Box(43, b.y1, 249, b.y2)
                if start == 4:
                    continue
            rows.append(b)
    if reverse:
        image = np.ascontiguousarray(image[:, ::-1])
        rows = [Box(292 - b.x2, b.y1, 292 - b.x1, b.y2) for b in rows]
    seen = [Detection(b, 0.94) for b in sorted(rows, key=lambda b: b.y1)]
    return image, Bubble(Box(43, 50, 249, 223), seen, "horizontal")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("tone", [(255, 255, 255), (170, 211, 249)])
def test_two_offset_horizontal_stacks_with_a_joined_line(reverse, tone):
    image, group = paired_caption(tone, reverse)
    upper, lower = joined_dialogue.refine(image, [group], {}, "auto", "en")
    assert [upper.reading_order, lower.reading_order] == [0, 1]
    assert upper.box.y1 < lower.box.y1 < upper.box.y2
    left, right = (upper, lower) if reverse else (lower, upper)
    assert left.bubble_box.x2 < right.bubble_box.x1
    assert left.box.x2 < right.box.x1
    owners = []
    for child in [left, right]:
        assert child.orientation == "horizontal" and len(child.lines) == 6
        assert all(line.box.w < 110 for line in child.lines)
        room, mask = paper.typeset(image, child)
        assert mask and room == child.bubble_box
        layer = np.zeros(image.shape[:2], np.uint8)
        h, w = mask.mask.shape
        layer[mask.y : mask.y + h, mask.x : mask.x + w] = mask.mask
        owners.append(layer != 0)
    assert not (owners[0] & owners[1]).any()
    assert (owners[0] | owners[1])[image[:, :, 0] == 8].all()


def test_two_indented_stacks_do_not_split_convex_paper_or_a_printed_band():
    image, group = paired_caption((255, 255, 255), convex=True)
    assert joined_dialogue.refine(image, [group], {}, "auto", "en") == [group]
    image, group = paired_caption((255, 255, 255))
    assert joined_dialogue.refine(image, [group], {group.box: 1}, "auto", "en") == [group]


def test_capital_spacing_and_hyphens_keep_original_word_boundaries():
    crop = np.full((21, 98, 3), 255, np.uint8)
    for x in [3, 12, 30, 49, 58, 67, 76, 85]:
        crop[3:18, x : x + 7] = 0
    assert _capital_spaces("IFICOULD", crop) == "IF I COULD"
    assert _capital_spaces("IF I COULD", crop) == "IF I COULD"
    assert _capital_spaces("NOTSURE", crop) == "NOTSURE"
    assert _wrapped_english(["PRETTY", "IMPRES-", "SIVE, ISN'T IT?"]) == "PRETTY IMPRESSIVE, ISN'T IT?"
    assert _wrapped_english(["A WELL-", "KNOWN STORY"]) == "A WELL-KNOWN STORY"
    assert _wrapped_english(["I-", "I KNOW"]) == "I- I KNOW"


def test_seam_model_preserves_the_held_out_images_and_convex_controls():
    stats = evaluate("test", joints.BIAS, joints.WEIGHTS)
    assert stats["sheet"] == [12, 0, 12]
    assert stats["single"] == stats["tails"] == [60, 0, 60]
    # Report scorer coverage apart from full OCR, which also uses geometric
    # fallback and independently detected passages.
    assert stats["step"][0] >= 48 and stats["stack"][0] >= 44
