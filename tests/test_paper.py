"""Layout and pixel regressions for general speech interiors and short replies."""

import base64

import cv2
import numpy as np
import pytest

from app.ocr import balloon_recovery, bg_blender, paper, small_text
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble, merge_detections


def group(*boxes, vertical=True):
    lines = [Detection(b, 0.97) for b in boxes]
    box = boxes[0]
    for item in boxes[1:]:
        box = box.union(item)
    return Bubble(box, lines, "vertical" if vertical else "horizontal")


def portrait():
    page = np.full((300, 440, 3), 107, np.uint8)
    cv2.ellipse(page, (223, 111), (66, 92), 0, 0, 360, (255, 255, 255), -1)
    # The tip must not get pulled into the text layout.
    cv2.fillPoly(page, [np.array([[270, 92], [324, 129], [261, 124]])], (255, 255, 255))
    for i in range(4):
        cv2.putText(page, "P", (222, 74 + i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return page


@pytest.mark.parametrize("reverse", [False, True])
def test_typeset_stays_on_paper_with_or_without_gutters(reverse):
    source = portrait()
    if reverse:
        source = 255 - source
    bubble = group(Box(220, 58, 239, 143))
    reference = None
    for right in (0, 1100):
        rgb = np.pad(source, ((0, 0), (0, right), (0, 0)), constant_values=127)
        area, data = paper.typeset(rgb, bubble)
        assert area and data and area.w > 2 * bubble.box.w
        assert 156 < area.x1 < area.x2 < 290 and area.y1 >= 20
        assert np.all(area.crop(rgb)[:, :, 1] != (148 if reverse else 107))
        assert reference is None or area == reference
        reference = area
        assert data.color.tolist() == ([0, 0, 0] if reverse else [255, 255, 255])


def test_long_thin_speech_tail_does_not_pull_down_the_text_or_invalidate_the_body():
    rgb = np.full((275, 264, 3), 93, np.uint8)
    white = (255, 255, 255)
    cv2.ellipse(rgb, (130, 76), (69, 49), 0, 0, 360, white, -1)
    cv2.fillPoly(rgb, [np.array([[100, 104], [116, 110], [124, 188]])], white)
    cv2.putText(rgb, "Now!", (94, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.90, (0, 0, 0), 2)
    rect, mask = paper.typeset(rgb, group(Box(90, 61, 170, 94), vertical=False))
    assert rect and rect.y2 < 125 and mask
    assert (rect.crop(rgb)[:, :, 1] != 93).all()


def test_closed_character_does_not_vote_for_the_hole_inside_the_stroke():
    rgb = np.full((130, 126, 3), 68, np.uint8)
    cv2.ellipse(rgb, (60, 62), (42, 51), 0, 0, 360, (255, 255, 255), -1)
    cv2.rectangle(rgb, (44, 42), (76, 80), (0, 0, 0), 2)
    rect, mask = paper.typeset(rgb, group(Box(41, 39, 80, 84)))
    assert rect and rect.w > 39 and rect.h > 45
    assert mask and mask.ink == Box(43, 41, 78, 82)


def test_eraser_excludes_the_outline_and_preserves_transparent_corners():
    rgb = portrait()
    bubble = group(Box(221, 57, 239, 142))
    _, data = paper.typeset(rgb, bubble)
    erase = bubble.box.pad(67, rgb.shape[1], rgb.shape[0])
    alpha, color = paper.eraser(data, erase, True)
    bg, encoded = bg_blender.paper_patch(alpha, color)
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(encoded.split(",")[1]), np.uint8), -1)
    assert bg.color == "#ffffff"
    assert decoded.shape[:2] == (erase.h, erase.w)
    np.testing.assert_array_equal(decoded[:, :, 3], alpha)
    assert not alpha[erase.crop(rgb)[:, :, 1] == 107].any()
    assert (alpha[erase.crop(rgb)[:, :, 1] == 0] == 255).all()
    assert paper.eraser(data, bubble.box, False) is None


def test_nearby_marks_do_not_turn_page_or_shared_component_into_speech():
    rgb = portrait()
    bubble = group(Box(220, 58, 239, 143))
    rgb[69:124, 189:202] = 0
    assert paper.typeset(rgb, bubble) == (None, None)
    # A white page is not an infinite balloon.
    rgb[rgb == 107] = 255
    assert paper.typeset(rgb, bubble) == (None, None)


def test_terminal_mark_and_vertical_ellipsis_are_owned_by_their_column():
    rgb = portrait()
    bubble = group(Box(220, 58, 239, 121))
    for y in range(64, 100, 6):
        cv2.circle(rgb, (207, y), 1, (0, 0, 0), -1)
    _, data = paper.typeset(rgb, bubble)
    assert data.ink.x1 <= 207 and data.ink.y2 > 132
    # A side note rather than punctuation must be left to its own block.
    rgb[66:100, 195:205] = 0
    assert paper.typeset(rgb, bubble) == (None, None)


def test_erosion_cannot_discard_a_detached_glyph_or_admit_a_rule():
    tone = np.full((90, 80), 255, np.uint8)
    tone[59:71, 45:57] = 0
    tone[72:75, :] = 0
    mask = np.ones_like(tone)
    mask[58:76] = 0
    paper._recover_strokes(mask, tone, Box(31, 13, 59, 76))
    assert mask[59:71, 45:57].all()
    assert not mask[72:75].any()


def test_two_repeated_offsets_split_but_a_single_paragraph_stays_whole():
    rgb = np.full((300, 260, 3), 80, np.uint8)
    rgb[5:106, 19:157] = 255
    rgb[90:196, 81:221] = 255
    first = [Box(34, 21, 135, 46), Box(24, 48, 145, 73)]
    last = [Box(91, 94, 210, 120), Box(103, 122, 201, 147)]
    parts = paper.split_stacks(rgb, group(*first, *last, vertical=False))
    assert [p.box for p in parts] == [first[0].union(first[1]), last[0].union(last[1])]
    together = group(*first, Box(46, 80, 139, 107), Box(39, 111, 127, 139), vertical=False)
    assert paper.split_stacks(rgb, together) == [together]
    text_page = np.full_like(rgb, 255)
    normal = group(*first, *last, vertical=False)
    assert paper.split_stacks(text_page, normal) == [normal]


def test_narrow_row_requires_an_actual_step_between_the_replies():
    rgb = np.full((220, 240, 3), 67, np.uint8)
    white = (255, 255, 255)
    cv2.ellipse(rgb, (90, 63), (48, 27), 0, 0, 360, white, -1)
    cv2.ellipse(rgb, (126, 120), (63, 46), 0, 0, 360, white, -1)
    rows = [Box(64, 45, 114, 82), Box(117, 96, 133, 114), Box(82, 119, 170, 147)]
    for box in rows:
        cv2.rectangle(rgb, (box.x1 + 3, box.y1 + 4), (box.x2 - 3, box.y2 - 6), (0, 0, 0), 2)
    paragraph = group(*rows, vertical=False)
    parts = paper.split_stacks(rgb, paragraph)
    assert [p.box for p in parts] == [rows[0], rows[1].union(rows[2])]
    for part in parts:
        rect, mask = paper.typeset(rgb, part)
        assert rect and mask and (rect.crop(rgb)[:, :, 1] != 67).all()
    flat = rgb.copy()
    flat[flat != 0] = 67
    flat[36:167, 42:190] = 255
    flat[rgb == 0] = 0
    assert paper.split_stacks(flat, paragraph) == [paragraph]


def test_white_speech_and_close_colored_sign_have_distinct_owners():
    rgb = np.full((290, 320, 3), 143, np.uint8)
    rgb[52:232, 60:146] = 255
    a, b, sign = Box(75, 72, 99, 194), Box(110, 72, 133, 172), Box(148, 48, 239, 153)
    lines = [Detection(r, 0.95) for r in (a, b, sign)]
    assert {g.box for g in merge_detections(lines, rgb)} == {a.union(b), sign}


def test_small_reaction_requires_new_detector_evidence():
    rgb = np.full((500, 380, 3), 86, np.uint8)
    cv2.ellipse(rgb, (185, 259), (48, 52), 0, 0, 360, (255, 255, 255), -1)
    for y in (239, 265):
        cv2.rectangle(rgb, (177, y), (192, y + 15), (0, 0, 0), 2)
    other = group(Box(60, 30, 83, 146))
    assert balloon_recovery.short_replies(rgb, [other], lambda _: [], "auto", "ja") == [other]

    def detector(image):
        height, width = image.shape[:2]
        return [Detection(Box(width // 2 - 17, height // 3, width // 2 + 17, height // 2), 0.93)]

    result = balloon_recovery.short_replies(rgb, [other], detector, "auto", "ja")
    assert len(result) == 2 and result[1].bubble_box
    assert result[1].erase_box.y2 > 282
    assert balloon_recovery.short_replies(rgb, result, detector, "auto", "ja") == result


def test_art_filter_is_conservative_about_real_short_reactions():
    rgb = np.full((40, 50, 3), 129, np.uint8)
    b = Box(0, 0, 50, 40)
    for phrase, confidence in (("Hi", 0.93), ("本当？", 0.93), ("Pow", 0.49)):
        assert not small_text.unlikely_reading(rgb, b, phrase, confidence)
    for phrase, confidence in (("[]", 0.8), ("던", 0.22), ("．．．", 0.85)):
        assert small_text.unlikely_reading(rgb, b, phrase, confidence)
    rgb[:] = (168, 242, 181)
    assert small_text.unlikely_reading(rgb, b, "SDU 두", 0.49)
    assert not small_text.unlikely_reading(rgb, b, "어디야?", 0.92)


def test_merged_multicolumn_detection_does_not_turn_the_right_column_into_ruby():
    paragraph = group(
        Box(50, 22, 155, 231),
        Box(160, 34, 182, 156),
        Box(130, 25, 160, 148),
        Box(62, 32, 85, 101),
    )
    assert paragraph.japanese_crop() == paragraph.box


def test_detach_an_independent_effect_touching_the_lower_edge():
    rgb = np.full((370, 270, 3), 123, np.uint8)
    rgb[31:252, 34:189] = 255
    rgb[261:346, 44:98] = 255
    for x in (63, 116, 164):
        for y in range(67, 230, 28):
            cv2.putText(rgb, "A", (x - 9, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.putText(rgb, "!", (65, 307), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    boxes = [
        Box(54, 47, 152, 228),
        Box(154, 45, 180, 215),
        Box(48, 43, 76, 228),
        Box(60, 249, 85, 270),
        Box(62, 272, 87, 321),
    ]
    paragraph = group(*boxes)
    main, effect = paper.split_stacks(rgb, paragraph)
    assert len(main.lines) == 3 and main.box.y2 == 228
    assert len(effect.lines) == 2 and effect.box.y1 == 249
    room, data = paper.typeset(rgb, main)
    assert room and data and room.y2 < 252 and data.ink.y2 < 252
    # The same DB boxes on one unbroken sheet must not be separated.
    rgb[31:346, 34:189] = 255
    assert paper.split_stacks(rgb, paragraph) == [paragraph]


def test_merged_row_of_exclamations_requires_both_stems_and_dots():
    page = np.full((290, 360, 3), 89, np.uint8)
    cv2.ellipse(page, (155, 97), (92, 66), 0, 0, 360, (255, 255, 255), -1)
    cv2.putText(page, "WAIT", (112, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 0, 0), 2)
    reply = group(Box(94, 62, 214, 94), vertical=False)
    for x in (133, 154, 175):
        page[101:116, x : x + 2] = 0
    assert paper._terminal_marks(page[:, :, 1] == 0, reply.box) == 0
    for x in (133, 154, 175):
        page[118:121, x : x + 3] = 0
    room, data = paper.typeset(page, reply)
    assert room and data and data.exclamations == 3 and data.ink.y2 == 121
    assert data.mask[119 - data.y, 154 - data.x] == 1
    page[110:122, 199:211] = 0
    assert paper._terminal_marks(page[:, :, 1] == 0, reply.box) == 0


def test_short_caption_in_tall_frame_preserves_trailing_rule():
    page = np.full((530, 360, 3), 100, np.uint8)
    page[93:296, 139:221] = 255
    for y in (146, 170):
        cv2.putText(page, "O", (173, y), cv2.FONT_HERSHEY_SIMPLEX, 0.59, (0, 0, 0), 2)
    page[188:230, 180] = 0
    short = group(Box(171, 128, 191, 174))
    room, data = paper.typeset(page, short)
    assert room and data
    assert room.y2 < 188 and data.ink.y2 < 188
    mask, _ = paper.eraser(data, Box(142, 117, 219, 234), True)
    assert mask[188 - 117 : 230 - 117].sum() == 0


def test_fragment_across_vertical_columns_must_share_the_same_paper():
    rgb = np.full((290, 336, 3), 91, np.uint8)
    rgb[62:213, 52:202] = 255
    for x in (75, 112, 149):
        for y in (90, 120, 150, 180):
            cv2.putText(rgb, "K", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.71, (0, 0, 0), 2)
    text = group(Box(72, 68, 98, 157), Box(109, 68, 135, 157), Box(146, 68, 172, 157))
    fragment = group(Box(75, 151, 169, 188), vertical=False)
    pair = [text, fragment]
    assert paper.refine_groups(rgb, pair, {}, vertical=False) == pair
    assert paper.refine_groups(rgb, pair, {fragment.box: 0}, vertical=True) == pair
    (merged,) = paper.refine_groups(rgb, pair, {}, vertical=True)
    assert merged.orientation == "vertical" and merged.box == text.box.union(fragment.box)
    assert len(merged.lines) == 4
    rgb[156:160, 51:203] = 0
    assert paper.refine_groups(rgb, pair, {}, vertical=True) == pair


@pytest.mark.parametrize("flip", [False, True])
def test_occluded_sign_leaves_the_balloon_contour_and_label_rules_visible(flip):
    box = Box(105, 162, 241, 197)
    text = Box(110, 167, 236, 192)
    mask = np.zeros((183, 182), np.uint8)
    cv2.circle(mask, (90, 90), 88, 1, -1)
    region = Box(168, 9, 350, 192) if not flip else Box(-4, 9, 178, 192)
    room, alpha = paper.clip_label(box, text, [(region, mask)])
    assert 0 < alpha.sum() < 255 * alpha.size
    assert room.w >= 65 and room.h >= 15
    assert box.x1 < room.x1 < room.x2 < box.x2
    assert not alpha[:2, :].any() and not alpha[-2:, :].any()
    y, x = np.indices(alpha.shape)
    distance = np.hypot(x + box.x1 - region.x1 - 90, y + box.y1 - region.y1 - 90)
    assert not (alpha[distance <= 89]).any()
    assert (alpha[(distance > 98) & (y >= 5) & (y < 30) & (x >= 5) & (x < 131)] == 255).all()
    assert paper.clip_label(box, text, []) is None
    assert paper.clip_label(box, text, [(Box(360, 51, 542, 234), mask)]) is None


def test_no_repeated_glyph_in_single_vertical_label_with_long_rule():
    image = np.full((430, 250, 3), 98, np.uint8)
    image[51:255, 60:145] = 255
    for y in (110, 133):
        cv2.putText(image, "A", (93, y), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 2)
    image[149:195, 102] = 40
    room, data = paper.typeset(image, group(Box(92, 92, 112, 131)))
    assert room and data and 131 < data.ink.y2 < room.y2 < 149
    assert data.mask.shape == data.interior.shape


def test_dark_bubble_and_overlapping_large_effect_are_independent():
    rgb = np.full((420, 540, 3), 154, np.uint8)
    rgb[120:228, 86:211] = 7
    rows = [Box(103, 128, 196, 154), Box(103, 160, 198, 184), Box(108, 194, 193, 216)]
    effect = Box(177, 98, 487, 339)
    groups = merge_detections([Detection(r, 0.98) for r in [*rows, effect]], rgb)
    assert len(groups) == 2
    assert sorted(len(g.lines) for g in groups) == [1, 3]


def test_three_lobes_are_kept_in_order_next_to_a_tall_neighbor():
    from app.ocr.merger import sort_bubbles

    rgb = np.full((360, 490, 3), 105, np.uint8)
    rows = []
    for cx, cy, w in ((309, 90, 99), (317, 160, 60), (310, 230, 86)):
        cv2.ellipse(rgb, (cx, cy), (77, 44), 0, 0, 360, (255, 255, 255), -1)
        for dy in (-12, 12):
            row = Box(cx - w // 2, cy + dy - 10, cx + w // 2, cy + dy + 10)
            rows.append(row)
            cv2.putText(
                rgb, "hey", (cx - 20, cy + dy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2
            )
    paragraph = group(*rows, vertical=False)
    parts = paper.split_stacks(rgb, paragraph)
    assert [p.lines for p in parts] == [paragraph.lines[i : i + 2] for i in (0, 2, 4)]
    # A pre-existing split between the last two replies must not prevent
    # finding the waist between the first two.
    partial = [group(*rows[:4], vertical=False), group(*rows[4:], vertical=False)]
    linked = paper.refine_groups(rgb, partial, {}, vertical=True)
    assert [g.box for g in linked] == [g.box for g in parts]
    for p in parts:
        room, data = paper.typeset(rgb, p)
        assert room and data and (room.crop(rgb)[:, :, 1] != 105).all()
        assert data.ink.y1 >= p.box.y1 and data.ink.y2 <= p.box.y2 + 2
    neighbor = group(Box(50, 21, 205, 288), vertical=False)
    for direction in ("ltr", "rtl"):
        result = sort_bubbles([neighbor, *parts], direction, "auto")
        assert [p for p in result if p is not neighbor] == parts


def test_regular_leading_is_not_split_on_an_irregular_border():
    rgb = np.full((300, 340, 3), 150, np.uint8)
    rows = []
    for cy in (83, 117, 151, 185):
        cv2.ellipse(rgb, (138, cy), (79, 24), 0, 0, 360, (255, 255, 255), -1)
        rows.append(Box(80, cy - 11, 196, cy + 11))
        cv2.putText(rgb, "ROW", (99, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 0), 2)
    paragraph = group(*rows, vertical=False)
    assert paper.split_stacks(rgb, paragraph) == [paragraph]


def test_long_joined_detection_needs_shifted_baselines_and_two_paper_shapes():
    rgb = np.full((230, 550, 3), 92, np.uint8)
    rgb[50:105, 55:350] = 255
    rgb[46:155, 310:477] = 255
    cv2.putText(rgb, "CHECK THE MAP!", (85, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 0, 0), 2)
    for i in range(3):
        cv2.putText(
            rgb, "TURN LEFT", (336, 92 + i * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 2
        )
    rows = [Box(83, 59, 455, 97), Box(332, 98, 457, 119), Box(332, 121, 457, 143)]
    paragraph = group(*rows, vertical=False)
    left, right = paper.split_stacks(rgb, paragraph)
    assert len(left.lines) == 1 and len(right.lines) == 3
    assert left.box.x2 < right.box.x1
    a, b = [paper.typeset(rgb, p) for p in (left, right)]
    assert a[0] and a[1] and b[0] and b[1]
    assert a[0].x2 <= b[0].x1 and a[1].ink.x2 < b[1].ink.x1
    # A hanging indent on the same white panel is not another speaker.
    rgb[105:155, 55:310] = 255
    assert paper.split_stacks(rgb, paragraph) == [paragraph]
