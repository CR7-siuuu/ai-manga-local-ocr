"""Native-pixel style extraction and the optional OCR wire fields."""

import io
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from app.ocr import bg_blender, paper, pipeline, printed, scene
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from app.ocr.text_color import TextStyle, extract_text_style
from app.schemas import Block, OCRRequest, OCRResponse

WHITE = "#ffffff"
BLACK = "#000000"
NAVY = "#10275e"
RED = "#8c1718"


def rgb(color):
    return tuple(bytes.fromhex(color[1:]))


def lettering(ink, bg=WHITE, edge=None, *, width=2, stroke=2):
    paper = np.full((84, 226, 3), rgb(bg), np.uint8)
    image = paper.copy()
    if edge:
        cv2.putText(image, "RIVER", (35, 59), 0, 1.5, rgb(edge), width + 2 * stroke, cv2.LINE_AA)
    cv2.putText(image, "RIVER", (35, 59), 0, 1.5, rgb(ink), width, cv2.LINE_AA)
    return image, paper


@pytest.mark.parametrize(
    "ink",
    [
        BLACK,
        "#151615",
        "#4a4a4a",
        RED,
        NAVY,
        "#ff8811",
        "#14b670",
        "#eb429a",
        "#eabd09",
        "#9c5428",
        "#1368ff",
    ],
)
def test_plain_ink_preserves_intentional_tints(ink):
    art, clean = lettering(ink)
    assert extract_text_style(art, clean, bg_color_rgb=rgb(WHITE)) == TextStyle(ink)


@pytest.mark.parametrize(
    "ink,edge,bg",
    [
        ("#ffdf25", NAVY, "#7752a0"),
        (WHITE, "#de1825", "#81398a"),
        (BLACK, WHITE, "#cdcdcd"),
        (WHITE, BLACK, "#242424"),
    ],
)
@pytest.mark.parametrize("stroke", [0, 1, 2, 4, 10])
def test_coverage_is_not_an_outline_and_thick_rings_never_win(ink, edge, bg, stroke):
    art, clean = lettering(ink, bg, edge if stroke else None, stroke=stroke)
    style = extract_text_style(art, clean, bg_color_rgb=rgb(bg))
    assert style.ink_color == ink
    if stroke == 1:
        # A one-pixel keyline may have only fractional coverage.
        assert style.outline_color
        assert max(abs(np.subtract(rgb(edge), rgb(style.outline_color)))) <= 32
    else:
        assert style.outline_color == (edge if stroke else None)


def test_collinear_intermediate_outline_requires_a_plateau():
    art, clean = lettering(BLACK, WHITE, "#838383", stroke=4)
    assert extract_text_style(art, clean) == TextStyle(BLACK, "#838383")
    plain, _ = lettering(BLACK, WHITE)
    assert extract_text_style(plain, clean) == TextStyle(BLACK)


def small_type(ink, size):
    for name in ("arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size)
    im = Image.new("RGB", (200, 40), WHITE)
    ImageDraw.Draw(im).text((7, 3), "Thin strokes", font=font, fill=ink)
    return im


@pytest.mark.parametrize("ink", [BLACK, "#c82437", NAVY, "#4a4a4a"])
def test_small_antialiased_font(ink):
    art = np.asarray(small_type(ink, 14))
    result = extract_text_style(art, np.full_like(art, 255), bg_color_rgb=rgb(WHITE))
    assert result.outline_color is None
    assert max(abs(np.subtract(rgb(ink), rgb(result.ink_color)))) <= 12


@pytest.mark.parametrize("codec,ink", [("JPEG", "#e21921"), ("WEBP", "#1843c5")])
def test_lossy_chroma_does_not_make_an_extra_ring(codec, ink):
    stream = io.BytesIO()
    small_type(ink, 22).save(stream, format=codec, quality=75, subsampling=2)
    with Image.open(stream) as encoded:
        art = np.asarray(encoded.convert("RGB"))
    result = extract_text_style(art, np.full_like(art, 255), bg_color_rgb=rgb(WHITE))
    assert result.outline_color is None
    assert max(abs(np.subtract(rgb(ink), rgb(result.ink_color)))) < 35


def test_balloon_rim_and_panel_rules_rejected_with_or_without_line_hint():
    art, clean = lettering(RED)
    cv2.ellipse(art, (113, 42), (119, 50), 0, 0, 360, (0, 0, 0), 9)
    art[:3] = art[-3:] = 0
    for lines in (None, [], [Box(20, 16, 194, 68)]):
        assert extract_text_style(art, clean, line_boxes=lines) == TextStyle(RED)


def test_alpha_intersects_local_lines_and_does_not_scale_the_color():
    art, clean = lettering(NAVY)
    art[2:80, 165:220] = rgb(RED)
    art[65:79, 10:160] = rgb(BLACK)
    alpha = np.full(art.shape[:2], 3, np.uint8)
    alpha[:, 165:] = 0
    original = art.copy()
    lines = [Box(-2, 22, 220, 59), Box(300, 9, 360, 100)]
    assert extract_text_style(art, clean, alpha, lines) == TextStyle(NAVY)
    assert np.array_equal(art, original)
    assert extract_text_style(art, clean, np.zeros_like(alpha)) == TextStyle()


def test_dominant_ink_excludes_emphasis_word():
    art, clean = lettering("#149455")
    cv2.putText(art, "GO", (176, 54), 0, 0.9, rgb("#df1435"), 2, cv2.LINE_AA)
    assert extract_text_style(art, clean) == TextStyle("#149455")


def test_no_evidence_giant_shift_specks_and_ghost():
    art, clean = lettering("#e2e2e2")
    assert extract_text_style(art, clean, bg_color_rgb=rgb(WHITE)) == TextStyle()
    assert extract_text_style(clean, clean) == TextStyle()
    assert extract_text_style(np.zeros_like(clean), clean) == TextStyle()
    noisy = clean.copy()
    noisy[1::6, 1::7] = 0
    noisy[2::6, 1::7] = 0
    assert extract_text_style(noisy, clean) == TextStyle()
    noisy[8:-8, 8:-8] = 90
    assert extract_text_style(noisy, clean) == TextStyle()


def test_gradient_actual_reconstruction():
    y, x = np.indices((84, 226))
    art = np.uint8([72, 109, 143] + (x / 226 + y / 84)[..., None] * [78, 65, 46])
    cv2.putText(art, "RIVER", (35, 59), 0, 1.5, rgb(NAVY), 10, cv2.LINE_AA)
    cv2.putText(art, "RIVER", (35, 59), 0, 1.5, rgb("#ffdd22"), 2, cv2.LINE_AA)
    box = Box(20, 14, 195, 72)
    assert bg_blender.classify(art, box).kind == "complex"
    clean, _ = bg_blender.restore_pixels(art, box)
    assert extract_text_style(box.crop(art), clean) == TextStyle("#ffdd22", NAVY)


def test_printed_rows_keep_old_hint_and_measure_each_row():
    rows = [lettering(color, "#dfc896", width=4)[0] for color in (NAVY, RED)]
    boxes = [Box(20, y + 10, 193, y + 73) for y in (0, 84)]
    patches = printed.make_print_patches(np.vstack(rows), boxes)
    for box, color in zip(boxes, (NAVY, RED), strict=True):
        assert patches[box].style == TextStyle(color)
        assert patches[box].ink == color


@pytest.mark.parametrize("path", ["scene", "restore", "artwork"])
def test_scene_uses_final_surface_and_protection(monkeypatch, path):
    image, clean = lettering(NAVY)
    box = Box(20, 12, 209, 73)
    line = Box(25, 20, 203, 65)
    group = Bubble(line, [Detection(line, 0.98)], "horizontal")
    alpha = np.ones((box.h, box.w), np.uint8) * 255
    alpha[:, 149:] = 0
    image[21:63, 169:201] = rgb(RED)
    fill = (alpha, box.crop(clean))
    monkeypatch.setattr(scene, "repair", lambda *args: fill if path == "scene" else None)
    monkeypatch.setattr(scene.artwork, "needs_repair", lambda *args: path == "artwork")
    monkeypatch.setattr(scene.artwork, "repair", lambda *args: fill)
    monkeypatch.setattr(
        bg_blender,
        "restore_pixels",
        lambda *args, **kwargs: (box.crop(clean if path == "restore" else image), False),
    )
    block = SimpleNamespace(confidence=0.9)
    scene.erase(
        block,
        image,
        box,
        group,
        [(box, (alpha == 0).astype(np.uint8))],
        [group],
        use_rows=False,
        slope=None,
        prior=[],
    )
    assert block.ink_color == NAVY and block.outline_color is None
    assert block.bg_patch_base64.startswith("data:image/webp;base64,")


def _reader(monkeypatch, image, line):
    reader = object.__new__(pipeline.Pipeline)
    reader.settings = None
    reader.detector = SimpleNamespace(detect=None)
    monkeypatch.setattr(pipeline, "decode_image", lambda _: image)
    monkeypatch.setattr(pipeline, "detect_page", lambda *args: [line])
    monkeypatch.setattr(reader, "_recognize", lambda *args: ("RIVER", 1, "en"))
    return reader


@pytest.mark.parametrize("info,patch", [(True, True), (True, False), (False, True), (False, False)])
def test_pipeline_flags_and_native_pixels(monkeypatch, info, patch):
    image, _ = lettering(RED)
    reader = _reader(monkeypatch, image, Detection(Box(29, 20, 192, 66), 1))
    if not info:
        monkeypatch.setattr(bg_blender, "sample_style", lambda *a: pytest.fail("unexpected work"))
    request = OCRRequest(
        image_base64="unused",
        source_lang="en",
        merge_boxes=False,
        include_bg_info=info,
        include_bg_patch=patch,
    )
    (block,) = reader.run(request).blocks
    assert block.ink_color == (RED if info else None)
    assert block.text_color == (BLACK if info else None)
    assert block.outline_color is None and block.bg_patch_base64 is None
    assert ("ink_color" in block.model_dump()) == info


def test_pipeline_samples_paper_mask_before_encoding(monkeypatch):
    image, clean = lettering(NAVY)
    image[22:65, 164:201] = rgb(RED)
    line = Detection(Box(25, 20, 204, 66), 1)
    reader = _reader(monkeypatch, image, line)
    interior = np.ones(image.shape[:2], np.uint8)
    interior[:, 163:] = 0
    mask = paper.PaperMask(line.box, interior, interior, 0, 0, clean[0, 0], field=clean)
    monkeypatch.setattr(paper, "typeset", lambda *args: (None, mask))
    monkeypatch.setattr(cv2, "imdecode", lambda *args: pytest.fail("decoded a patch"))
    request = OCRRequest(image_base64="unused", source_lang="en", skip_sfx=False)
    (block,) = reader.process(request).blocks
    assert block.bg_patch_base64 and block.bg_type == "complex"
    assert block.ink_color == NAVY and block.outline_color is None


@pytest.mark.parametrize("kind", ["mortar", "split"])
def test_text_connected_to_mortar_or_enclosed_by_a_dark_keyline(kind):
    y, x = np.indices((112, 262))
    if kind == "mortar":
        grid = (y % 18 < 2) | ((x + (y // 18) * 20) % 40 < 2)
        image = np.where(grid[..., None], [227, 213, 192], [181, 111, 89]).astype(np.uint8)
        ink, edge = NAVY, None
    else:
        image = np.where((x < 135)[..., None], [253, 230, 182], [47, 63, 88]).astype(np.uint8)
        ink, edge = WHITE, BLACK
        cv2.putText(image, "RIVER", (58, 72), 0, 1.5, rgb(edge), 9, cv2.LINE_AA)
    cv2.putText(image, "RIVER", (58, 72), 0, 1.5, rgb(ink), 4, cv2.LINE_AA)
    box = Box(48, 30, 205, 82)
    assert bg_blender.classify(image, box).kind == "complex"
    clean, _ = bg_blender.restore_pixels(image, box)
    crop = box.crop(image)
    assert extract_text_style(crop, clean) == TextStyle(ink, edge)
    core = np.all(crop == rgb(ink), axis=2)
    assert np.mean(np.max(cv2.absdiff(crop, clean)[core], axis=1) > 20) > 0.90


def test_optional_style_wire_roundtrip():
    old = Block(
        id=0,
        box_2d=[0, 0, 50, 100],
        text="RIVER",
        detected_lang="en",
        confidence=1,
        orientation="horizontal",
        reading_order=0,
        is_sfx_candidate=False,
        text_color=BLACK,
        print_ink=NAVY,
    )
    legacy = old.model_dump()
    assert "ink_color" not in legacy and "outline_color" not in legacy
    styled = Block(**legacy, ink_color="#efdb51", outline_color=NAVY)
    response = OCRResponse(blocks=[old, styled], elapsed_ms=0)
    assert OCRResponse.model_validate_json(response.model_dump_json()) == response
    assert styled.model_dump() == {**legacy, "ink_color": "#efdb51", "outline_color": NAVY}
    for field, value in [("ink_color", "bad"), ("outline_color", "#FFF"), ("text_color", NAVY)]:
        with pytest.raises(ValidationError):
            Block.model_validate({**legacy, field: value})
