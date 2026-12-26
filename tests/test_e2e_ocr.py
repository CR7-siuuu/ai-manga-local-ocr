"""These tests require real model files. A cold run downloads them and never skips."""

import base64
import io

import pytest
from PIL import Image, ImageDraw

from app.ocr.recognizer_ja import postprocess
from app.ocr.recognizer_ml import script
from benchmarks.generate_samples import font


def submit(client, page, **flags):
    data = {"image_base64": page["image_base64"], "source_lang": page["source_lang"], **flags}
    response = client.post("/ocr", json=data)
    assert response.status_code == 200, response.text[:250]
    assert response.headers["content-type"] == "application/json; charset=utf-8"
    result = response.json()
    assert result["elapsed_ms"] > 0
    return result["blocks"]


@pytest.mark.e2e
@pytest.mark.parametrize(
    "index", range(6), ids=["ruby", "color", "impact", "webtoon", "comic", "auto"]
)
def test_real_onnx_pages(client, pages, index):
    page = pages[index]
    blocks = submit(client, page, skip_sfx=False)
    width, height = page["size"]
    assert len(blocks) == len(page["targets"])
    for i, (block, target) in enumerate(zip(blocks, page["targets"], strict=True)):
        assert block["id"] == block["reading_order"] == i
        assert block["text"] == target["text"]
        assert block["detected_lang"] == target["lang"]
        assert 0 < block["confidence"] <= 1
        y1, x1, y2, x2 = block["box_2d"]
        x, y = target["center"]
        assert 0 <= y1 < 1000 * y / height < y2 <= 1000
        assert 0 <= x1 < 1000 * x / width < x2 <= 1000
        assert block["is_sfx_candidate"] == (target["text"] == "BAM")
        if index == 2:
            assert block["bg_type"] == "complex"
            assert block["bg_patch_base64"].startswith("data:image/webp;base64,")
        else:
            assert block["bg_type"] == "solid" and block["bg_patch_base64"] is None
    if index == 0:
        assert all(b["orientation"] == "vertical" for b in blocks)
    if index == 1:
        assert [b["bg_color"] for b in blocks] == ["#ffefbd", "#d9f6fc"]
    if index == 3:
        assert blocks[1]["box_2d"][0] < 1400 / 3.6 < blocks[1]["box_2d"][2]


@pytest.mark.e2e
def test_filtering_and_flags(client, pages):
    impact = pages[2]
    kept = submit(client, impact, include_bg_patch=False)
    assert [b["text"] for b in kept] == ["LOOK OUT!"]
    assert kept[0]["bg_type"] == "complex" and kept[0]["bg_patch_base64"] is None
    hidden = submit(client, impact, include_bg_info=False)
    assert len(hidden) == 1 and all(
        hidden[0][k] is None for k in ("bg_type", "bg_color", "text_color", "bg_patch_base64")
    )
    assert len(submit(client, pages[4], merge_boxes=False)) > 3


@pytest.mark.e2e
@pytest.mark.parametrize(
    "lang,text", [("zh-CN", "明天见"), ("zh-TW", "臺灣"), ("auto", "안녕하세요")]
)
def test_additional_scripts(client, lang, text):
    image = Image.new("RGB", (482, 142), "white")
    role = "ko" if lang == "auto" else "zh"
    ImageDraw.Draw(image).text((241, 71), text, font=font(role, 52), anchor="mm", fill="black")
    data = io.BytesIO()
    image.save(data, "PNG")
    page = {"source_lang": lang, "image_base64": base64.b64encode(data.getvalue()).decode()}
    (block,) = submit(client, page)
    assert block["text"] == text
    assert block["detected_lang"] == ("ko" if lang == "auto" else lang)


def test_normalization_and_script_heuristic():
    assert postprocess(" え…  ・.  ｶﾞ 1! ?") == "え．．．．．ガ１！？"
    assert [script(s) for s in ["Hello!", "明天", "안녕", "明日ね"]] == ["en", "zh-CN", "ko", "ja"]


@pytest.mark.e2e
def test_short_dialogue_and_sound_effects_on_dark_art(client):
    image = Image.new("RGB", (900, 810), "white")
    draw = ImageDraw.Draw(image)
    replies = ["誰？", "本当？", "待って", "はい"]
    effects = ["ガタン", "ドン！"]
    for i, text in enumerate(replies + effects):
        x, y = i % 2 * 450, i // 2 * 255
        for offset in range(444):
            shade = 22 + offset // 5
            draw.line((x + offset, y + 5, x + offset, y + 241), fill=(shade,) * 3)
        draw.text(
            (x + 219, y + 123), text, font=font("ja", 46), fill="white", stroke_width=1, anchor="mm"
        )
    data = io.BytesIO()
    image.save(data, "WEBP", quality=90)
    page = {"source_lang": "ja", "image_base64": base64.b64encode(data.getvalue()).decode()}
    all_blocks = submit(client, page, skip_sfx=False)
    assert sorted(b["text"] for b in all_blocks) == sorted(replies + effects)
    assert sorted(b["text"] for b in submit(client, page)) == sorted(replies)


@pytest.mark.e2e
@pytest.mark.parametrize(
    "lang,text", [("zh-CN", "明天见"), ("zh-TW", "臺灣"), ("ko", "안녕하세요")]
)
def test_upright_cjk_columns(client, lang, text):
    image = Image.new("RGB", (240, 420), "white")
    face = font("ko" if lang == "ko" else "zh", 48)
    for i, glyph in enumerate(text):
        ImageDraw.Draw(image).text((120, 80 + i * 54), glyph, anchor="mm", font=face, fill="black")
    data = io.BytesIO()
    image.save(data, "PNG")
    page = {"source_lang": lang, "image_base64": base64.b64encode(data.getvalue()).decode()}
    (block,) = submit(client, page)
    assert block["orientation"] == "vertical" and block["text"] == text


@pytest.mark.e2e
@pytest.mark.parametrize(
    "lang,role,lines",
    [
        ("ja", "ja", ["明日また会おう", "いいね", "出かけよう"]),
        ("zh-CN", "zh", ["明天再见", "图书馆", "我知道了"]),
        ("zh-TW", "zh", ["明天再見", "圖書館", "開門吧"]),
        ("ko", "ko", ["내일봐요", "도서관", "문을열어"]),
    ],
)
def test_auto_vertical_identifies_the_script_without_combining_boxes(client, lang, role, lines):
    image = Image.new("RGB", (640, 334), "#8894a2")
    draw = ImageDraw.Draw(image)
    face = font(role, 30)
    for index, line in enumerate(lines):
        x = 120 + index * 200
        draw.rectangle((x - 35, 5, x + 35, 298), fill="white", outline="black", width=3)
        for pos, char in enumerate(line):
            y = 151 + (pos - (len(line) - 1) / 2) * 35
            draw.text((x, round(y)), char, fill="black", anchor="mm", font=face)
    data = io.BytesIO()
    image.save(data, "WEBP", quality=88)
    blocks = submit(
        client, {"image_base64": base64.b64encode(data.getvalue()).decode(), "source_lang": "auto"}
    )
    blocks.sort(key=lambda b: b["box_2d"][1])
    assert [b["text"] for b in blocks] == lines
    assert [b["detected_lang"] for b in blocks] == [lang] * len(lines)
    assert all(b.get("label_box_2d") or b.get("bubble_box_2d") for b in blocks)
