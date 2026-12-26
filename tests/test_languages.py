"""Regression lines rendered in Chrome with 50px Arial on a 1000x152 white page.
Use actual shaped text for Arabic, Thai, combining marks and Turkish dotted I.
"""

import base64
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.model_manager import manifest
from app.ocr.detector import Box, Detection
from app.ocr.languages import LATIN, READERS
from app.ocr.merger import Bubble, merge_detections
from app.ocr.recognizer_ml import MultilingualRecognizer, script
from app.schemas import SUPPORTED_LANGUAGES, OCRRequest

CASES = [
    ("samples-es1", "es", "¿Dónde está la estación?"),
    ("samples-fr1", "fr", "C'est une belle journée"),
    ("samples-de0", "de", "Schöne Grüße aus Berlin"),
    ("samples-pt0", "pt", "Bom dia, coração!"),
    ("samples-it1", "it", "Dov'è la stazione?"),
    ("samples-tr0", "tr", "Günaydın dünya"),
    ("samples-tr1", "tr", "İyi akşamlar"),
    ("samples-vi1", "vi", "Cảm ơn bạn rất nhiều"),
    ("samples-ru1", "ru", "Привет, мир!"),
    ("samples-ar2", "ar", "الساعة 12:30 مساء"),
    ("samples-th0", "th", "สวัสดีครับ"),
    ("holdout-ar2", "ar", "أين محطة القطار؟"),
    ("holdout-tr2", "tr", "Çocuklar dışarı çıktı."),
]


def test_manifest_language_matrix():
    assert len(SUPPORTED_LANGUAGES) == len(set(SUPPORTED_LANGUAGES)) == 16
    assert set(SUPPORTED_LANGUAGES) == {"auto", "ja"} | LATIN | (set(READERS) - {"latin"})
    for precision in ("int8", "fp32"):
        assets = manifest(precision)
        assert set(READERS) | {"vi_dict"} <= assets.keys()
        assert len({a.name for a in assets.values()}) == len(assets)
    assert OCRRequest(image_base64="x", source_lang="zh").source_lang == "zh"


def test_external_dictionary_must_match_output_shape():
    fake = SimpleNamespace(
        engine=SimpleNamespace(get_modelmeta=lambda: SimpleNamespace(custom_metadata_map={})),
        outputs=[SimpleNamespace(shape=[None, None, 4])],
    )
    with pytest.raises(ValueError, match="CTC alphabet"):
        MultilingualRecognizer({"vi": fake}, vietnamese_chars=["ệ"])
    reader = MultilingualRecognizer({"vi": fake}, vietnamese_chars=["ệ", "ỳ"])
    assert reader.alphabets["vi"] == ["", "ệ", "ỳ", " "]


@pytest.mark.parametrize("lang", sorted(LATIN))
def test_manual_language_uses_shared_reader_without_forcing_english(lang):
    model = object.__new__(MultilingualRecognizer)
    seen = []

    def recognize(image, code):
        seen.append(code)
        return "TEST", 0.95

    model._line = recognize
    b = Box(2, 2, 96, 20)
    image = np.full((24, 100, 3), 255, np.uint8)
    assert model.recognize(image, Bubble(b, [Detection(b, 0.95)], "horizontal"), lang) == (
        "TEST",
        0.95,
    )
    assert seen == ["latin"]


def test_arabic_reading_order_and_manual_override():
    image = np.full((200, 400, 3), 255, np.uint8)
    raw = [Detection(Box(x, 30, x + 65, 56), 0.99) for x in (20, 106, 275)]
    right, left = merge_detections(raw, image, "ar")
    assert right.lines == [raw[2]]
    assert left.lines == [raw[1], raw[0]]
    assert merge_detections(raw, image, "ar", "ltr")[0].box == left.box


@pytest.mark.parametrize(
    "text,lang",
    [
        ("Hello world", "en"),
        ("¿Qué tal?", "es"),
        ("Straße", "de"),
        ("coração", "pt"),
        ("شكرا لك", "ar"),
        ("Как дела", "ru"),
        ("明天见", "zh-CN"),
        ("謝謝", "zh-TW"),
        ("Xin chào Việt Nam", "vi"),
        ("ภาษาไทย", "th"),
        ("Günaydın", "tr"),
    ],
)
def test_script_and_diacritics(text, lang):
    assert script(text) == lang


@pytest.mark.parametrize(
    "original, alternate, other, expected",
    [
        ("WA T", "WAIT", "WAIT", "WA T"),
        ("VISTOR!", "VISITOR!", "VISITOR!", "VISITOR!"),
        ("VISTOR!", "VISITOR!", "VISTOR!", "VISTOR!"),
        ("HOUSE", "HORSE", "HORSE", "HOUSE"),
        ("HELLO", "HELLO!", "HELLO!", "HELLO"),
        ("好久不啊", "好久不见啊", "", "好久不见啊"),
        ("现在就走", "今天就走", "", "现在就走"),
    ],
)
def test_tight_print_can_add_only_a_confirmed_character(original, alternate, other, expected):
    reader = object.__new__(MultilingualRecognizer)
    reader._line = lambda image, code: (other if code == "latin" else alternate, 0.996)
    crop = np.full((24, 180, 3), 251, np.uint8)
    assert reader._missing_letter(crop, original, 0.95)[0] == expected
    reader._line = lambda image, code: (alternate, 0.72)
    assert reader._missing_letter(crop, original, 0.95) == (original, 0.95)


def test_tiny_reply_needs_two_consistent_readings_before_replacing_punctuation():
    reader = object.__new__(MultilingualRecognizer)
    rgb = np.full((32, 84, 3), 254, np.uint8)
    rgb[6:24, 9:75:6] = 17
    answers = iter([("확인", 0.98), ("화인", 0.96)])
    reader._line = lambda image, code: next(answers)
    assert reader._check_dots(rgb) is None
    answers = iter([("확인", 0.98), ("확인", 0.96)])
    assert reader._check_dots(rgb) == ("확인", 0.96)
    assert reader._check_dots(np.full_like(rgb, 255)) is None


def test_perspective_sign_orders_rows_only_when_both_readers_agree():
    reader = object.__new__(MultilingualRecognizer)
    lines = [
        Detection(
            Box(13, y, 190, y + 56),
            0.985,
            ((18, y), (190, y + 31), (185, y + 56), (13, y + 25)),
        )
        for y in (50, 23)
    ]
    sign = Bubble(Box(13, 23, 190, 106), lines, "horizontal")
    rgb = np.full((158, 230, 3), 235, np.uint8)
    rgb[63:130] = 31
    reader._line = lambda image, code: ("大学病院" if image.mean() > 110 else "正面入口", 0.97)
    assert reader._angled_sign(rgb, sign) == ("大学病院正面入口", 0.97)
    reader._line = lambda image, code: ("東口駅" if code == "zh-CN" else "西口駅", 0.99)
    assert reader._angled_sign(rgb, sign) is None
    # An unrelated or blank lower row must not silently disappear as a shadow.
    reader._line = lambda image, code: ("入口前", 0.98) if image.mean() > 110 else ("", 0.0)
    assert reader._angled_sign(rgb, sign) is None


@pytest.mark.e2e
@pytest.mark.parametrize("fixture,lang,text", CASES)
def test_real_extra_languages(client, fixture, lang, text):
    png = Path(__file__).parent / "fixtures" / "languages" / f"{fixture}.png"
    image = base64.b64encode(png.read_bytes()).decode()
    for source in (lang, "auto"):
        response = client.post("/ocr", json={"source_lang": source, "image_base64": image})
        assert response.status_code == 200
        (block,) = response.json()["blocks"]
        assert block["detected_lang"] == lang
        assert block["text"] == text
        assert block["bg_type"] == "solid"
