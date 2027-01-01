"""Real ONNX detector and readers on entire pages, without supplied rectangles."""

import base64
import io
from dataclasses import dataclass

from PIL import ImageDraw

from app.config import Settings
from app.model_manager import ModelManager
from app.ocr.pipeline import Pipeline
from app.schemas import OCRRequest

from .samples import (
    BLACK,
    BLUE,
    CREAM,
    DARK,
    GREEN,
    MINT,
    NAVY,
    PINK,
    RED,
    SEED,
    SKY,
    WHITE,
    YELLOW,
    Sample,
    background,
)


@dataclass(frozen=True)
class Page:
    name: str
    items: tuple[Sample, ...]
    lang: str = "en"
    layout: str = "poster"
    patches: bool = True


def title(text, ink, bg, edge=None, width=0, *, face="bold", size=58):
    return Sample(0, text, ink, bg, face, size, edge, width)


def pages():
    yield Page("train", (title("THE LAST TRAIN", YELLOW, "#8050a4", NAVY, 4),))
    yield Page("river", (title("A BLUE RIVER", BLUE, CREAM),))
    yield Page(
        "four panels",
        (
            title("CLEAR SKY", "#186196", SKY),
            title("PLAIN TYPE", BLACK, WHITE),
            title("NIGHT SKY", WHITE, NAVY),
            title("OPEN ROAD", "#8c1718", MINT),
        ),
        layout="panels",
    )
    yield Page(
        "bookshop",
        (
            title("OPEN EVERY DAY", "#8c1718", "paper", size=51),
            title("NEAR THE RIVER", NAVY, "paper", size=51),
            title("THE BOOK SHOP", "#151615", "paper", size=51),
        ),
        layout="notice",
    )
    yield Page("stars", (title("LOOK AT THE STARS", NAVY, "sky", size=52),))
    for text, color, bg in [
        ("明日は晴れ", BLUE, CREAM),
        ("ありがとう", "#8c1718", WHITE),
        ("大丈夫です", NAVY, PINK),
    ]:
        yield Page(text, (Sample(0, text, color, bg, "ja", 54, vertical=True),), "ja", "balloon")
    yield Page("shout", (title("STOP!", RED, WHITE, size=78),), layout="balloon")
    yield Page("reply", (title("WAIT FOR ME", "#842a94", MINT),), layout="balloon")
    yield Page("reversed", (title("MIDNIGHT", WHITE, DARK),))
    yield Page("charcoal", (title("SILENT NIGHT", "#151615", WHITE, face="regular"),))
    yield Page("warm", (title("SUNRISE", "#ea6918", CREAM),))
    yield Page("cool", (title("GREEN HILL", GREEN, WHITE),))
    yield Page("black on gray", (title("READ THIS", BLACK, "#cdcdcd", WHITE, 3),))
    yield Page("white on gray", (title("DEEP SPACE", WHITE, DARK, BLACK, 3),))
    yield Page("red outline", (title("DANGER", WHITE, "#864063", RED, 4, size=72),))
    yield Page("dark outline", (title("BRIGHT STAR", YELLOW, "sky", BLACK, 3),))
    yield Page("white outline", (title("BLUE OCEAN", BLUE, "#75b4da", WHITE, 4),))
    yield Page("korean", (title("안녕하세요", NAVY, CREAM, face="ko_b"),), "ko", "balloon")
    yield Page("metadata", (title("NO PATCH", "#4a4a4a", CREAM),), patches=False)
    yield Page("shaded metadata", (title("HIGH TIDE", BLUE, "sky"),), patches=False)


def draw_page(page, index):
    w, h = 820, 880 if page.layout == "panels" else 540
    image = background(page.items[0].bg, (w, h), SEED + index)
    pen = ImageDraw.Draw(image)
    if page.layout == "balloon":
        pen.rectangle((0, 0, w, h), fill="#88849a")
        vertical = page.items[0].vertical
        dx, dy = (100, 229) if vertical else (318, 137)
        pen.ellipse(
            (w // 2 - dx, h // 2 - dy, w // 2 + dx, h // 2 + dy),
            outline=BLACK,
            fill=page.items[0].bg,
            width=7,
        )
    for row, item in enumerate(page.items):
        width, height = item.layout()
        y = h // 2
        if page.layout == "panels":
            top = row * (h // 4)
            pen.rectangle((0, top, w - 1, top + h // 4 - 1), fill=item.bg, outline=BLACK, width=6)
            y = top + h // 8
        elif page.layout == "notice":
            y += (row - 1) * 64
        assert width + 2 * item.width < w and height + 2 * item.width < h
        item.draw(image, ((w - width) // 2, y - height // 2), item.ink, item.outline)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def run(delta):
    settings = Settings(device_mode="cpu")
    reader = Pipeline(settings, ModelManager(settings).ensure())
    results = []
    for index, page in enumerate(pages()):
        request = OCRRequest(
            image_base64=draw_page(page, index),
            source_lang=page.lang,
            skip_sfx=False,
            include_bg_patch=page.patches,
        )
        response = reader.process(request)
        actual = response.blocks
        ok = len(page.items) == len(actual)
        checks = []
        for expected, block in zip(page.items, actual, strict=False):
            d = delta(expected.ink, block.ink_color)
            e = delta(expected.outline, block.outline_color)
            correct = (
                expected.text == block.text
                and block.detected_lang == page.lang
                and block.orientation == ("vertical" if expected.vertical else "horizontal")
                and d is not None
                and d <= 15
                and ((e is not None and e <= 15) if expected.outline else not block.outline_color)
                and bool(block.bg_patch_base64) == (page.patches and block.bg_type == "complex")
                and (page.layout != "notice" or block.print_ink is not None)
            )
            checks.append(
                {
                    "text": expected.text,
                    "ink": expected.ink,
                    "outline": expected.outline,
                    "fill_de": d,
                    "outline_de": e,
                    "returned_patch": bool(block.bg_patch_base64),
                    "passed": correct,
                }
            )
            ok &= correct
        results.append(
            {
                "name": page.name,
                "passed": ok,
                "checks": checks,
                "patches": page.patches,
                "actual": [b.model_dump(exclude={"bg_patch_base64"}) for b in actual],
            }
        )
        summary = " / ".join(
            f"{b.text} {b.ink_color} {b.outline_color or '-'}"
            + (" [printed]" if b.print_ink else f" [{b.bg_type}]")
            for b in actual
        )
        print(f"{'PASS' if ok else 'FAIL'}  {page.name:18} {summary}", flush=True)
    runs = {name: s.runs for name, s in reader.sessions.items() if s.runs}
    passed = sum(row["passed"] for row in results)
    blocks = sum(len(row["actual"]) for row in results)
    print(
        f"Pipeline.process  {passed}/{len(results)} pages  {blocks} blocks  {reader.device}  {runs}"
    )
    return {
        "device": reader.device,
        "model_runs": runs,
        "passed": passed,
        "count": len(results),
        "blocks": blocks,
        "pages": results,
    }
