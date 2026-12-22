"""Draw six original comic pages with local fonts and independent transcription targets."""

import json
import random
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

SAMPLES = Path(__file__).resolve().parent / "samples"
INK = "#17182e"
FONTS = {
    "ja": ["meiryo.ttc", "YuGothM.ttc", "NotoSansCJK-Regular.ttc"],
    "ruby": ["yumin.ttf", "YuGothM.ttc", "NotoSerifCJK-Regular.ttc"],
    "ko": ["malgunbd.ttf", "NotoSansCJK-Bold.ttc"],
    "zh": ["msyh.ttc", "NotoSansCJK-Regular.ttc"],
    "en": ["comicbd.ttf", "DejaVuSans-Bold.ttf"],
    "bold": ["arialbd.ttf", "DejaVuSans-Bold.ttf"],
    "sfx": ["impact.ttf", "DejaVuSans-Bold.ttf"],
}


@lru_cache
def font(role: str, size: int):
    for name in FONTS[role]:
        try:
            index = {"ko": 1, "zh": 2}.get(role, 0) if name.startswith("Noto") else 0
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    raise OSError(f"Install a local font from {FONTS[role]} for the {role} fixture")


def scene(w, h, seed, *, night=False, mono=False, planet=True):
    """Layered scenery, orbital rings and a basalt ridge behind the dialogue."""
    rng = random.Random(seed)
    colors = (
        ["#24225b", "#685697", "#ed96a4", "#ffc28f"]
        if night
        else ["#529dd4", "#8adee1", "#ffdfb5", "#ffa588"]
    )
    sky = Image.new("RGB", (1, 4))
    sky.putdata([tuple(bytes.fromhex(c[1:])) for c in colors])
    image = sky.resize((w, h), Image.Resampling.BILINEAR)
    d = ImageDraw.Draw(image)
    for _ in range(w * h // 7500):
        x, y, r = rng.randrange(w), rng.randrange(int(h * 0.72)), rng.choice([1, 1, 2, 3])
        d.ellipse((x - r, y - r, x + r, y + r), fill="#fffcde")
        if r == 3:
            d.line((x - 7, y, x + 7, y), fill="white", width=2)
            d.line((x, y - 9, x, y + 9), fill="white", width=2)
    if planet:
        r = min(w, h) // 5
        cx, cy = int(w * 0.48), int(h * 0.34)
        orbit = Image.new("RGBA", (r * 5, r * 3))
        pen = ImageDraw.Draw(orbit)
        x, y = orbit.width // 2, orbit.height // 2
        ring = (x - 2 * r, y - r // 3, x + 2 * r, y + r // 3)
        pen.ellipse(ring, outline="#ffe69e", width=8)
        pen.ellipse((x - r, y - r, x + r, y + r), fill="#f48474", outline=INK, width=4)
        pen.arc((x - r + 8, y - r + 8, x + r - 8, y + r - 8), 183, 330, fill="#ffda91", width=18)
        pen.arc((x - r + 10, y - r + 10, x + r - 10, y + r - 10), 20, 150, fill="#c64e73", width=25)
        pen.arc(ring, 0, 180, fill="#fff1b8", width=10)
        orbit = orbit.rotate(22, resample=Image.Resampling.BICUBIC)
        image.paste(orbit, (cx - x, cy - y), orbit)
    for depth, fill in enumerate(["#8e6386", "#544474", "#303055", INK]):
        points = [
            (i, int(h * (0.63 + depth * 0.10) + rng.uniform(-0.13, 0.09) * h))
            for i in range(-50, w + 100, 95)
        ]
        d.polygon([(0, h), *points, (w, h)], fill=fill)
        d.line(points, fill="#fba57c", width=3)
        for (x, y), (x2, y2) in pairwise(points):
            if y < y2:
                d.polygon([(x, y + 3), (x + 30, y2 + 60), (x2, y2)], fill="#211c48")
    if mono:
        image = ImageOps.autocontrast(ImageOps.grayscale(image)).convert("RGB")
        d = ImageDraw.Draw(image)
        for row in range(0, h, 8):
            for col in range(row % 16 // 2, w, 8):
                d.ellipse((col, row, col + 2, row + 2), fill="#494949")
    return image


def pilot(image, center, size, mono=False, mirror=False):
    """Original inked cat pilot with a glass visor and a striped pressure suit."""
    layer = Image.new("RGBA", (640, 690))
    d = ImageDraw.Draw(layer)
    cream, orange, shadow = "#fff1d7", "#ff915d", "#b45968"
    d.ellipse((65, 477, 575, 1000), fill=cream, outline=INK, width=14)
    d.polygon([(99, 627), (204, 550), (264, 690), (65, 690)], fill="#4e9db0")
    d.line((325, 565, 325, 690), fill=INK, width=14)
    d.rounded_rectangle((365, 605, 510, 665), radius=20, fill=orange, outline=INK, width=10)
    for x in (407, 465):
        d.ellipse((x - 11, 624, x + 11, 646), fill=cream)
    d.rounded_rectangle((120, 460, 524, 575), radius=50, fill=shadow, outline=INK, width=14)
    d.ellipse((45, 8, 595, 556), fill=cream, outline=INK, width=14)
    d.ellipse((85, 48, 555, 518), fill="#32516f", outline=INK, width=12)
    d.arc((104, 67, 536, 500), 220, 300, fill="#9ce0db", width=19)
    for x in (15, 530):
        d.rounded_rectangle((x, 222, x + 95, 370), radius=41, fill=orange, outline=INK, width=13)
        d.line((x + 25, 266, x + 25, 314), fill=cream, width=9)
    for x, side in ((170, 1), (437, -1)):
        d.polygon([(x, 144), (x - 15 * side, 323), (x + 142 * side, 254)], fill=INK)
        d.polygon([(x + 12 * side, 172), (x, 295), (x + 115 * side, 254)], fill=orange)
        d.polygon([(x + 25 * side, 202), (x + 19 * side, 273), (x + 78 * side, 253)], fill=shadow)
    d.ellipse((126, 210, 490, 504), fill=orange, outline=INK, width=11)
    d.ellipse((172, 330, 446, 489), fill=cream)
    for x in (251, 297, 342):
        d.polygon([(x - 14, 225), (x + 14, 225), (x, 269)], fill=shadow)
    for x in (216, 373):
        d.ellipse((x - 23, 306, x + 23, 373), fill=INK)
        d.ellipse((x - 15, 314, x - 1, 333), fill="white")
        d.ellipse((x - 28, 381, x + 27, 394), fill="#ffc3a3")
    d.polygon([(276, 372), (311, 372), (294, 389)], fill=INK)
    for x in (275, 314):
        d.arc((x - 20, 365, x + 20, 407), 0, 180, fill=INK, width=7)
    for k in (-1, 1):
        for j in (-1, 1):
            d.line((302 + k * 130, 402 + 5 * j, 302 + k * 189, 403 + 19 * j), fill=INK, width=6)
    d.arc((97, 60, 543, 506), 302, 348, fill="white", width=20)
    d.arc((109, 72, 531, 494), 124, 154, fill="white", width=12)
    if mirror:
        layer = ImageOps.mirror(layer)
    if mono:
        alpha = layer.getchannel("A")
        layer = ImageOps.grayscale(layer).convert("RGBA")
        layer.putalpha(alpha)
    layer = layer.resize((size, round(size * 690 / 640)), Image.Resampling.LANCZOS)
    image.paste(layer, (center - size // 2, image.height - layer.height), layer)


def balloon(image, rect, tail, color="white", ink=INK):
    x1, _, x2, y2 = rect
    cx = (x1 + x2) // 2
    d = ImageDraw.Draw(image)
    points = [(cx - 28, y2 - 22), tail, (cx + 24, y2 - 24)]
    d.polygon(points, fill=color)
    d.line(points, fill=ink, width=6)
    d.ellipse(rect, fill=color, outline=ink, width=5)
    d.polygon(
        [(cx - 26, y2 - 23), (cx + 22, y2 - 24), ((cx + tail[0]) // 2, (y2 - 22 + tail[1]) // 2)],
        fill=color,
    )


def horizontal(image, center, lines, role, size, *, color=INK, spacing=1.36):
    d = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        y = round(center[1] + (i - (len(lines) - 1) / 2) * size * spacing)
        d.text((center[0], y), line, fill=color, font=font(role, size), anchor="mm")


def vertical(image, center, columns, size=40, ruby=None):
    d = ImageDraw.Draw(image)
    for i, text in enumerate(columns):
        x = round(center[0] + ((len(columns) - 1) / 2 - i) * size * 1.56)
        for j, c in enumerate(text):
            y = round(center[1] + (j - (len(text) - 1) / 2) * size * 1.10)
            d.text((x, y), c, fill="black", font=font("ja", size), anchor="mm")
            if i == 0 and ruby and j in ruby:
                for k, r in enumerate(ruby[j]):
                    dy = (k - (len(ruby[j]) - 1) / 2) * size * 0.44
                    d.text(
                        (x + size * 0.76, y + dy),
                        r,
                        fill="black",
                        font=font("ruby", round(size * 0.43)),
                        anchor="mm",
                    )


def panel(page, image, xy):
    x, y = xy
    page.paste(image, xy)
    ImageDraw.Draw(page).rectangle(
        (x, y, x + image.width - 1, y + image.height - 1), outline="black", width=6
    )


def generate(directory: Path = SAMPLES):
    directory.mkdir(exist_ok=True, parents=True)
    samples = []

    def save(name, image, lang, targets):
        image.save(directory / f"{name}.png")
        samples.append(
            {
                "name": name,
                "source_lang": lang,
                "size": image.size,
                "targets": [{"text": t, "lang": code, "center": pt} for t, code, pt in targets],
            }
        )

    page = Image.new("RGB", (900, 1200), "white")
    top = scene(852, 590, 10, mono=True)
    pilot(top, 393, 357, True)
    balloon(top, (566, 24, 817, 443), (500, 472), ink="black")
    vertical(top, (687, 233), ["明日は", "晴れるかな"], 44, {0: "あし", 1: "た"})
    balloon(top, (28, 42, 240, 395), (278, 429), ink="black")
    vertical(top, (134, 215), ["もちろん"], 44)
    panel(page, top, (24, 24))
    bottom = scene(852, 540, 15, mono=True, planet=False)
    pilot(bottom, 253, 560, True, True)
    balloon(bottom, (522, 35, 808, 448), (458, 426), ink="black")
    vertical(bottom, (665, 235), ["一緒に", "行こう"], 50)
    panel(page, bottom, (24, 635))
    save(
        "01_moonrise",
        page,
        "ja",
        [
            ("明日は晴れるかな", "ja", (711, 257)),
            ("もちろん", "ja", (158, 239)),
            ("一緒に行こう", "ja", (689, 870)),
        ],
    )

    page = scene(900, 930, 11)
    pilot(page, 478, 575)
    balloon(page, (22, 47, 461, 297), (349, 387), "#ffefbd")
    horizontal(page, (242, 171), ["오늘은", "좋은 날이야"], "ko", 43)
    balloon(page, (485, 106, 875, 341), (589, 412), "#d9f6fc")
    horizontal(page, (680, 218), ["정말이야?"], "ko", 44)
    save(
        "02_daybreak",
        page,
        "ko",
        [("오늘은 좋은 날이야", "ko", (242, 171)), ("정말이야?", "ko", (680, 218))],
    )

    page = scene(960, 800, 30, night=True, planet=False)
    pilot(page, 315, 505, mirror=True)
    d = ImageDraw.Draw(page)
    for i in range(5):
        x = 128 + i * 189
        d.polygon([(x + 300, 0), (x + 372, 0), (x - 55, 470)], fill="#8669a3")
    horizontal(page, (480, 138), ["LOOK OUT!"], "bold", 66, color="#ffffff")
    # A short impact sound sits directly on the illustrated sky.
    horizontal(page, (730, 426), ["BAM"], "sfx", 102, color="#271638")
    save("03_impact", page, "en", [("LOOK OUT!", "en", (480, 138)), ("BAM", "en", (730, 426))])

    page = Image.new("RGB", (800, 3600), "#fff7ed")
    for i, start in enumerate((28, 1138, 2290)):
        cut = scene(744, (950, 985, 1275)[i], 42 + i, night=i != 0)
        pilot(cut, (477, 258, 478)[i], (485, 481, 526)[i], mirror=i == 1)
        panel(page, cut, (28, start))
    balloon(page, (56, 110, 453, 329), (418, 431))
    horizontal(page, (254, 220), ["출발하자!"], "ko", 46)
    balloon(page, (258, 1196, 732, 1552), (309, 1665))
    horizontal(page, (495, 1379), ["별이 정말", "아름답다"], "ko", 50)
    balloon(page, (56, 2481, 468, 2723), (433, 2857))
    horizontal(page, (262, 2613), ["도착했어!"], "ko", 47)
    balloon(page, (48, 3084, 358, 3304), (368, 3350), "#fff3ce")
    horizontal(page, (203, 3194), ["안녕!"], "ko", 44)
    save(
        "04_orbit",
        page,
        "ko",
        [
            ("출발하자!", "ko", (254, 220)),
            ("별이 정말 아름답다", "ko", (495, 1379)),
            ("도착했어!", "ko", (262, 2613)),
            ("안녕!", "ko", (203, 3194)),
        ],
    )

    page = Image.new("RGB", (1000, 1160), "#fff9e8")
    for i, pos in enumerate([24, 512]):
        cut = scene(462, 560, 8 + i, night=i == 1)
        pilot(cut, 264 if not i else 188, 319, mirror=i == 1)
        balloon(cut, (17, 18, 445, 216), (194, 287))
        horizontal(cut, (231, 114), [["CAN YOU", "SEE IT?"], ["THE MOON!"]][i], "en", 37)
        panel(page, cut, (pos, 24))
    cut = scene(950, 525, 24, night=True)
    pilot(cut, 724, 463)
    balloon(cut, (35, 47, 485, 303), (528, 330))
    horizontal(cut, (260, 172), ["WE MADE", "IT HOME!"], "en", 46)
    panel(page, cut, (24, 609))
    save(
        "05_home",
        page,
        "en",
        [
            ("CAN YOU SEE IT?", "en", (255, 138)),
            ("THE MOON!", "en", (743, 138)),
            ("WE MADE IT HOME!", "en", (284, 781)),
        ],
    )

    page = scene(960, 1100, 29, night=True)
    pilot(page, 473, 474)
    balloon(page, (40, 73, 450, 288), (327, 371))
    horizontal(page, (245, 177), ["GOOD NIGHT"], "bold", 40)
    balloon(page, (646, 22, 902, 411), (582, 520))
    vertical(page, (774, 211), ["おやすみ"], 49)
    balloon(page, (60, 432, 418, 608), (357, 689), "#ffe5c5")
    horizontal(page, (239, 520), ["明天见"], "zh", 52)
    balloon(page, (556, 455, 914, 635), (666, 712), "#e0f7fc")
    horizontal(page, (735, 545), ["またね"], "ja", 52)
    save(
        "06_goodnight",
        page,
        "auto",
        [
            ("GOOD NIGHT", "en", (245, 177)),
            ("おやすみ", "ja", (774, 211)),
            ("明天见", "zh-CN", (239, 520)),
            ("またね", "ja", (735, 545)),
        ],
    )

    (directory / "ground_truth.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return samples


if __name__ == "__main__":
    for sample in generate():
        print(sample["name"], *sample["size"], sample["source_lang"])
