"""Fixed, native-resolution typography fixtures. No font downloads or reference masks."""

import io
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.ocr.detector import Box

SEED = 71823
CATEGORIES = ("Solid", "Keylines", "Artwork", "Small", "Lossy", "Balloons", "Emphasis", "Subtle")
FONTS = {
    "regular": ("arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
    "bold": ("arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "black": ("ariblk.ttf", "DejaVuSans-Bold.ttf"),
    "light": ("segoeuil.ttf", "DejaVuSans-ExtraLight.ttf", "DejaVuSans.ttf"),
    "humanist": ("segoeui.ttf", "DejaVuSans.ttf"),
    "serif": ("georgia.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"),
    "mono": ("consola.ttf", "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"),
    "ko": ("malgun.ttf", "AppleGothic.ttf", "NanumGothic.ttf", "NotoSansCJK-Regular.ttc"),
    "ko_b": (
        "malgunbd.ttf",
        "NanumGothicBold.ttf",
        "NotoSansCJK-Bold.ttc",
        "NotoSansCJK-Regular.ttc",
        "AppleGothic.ttf",
    ),
    "ja": ("meiryo.ttc", "Hiragino Sans.ttc", "NotoSansCJK-Regular.ttc"),
    "yu": (
        "YuGothR.ttc",
        "msgothic.ttc",
        "NotoSerifCJK-Regular.ttc",
        "NotoSansCJK-Regular.ttc",
        "Hiragino Sans.ttc",
    ),
    "gothic": ("msgothic.ttc", "YuGothM.ttc", "NotoSansCJK-Regular.ttc", "Hiragino Sans.ttc"),
}


@lru_cache(maxsize=96)
def font(face, size):
    for name in FONTS[face]:
        try:
            index = 1 if face.startswith("ko") and name.startswith("NotoSansCJK") else 0
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    raise OSError(f"Missing system font for {face}. Install one of {FONTS[face]}")


@dataclass(frozen=True)
class Sample:
    category: int
    text: str
    ink: str
    bg: str
    face: str
    size: int
    outline: str | None = None
    width: int = 0
    vertical: bool = False
    highlight: str | None = None
    codec: str | None = None
    quality: int = 0

    def layout(self):
        f = font(self.face, self.size)
        if self.vertical:
            return self.size, round(self.size * 1.12) * len(self.text)
        l, t, r, b = f.getbbox(self.text)
        return r - l, b - t

    def draw(self, image, xy, ink, outline, highlight=None):
        f = font(self.face, self.size)
        params = {
            "font": f,
            "fill": ink,
            "stroke_width": (self.width or 2) if outline else 0,
            "stroke_fill": outline,
        }
        x, y = xy
        pen = ImageDraw.Draw(image)
        if self.vertical:
            for ch in self.text:
                l, t, r, b = f.getbbox(ch)
                pen.text((x + (self.size - r - l) // 2, y + (self.size - b - t) // 2), ch, **params)
                y += round(self.size * 1.12)
        else:
            l, t, _, _ = f.getbbox(self.text)
            if highlight:
                prefix, suffix = self.text.rsplit(" ", 1)
                pen.text((x - l, y - t), prefix, **params)
                pen.text((x - l + f.getlength(prefix + " "), y - t), suffix, font=f, fill=highlight)
            else:
                pen.text((x - l, y - t), self.text, **params)


WHITE, BLACK, CREAM, NAVY = "#ffffff", "#000000", "#fff2d4", "#10275e"
MINT, SKY, PINK, DARK = "#d9f5e7", "#ceebfc", "#ffe2e9", "#242424"
RED, BLUE, YELLOW, GREEN = "#e21921", "#1843c5", "#ffdf38", "#149455"
INKS = [
    BLACK,
    "#151615",
    WHITE,
    "#aa1237",
    RED,
    "#ed7012",
    "#e79805",
    "#697921",
    "#287816",
    GREEN,
    "#008780",
    "#04d8fa",
    "#379cdb",
    BLUE,
    NAVY,
    "#4634ae",
    "#8028b9",
    "#c01680",
    "#ed467d",
    "#834420",
    "#4a4a4a",
    "#8c1718",
]
PAIRS = [
    (YELLOW, NAVY),
    (YELLOW, BLACK),
    (WHITE, BLACK),
    (WHITE, RED),
    (WHITE, BLUE),
    (WHITE, "#ef4185"),
    (WHITE, "#167947"),
    (BLACK, WHITE),
    (RED, WHITE),
    (BLUE, WHITE),
    ("#ff73b9", "#541577"),
    ("#23edff", NAVY),
    (GREEN, BLACK),
    ("#ff9214", "#753911"),
    ("#ffbc12", "#a30631"),
]
TEXT = [
    ("On my way", "regular"),
    ("기다려", "ko_b"),
    ("明日の空", "ja"),
    ("STAY HERE", "black"),
    ("ほしの海", "yu"),
    ("River 23", "mono"),
    ("안녕하세요", "ko"),
    ("出発時間", "gothic"),
    ("Listen!", "serif"),
    ("Follow me", "humanist"),
]


def samples():
    for i in range(40):
        s, face = TEXT[i % len(TEXT)]
        ink = INKS[i % len(INKS)]
        bg = [WHITE, CREAM, PINK, MINT, SKY, "#fff398"][i % 6]
        if ink in (WHITE, "#04d8fa", "#e79805", "#379cdb") or i in (5, 18, 31):
            bg = [NAVY, DARK, BLACK][i % 3]
        yield Sample(
            1,
            s,
            ink,
            bg,
            face,
            [25, 37, 48, 31][i // 10],
            vertical=face in ("ja", "yu", "ko") and i % 4 < 2,
        )

    for i in range(40):
        ink, edge = PAIRS[i % len(PAIRS)]
        width = [2, 5, 10][(i + i // 15) % 3]
        face, size = [("bold", 46), ("regular", 34), ("black", 55), ("serif", 42)][i % 4]
        if i in (1, 18, 29, 32):
            face, size, width = "regular", 23, 4
        if i in (7, 23, 36):
            width = 1
        text = ["THE LAST TRAIN", "Echo", "BOOM", "Rise!", "Flash"][i % 5]
        bg = ["#8050a4", MINT, "#42668a", "#302448", "#c98a91", "#948657", "#5b9da3"][i % 7]
        yield Sample(2, text, ink, bg, face, size, edge, width)

    for i, kind in enumerate(("sky", "paper", "screen", "brick", "halftone", "stripes", "split")):
        for j, (ink, edge) in enumerate(
            [(NAVY, None), ("#8c1718", None), (WHITE, BLACK), (YELLOW, NAVY), (BLUE, WHITE)]
        ):
            s, face = [
                ("By the sea", "serif"),
                ("봄이 왔다", "ko_b"),
                ("LOOK UP", "bold"),
                ("Market", "black"),
                ("静かな朝", "ja"),
            ][j]
            yield Sample(
                3,
                s,
                ink,
                kind,
                face,
                31 + (i * 7 + j * 3) % 15,
                edge,
                (2 + (i + j) % 4) if edge else 0,
            )

    for i in range(25):
        face = ["regular", "mono", "humanist", "light", "serif"][i % 5]
        ink, bg = [
            (BLACK, WHITE),
            ("#8c1718", CREAM),
            (WHITE, DARK),
            (BLUE, SKY),
            (GREEN, WHITE),
            ("#151615", MINT),
            (RED, PINK),
            (YELLOW, NAVY),
        ][i % 8]
        yield Sample(
            4,
            ["Small type", "Wait for me", "Note 123"][i % 3],
            ink,
            bg,
            face,
            (12, 14, 16, 18)[i % 4],
        )

    codecs = [("JPEG", 65), ("JPEG", 75), ("JPEG", 85), ("WEBP", 75), ("WEBP", 85)]
    for i, (codec, quality) in enumerate(codecs):
        for j, (ink, bg, edge) in enumerate(
            [
                (RED, WHITE, None),
                (BLUE, CREAM, None),
                (YELLOW, NAVY, None),
                ((GREEN, BLACK, WHITE)[i % 3], DARK if i == 2 else WHITE, None),
                (WHITE, "#786190", [RED, BLUE, BLACK, NAVY, GREEN][i]),
            ]
        ):
            size = [16, 22, 37, 46, 28][(i + 2 * j) % 5]
            face = "bold" if j == 4 or size > 25 else "regular"
            yield Sample(
                5,
                ["RED LINE", "Blue Bay", "SUN", "Day 8", "BANG!"][j],
                ink,
                bg,
                face,
                size,
                edge,
                3 if edge else 0,
                codec=codec,
                quality=quality,
            )

    for i in range(15):
        ink, bg = [(BLACK, WHITE), (RED, WHITE), (BLUE, CREAM), (WHITE, DARK), (NAVY, MINT)][i % 5]
        text, face = [("Stop!", "bold"), ("何ですか", "ja"), ("잠깐만", "ko_b")][i // 5]
        yield Sample(6, text, ink, bg, face, 32 + i % 4 * 4, vertical=face == "ja")

    for i in range(10):
        ink = [BLACK, NAVY, "#8c1718", GREEN, WHITE][i % 5]
        yield Sample(
            7,
            ["Keep going GO", "This way UP"][i // 5],
            ink,
            DARK if ink == WHITE else WHITE,
            ("bold", "regular", "serif")[i % 3],
            28 + i * 2,
            highlight=YELLOW if ink == WHITE else RED,
        )

    for i, (ink, edge, bg) in enumerate(
        [
            (BLACK, WHITE, "#cdcdcd"),
            (WHITE, BLACK, DARK),
            (BLUE, WHITE, "sky"),
            (BLACK, WHITE, "#cdcdcd"),
            (WHITE, BLACK, DARK),
        ]
    ):
        for outlined in (True, False):
            yield Sample(
                8,
                "OPEN ROAD",
                ink,
                bg,
                "bold" if i < 3 else "regular",
                33 + i * 3,
                edge if outlined else None,
                [2, 2, 3, 5, 1][i] if outlined else 0,
            )


def background(kind, size, seed):
    if kind.startswith("#"):
        return Image.new("RGB", size, kind)
    w, h = size
    y, x = np.indices((h, w))
    rng = np.random.default_rng(seed)
    if kind == "sky":
        data = [76, 150, 218] + (y / h)[..., None] * [147, 88, 32]
    elif kind == "paper":
        light = 65 * (x / w - 0.5) + rng.normal(0, 3.5, x.shape)
        data = [210, 191, 150] + light[..., None]
    elif kind == "brick":
        mortar = (y % 19 < 2) | ((x + 23 * (y // 19)) % 46 < 2)
        data = np.where(mortar[..., None], [231, 212, 194], [183, 115, 89])
        data = data + rng.normal(0, 4, x.shape)[..., None]
    elif kind == "screen":
        data = np.where(
            (((x % 6 - 3) ** 2 + (y % 6 - 3) ** 2) <= 2)[..., None],
            [136, 142, 152],
            [229, 235, 241],
        )
    elif kind == "halftone":
        radius = (x % 10 - 5) ** 2 + (y % 10 - 5) ** 2
        data = np.where((radius < 12)[..., None], [158, 126, 178], [238, 223, 198])
    elif kind == "stripes":
        data = np.where(((x + y) % 11 < 4)[..., None], [92, 165, 152], [206, 233, 182])
    elif kind == "split":
        data = np.where((x < w // 2)[..., None], [253, 230, 182], [47, 63, 88])
    else:
        raise ValueError(kind)
    return Image.fromarray(data.clip(0, 255).astype(np.uint8))


def render(sample, index):
    """Return the flattened source and a line rectangle, never a clean reference image."""
    width, height = sample.layout()
    margin = 34 + sample.width
    size = width + 2 * margin, height + 2 * margin
    image = background(sample.bg, size, SEED + index)
    line = Box(margin, margin, margin + width, margin + height)
    if sample.category == 6:
        pen = ImageDraw.Draw(image)
        pen.rectangle((0, 0, size[0], size[1]), fill="#84758c")
        rim = 4 + index % 4
        pen.line((0, margin - 6, size[0], margin - 6), fill=BLACK, width=rim)
        pen.line((margin - 6, 0, margin - 6, size[1]), fill=BLACK, width=rim)
        x, y = round(width * 0.19) + rim, round(height * 0.19) + rim
        pen.ellipse(
            (line.x1 - x, line.y1 - y, line.x2 + x, line.y2 + y),
            fill=sample.bg,
            outline=BLACK,
            width=rim,
        )
    sample.draw(image, line[:2], sample.ink, sample.outline, sample.highlight)
    if sample.codec:
        stream = io.BytesIO()
        image.save(stream, format=sample.codec, quality=sample.quality, subsampling=2)
        image = Image.open(stream).convert("RGB")
    # The synthetic detector gives only approximate line geometry (including keylines).
    detected = line.pad(sample.width + 1, *size)
    return np.asarray(image), detected, line[:2]
