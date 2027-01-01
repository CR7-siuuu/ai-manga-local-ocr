"""Run with .venv/Scripts/python -m benchmarks.text_color.evaluate [--e2e].

The block test supplies line rectangles, as in the unmerged pipeline. Only the
flattened pixels reach classify/restore/sample. The page test also runs detection
and recognition, with normal grouping and the full set of adaptive erasers.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from app.ocr import bg_blender
from app.ocr.detector import Detection

from .samples import CATEGORIES, SEED, font, render, samples

OUTPUT = Path(__file__).resolve().parent

# Fixed independently of the scores to show different scripts, stroke
# widths, compression settings and paired subtle/unstyled examples.
EXAMPLES = (
    (3, 5, 12, 21, 40),
    (41, 48, 52, 59, 70),
    (81, 89, 98, 107, 115),
    (116, 119, 123, 134, 140),
    (141, 148, 154, 157, 165),
    (167, 169, 173, 176, 180),
    (181, 182, 184, 188, 190),
    (191, 192, 193, 194, 195),
)


@lru_cache(maxsize=1024)
def lab(color):
    """sRGB to CIE Lab with the D65 reference white, in physical Lab units."""
    srgb = np.array(list(bytes.fromhex(color[1:])), float) / 255
    rgb = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    xyz = (
        np.array(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ]
        )
        @ rgb
    )
    t = xyz / [0.95047, 1, 1.08883]
    x, y, z = np.where(t > (6 / 29) ** 3, np.cbrt(t), t * (29 / 6) ** 2 / 3 + 4 / 29)
    return np.array([116 * y - 16, 500 * (x - y), 200 * (y - z)])


def delta(expected, measured):
    if not expected or not measured:
        return None
    return round(float(np.linalg.norm(lab(expected) - lab(measured))), 4)


def predict(rgb, line):
    h, w = rgb.shape[:2]
    box = line.pad(max(5, min(10, min(line.w, line.h) // 10)), w, h)
    bg = bg_blender.classify(rgb, box)
    if bg.kind == "complex":
        clean, _ = bg_blender.restore_pixels(rgb, box)
    else:
        clean = bg.color
    lines = [Detection(line, 1.0)]
    start = perf_counter()
    style = bg_blender.sample_style(rgb, box, lines, clean)
    elapsed = round((perf_counter() - start) * 1000, 4)
    if bg.kind == "solid":
        clean = np.full_like(box.crop(rgb), list(bytes.fromhex(bg.color[1:])))
    return style, box, clean, bg, elapsed


def evaluate():
    rows, previews = [], []
    # Exclude OpenCV's process-wide Lab lookup-table initialization from block timing.
    cv2.cvtColor(np.zeros((1, 1, 3), np.uint8), cv2.COLOR_RGB2LAB)
    for index, sample in enumerate(samples()):
        source, line, xy = render(sample, index)
        style, box, clean, bg, elapsed = predict(source, line)
        ink, edge = style
        de = delta(sample.ink, ink)
        outline_de = delta(sample.outline, edge)
        to_outline = delta(sample.outline, ink)
        flip = to_outline is not None and to_outline < de and to_outline <= 15
        row = dict(
            id=index + 1,
            **asdict(sample),
            rgb_sha256=hashlib.sha256(source).hexdigest(),
            font=font(sample.face, sample.size).getname(),
            bg_type=bg.kind,
            bg_color=bg.color,
            ink_color=ink,
            outline_color=edge,
            fill_de=de,
            outline_de=outline_de,
            flip=flip,
            extraction_ms=elapsed,
        )
        rows.append(row)
        # Reuse the original geometry to compare colours alone, with no reference
        # background or highlight colour supplied to the prediction renderer.
        preview = Image.fromarray(clean.copy())
        if ink:
            sample.draw(preview, (xy[0] - box.x1, xy[1] - box.y1), ink, edge)
        previews.append((Image.fromarray(box.crop(source)), preview))
    return rows, previews


def percentile(values, q):
    return round(float(np.percentile(values, q)), 4) if values else None


def metrics(rows):
    fills = [r["fill_de"] for r in rows if r["fill_de"] is not None]
    edges = [r["outline_de"] for r in rows if r["outline_de"] is not None]
    expected = sum(bool(r["outline"]) for r in rows)
    detected = sum(bool(r["outline_color"]) for r in rows)
    tp = len(edges)
    times = [r["extraction_ms"] for r in rows]
    passed = sum(d <= 15 for d in fills)
    return {
        "count": len(rows),
        "fill_median_de76": percentile(fills, 50),
        "fill_p90_de76": percentile(fills, 90),
        "fill_max_de76": max(fills, default=None),
        "fill_pass_count": passed,
        "fill_pass_rate": passed / len(rows),
        "missing_fill": len(rows) - len(fills),
        "outline_tp": tp,
        "outline_fp": detected - tp,
        "outline_fn": expected - tp,
        "outline_precision": tp / detected if detected else None,
        "outline_recall": tp / expected if expected else None,
        "outline_f1": 2 * tp / (expected + detected) if expected + detected else None,
        "outline_median_de76": percentile(edges, 50),
        "outline_max_de76": max(edges, default=None),
        "flips": sum(r["flip"] for r in rows),
        "catastrophic": sum(r["flip"] or r["fill_de"] is None or r["fill_de"] > 40 for r in rows),
        "extraction_median_ms": percentile(times, 50),
        "extraction_p90_ms": percentile(times, 90),
        "paths": dict(Counter(row["bg_type"] for row in rows)),
    }


def print_table(table):
    def fmt(value, percent=False):
        if value is None:
            return "  -- "
        return f"{value:6.1%}" if percent else f"{value:6.2f}"

    print(
        "CIE ΔE76  |              Fill             |          Outline           | Errors | Time (ms)"
    )
    print(
        "Set       n   med    p90    ≤15     max    Prec   Rec     F1    med    flip cat   med    p90"
    )
    for name, m in table.items():
        print(
            f"{name:8} {m['count']:3} "
            + " ".join(
                fmt(m[k], k == "fill_pass_rate")
                for k in ("fill_median_de76", "fill_p90_de76", "fill_pass_rate", "fill_max_de76")
            )
            + "  "
            + " ".join(
                fmt(m[k], True) for k in ("outline_precision", "outline_recall", "outline_f1")
            )
            + f" {fmt(m['outline_median_de76']):>6} {m['flips']:4} {m['catastrophic']:3}"
            + f" {fmt(m['extraction_median_ms'])} {fmt(m['extraction_p90_ms'])}"
        )


def severity(row):
    miss = bool(row["outline"]) != bool(row["outline_color"])
    return (
        row["flip"],
        row["fill_de"] is None,
        miss,
        max(row["fill_de"] or 0, row["outline_de"] or 0),
        row["fill_de"] or 0,
    )


def sheet(path, title, selection, previews):
    width, height, gutter, header = 792, 108, 12, 90
    sheet = Image.new(
        "RGB", (width * 2 + gutter * 3, header + height * (len(selection) // 2) + gutter), "#e4e9ef"
    )
    pen = ImageDraw.Draw(sheet)
    pen.rectangle((0, 0, sheet.width, 54), "#142b40")
    pen.text((24, 12), title, fill="white", font=font("bold", 24))
    pen.text(
        (sheet.width - 24, 26),
        "Ink / outline     •     CIE ΔE76     •     Fill pass ≤ 15",
        fill="#c3deec",
        anchor="rm",
        font=font("humanist", 17),
    )
    for x in [gutter, width + 2 * gutter]:
        for dx, label in [(10, "SOURCE"), (280, "PREDICTION ON REPAIR"), (551, "INK / OUTLINE")]:
            pen.text((x + dx, 64), label, font=font("bold", 13), fill="#3f566a")
    for j, row in enumerate(selection):
        x = gutter + (j % 2) * (width + gutter)
        y = header + (j // 2) * height
        failed = (
            row["fill_de"] is None
            or row["fill_de"] > 15
            or row["flip"]
            or bool(row["outline"]) != bool(row["outline_color"])
        )
        color = "#a73e25" if failed else "#136553"
        pen.rectangle((x, y, x + width, y + height - 5), "white")
        pen.rectangle((x, y, x + 3, y + height - 5), color)
        for k, src in enumerate(previews[row["id"] - 1]):
            fitted = ImageOps.contain(src, (256, 92), Image.Resampling.LANCZOS)
            sheet.paste(
                fitted, (x + 140 + 270 * k - fitted.width // 2, y + 51 - fitted.height // 2)
            )
        x += 550
        name = CATEGORIES[row["category"] - 1]
        flags = f"{row['size']}px"
        if row["codec"]:
            flags += f"  {row['codec']} {row['quality']}"
        elif row["width"]:
            flags += f"  +{row['width']}px"
        pen.text(
            (x, y + 7), f"{row['id']:03}   {name}   {flags}", font=font("bold", 15), fill="#22384e"
        )
        for dy, label, ink, edge in [
            (29, "GT", row["ink"], row["outline"]),
            (50, "PR", row["ink_color"], row["outline_color"]),
        ]:
            pen.text(
                (x, y + dy),
                f"{label}  {ink or '—':7} / {edge or '—'}",
                font=font("mono", 16),
                fill="#314457",
            )

        def error(value):
            return "—" if value is None else f"{value:.1f}"

        pen.text(
            (x, y + 74),
            f"ΔE    {error(row['fill_de'])}  /  {error(row['outline_de'])}",
            font=font("bold", 15),
            fill=color,
        )
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2e", action="store_true", help="Run the real CPU ONNX pipeline")
    args = parser.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    rows, previews = evaluate()
    overall = metrics(rows)
    categories = {}
    for i, name in enumerate(CATEGORIES, 1):
        group = [r for r in rows if r["category"] == i]
        categories[name] = metrics(group)
    diverse = [rows[j - 1] for group in EXAMPLES for j in group]
    unique = len({r["rgb_sha256"] for r in rows})
    print_table({**categories, "Overall": overall})
    print(f"Distinct RGB inputs {unique}/{len(rows)}    Background paths {overall['paths']}")
    print(
        f"Outline TP {overall['outline_tp']}   FP {overall['outline_fp']}   FN {overall['outline_fn']}"
    )
    worst = sorted(rows, key=severity, reverse=True)[:20]
    sheet(
        OUTPUT / "contact_sheet_samples.png",
        "Text colour     /     Five from each set",
        diverse,
        previews,
    )
    sheet(
        OUTPUT / "contact_sheet_worst.png", "Text colour     /     Largest errors", worst, previews
    )
    report = {
        "seed": SEED,
        "unique_rgb_inputs": unique,
        "sample_sheet_ids": [r["id"] for r in diverse],
        "overall": overall,
        "categories": categories,
        "worst": worst,
        "samples": rows,
        "notes": [
            "Independent block rectangles, runtime classify and restore_pixels.",
            "Missing fills fail the pass rate and are excluded from colour percentiles.",
            "Catastrophic means missing fill, flip, or fill ΔE > 40.",
            "A flip means predicted fill is closer to the reference outline and within ΔE 15 of it.",
            "Undefined precision or recall is null. Outline ΔE uses true positives.",
            "Ranking prioritizes flips, missing fills and detection errors, then max ΔE.",
            "Timing covers native RGB style sampling only, after Lab warm-up.",
        ],
    }
    if args.e2e:
        from . import e2e

        report["e2e"] = e2e.run(delta)
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved report.json, contact_sheet_samples.png and contact_sheet_worst.png in {OUTPUT}")
    if not (
        unique >= 200
        and overall["fill_median_de76"] < 6
        and overall["fill_pass_rate"] >= 0.95
        and overall["flips"] == 0
        and (overall["outline_precision"] or 0) >= 0.95
        and (overall["outline_recall"] or 0) >= 0.95
        and (overall["outline_f1"] or 0) >= 0.95
        and overall["outline_median_de76"] < 12
        and (not args.e2e or report["e2e"]["passed"] == report["e2e"]["count"])
    ):
        raise SystemExit("Text colour acceptance criteria failed")


if __name__ == "__main__":
    main()
