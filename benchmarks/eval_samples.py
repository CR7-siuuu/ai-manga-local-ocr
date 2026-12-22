"""Compare identical pages and report model startup, cold and warmed page latency."""

import base64
import io
import json
import logging
import platform
import sys
from collections import Counter
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import onnxruntime as ort
from PIL import Image, ImageDraw

from app.config import Settings
from app.model_manager import ModelManager
from app.ocr.pipeline import Pipeline, Trace
from app.ocr.runtime import available_providers
from app.schemas import OCRRequest

if __package__:
    from .generate_samples import SAMPLES, font, generate
else:
    from generate_samples import SAMPLES, font, generate

OUTPUT = SAMPLES.parent / "output"
REPEATS = 3


def distance(expected: str, actual: str) -> int:
    """Character edit distance including case, spaces and punctuation."""
    row = list(range(len(actual) + 1))
    for i, ch in enumerate(expected, start=1):
        previous, row = row, [i]
        for j, other in enumerate(actual, start=1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (ch != other)))
    return row[-1]


def samples():
    truth = SAMPLES / "ground_truth.json"
    if not truth.exists():
        generate()
    for page in json.loads(truth.read_text(encoding="utf-8")):
        data = (SAMPLES / (page["name"] + ".png")).read_bytes()
        yield (
            page,
            OCRRequest(
                image_base64=base64.b64encode(data).decode("ascii"),
                source_lang=page["source_lang"],
                skip_sfx=False,
            ),
        )


def overlay(page, trace, blocks, mode):
    with Image.open(SAMPLES / (page["name"] + ".png")) as src:
        image = src.convert("RGB")
    debug = image.copy()
    pen = ImageDraw.Draw(debug)
    for raw in trace.raw:
        if raw.polygon:
            pen.line([*raw.polygon, raw.polygon[0]], fill="#ff233f", width=3)
        else:
            pen.rectangle(raw.box, outline="#ff233f", width=3)
    preview = any(b.bg_patch_base64 for b in blocks)
    for box, block in zip(trace.boxes, blocks, strict=True):
        pen.rectangle(box, outline="#00da77", width=3)
        x, y = box.x1, max(0, box.y1 - 34)
        label = f"#{block.reading_order} {block.detected_lang}"
        if block.is_sfx_candidate:
            label += " SFX"
        pen.rounded_rectangle(
            (x, y, x + 18 + int(font("bold", 20).getlength(label)), y + 32),
            radius=6,
            fill="#046045",
        )
        pen.text((x + 9, y + 4), label, fill="white", font=font("bold", 20))
        if block.bg_patch_base64:
            patch = base64.b64decode(block.bg_patch_base64.split(",")[1], validate=True)
            with Image.open(io.BytesIO(patch)) as decoded:
                assert decoded.size == (box.w, box.h) and decoded.format == "WEBP"
                image.paste(decoded, (box.x1, box.y1))
    width = 2 * image.width + 16 if preview else image.width
    canvas = Image.new("RGB", (width, image.height + 66), "#15182c")
    canvas.paste(debug, (0, 66))
    pen = ImageDraw.Draw(canvas)
    pen.text((18, 19), f"{page['name']}  /  {mode.upper()}", font=font("bold", 23), fill="white")
    for x, label, color in [
        (image.width - 375, "RAW LINES", "#ff5264"),
        (image.width - 192, "BUBBLES", "#00da77"),
    ]:
        pen.rectangle((x, 25, x + 16, 41), fill=color)
        pen.text((x + 26, 20), label, fill=color, font=font("bold", 21))
    if preview:
        canvas.paste(image, (image.width + 16, 66))
        pen.text((image.width + 38, 19), "TELEA  /  WEBP 85", font=font("bold", 23), fill="white")
    path = OUTPUT / f"{page['name']}_{mode}.png"
    canvas.save(path)
    return path.name


def measure(pipeline, request):
    before = {key: s.elapsed_ms for key, s in pipeline.sessions.items()}
    trace = Trace()
    response = pipeline.run(request, trace)
    times = {k: round(v, 3) for k, v in trace.timings.items()}
    times["ort"] = {k: round(s.elapsed_ms - before[k], 3) for k, s in pipeline.sessions.items()}
    return times, response.blocks, trace


def evaluate(page, runs, mode):
    times, blocks, trace = sorted(runs[1:], key=lambda run: run[0]["total"])[REPEATS // 2]
    w, h = page["size"]
    targets = page["targets"]
    expected = [t["text"] for t in targets]
    actual = [b.text for b in blocks]
    correct = sum(e == a for e, a in zip_longest(expected, actual))
    edits = distance("\n".join(expected), "\n".join(actual))
    valid = len(targets) == len(blocks)
    details = []
    for i, block in enumerate(blocks):
        y1, x1, y2, x2 = block.box_2d
        ok = (
            all(type(v) is int for v in block.box_2d)
            and 0 <= y1 < y2 <= 1000
            and 0 <= x1 < x2 <= 1000
            and block.reading_order == block.id == i
        )
        target = targets[i] if i < len(targets) else None
        if target:
            x, y = target["center"]
            ok = ok and x1 <= 1000 * x / w <= x2 and y1 <= 1000 * y / h <= y2
        else:
            ok = False
        valid &= ok
        details.append(
            {
                **block.model_dump(exclude={"bg_patch_base64"}),
                "expected": target["text"] if target else None,
                "valid": ok,
                "patch_base64_bytes": len(block.bg_patch_base64 or ""),
                "background_ms": round(trace.backgrounds_ms[i], 3),
            }
        )
    stable = all(
        [(b.text, b.detected_lang, b.box_2d) for b in other]
        == [(b.text, b.detected_lang, b.box_2d) for b in blocks]
        for _, other, _ in runs
    )
    return {
        "name": page["name"],
        "expected": expected,
        "actual": actual,
        "matches": correct,
        "count": max(len(expected), len(actual)),
        "cer": edits / len("\n".join(expected)),
        "boxes_valid": valid,
        "languages_valid": [b.detected_lang for b in blocks] == [t["lang"] for t in targets],
        "stable": stable,
        "raw_count": len(trace.raw),
        "blocks": details,
        "first_ms": runs[0][0],
        "warm_runs_ms": [run[0] for run in runs[1:]],
        "median_ms": times,
        "overlay": overlay(page, trace, blocks, mode),
    }


def benchmark(cfg, paths, pages):
    started = perf_counter()
    pipeline = Pipeline(cfg, paths)
    init_ms = round((perf_counter() - started) * 1000, 3)
    results = [[] for _ in pages]
    for _ in range(1 + REPEATS):
        for runs, (_, request) in zip(results, pages, strict=True):
            runs.append(measure(pipeline, request))
    return {
        "init_ms": init_ms,
        "sessions": {
            name: {"device": s.device, "runs": s.runs, "fallback": s.fallback}
            for name, s in pipeline.sessions.items()
        },
        "pages": [
            evaluate(page, runs, cfg.device_mode)
            for (page, _), runs in zip(pages, results, strict=True)
        ],
    }


def assignment_probe(cfg, paths, pages):
    """Profile a separate pass so node tracing does not distort the timed runs."""
    counts = {}
    with TemporaryDirectory(dir=OUTPUT) as directory:
        pipeline = Pipeline(replace(cfg, device_mode="directml"), paths, Path(directory))
        for _, request in pages:
            pipeline.run(request)
        for name, session in pipeline.sessions.items():
            profile = Path(session.engine.end_profiling())
            events = json.loads(profile.read_text(encoding="utf-8"))
            counts[name] = dict(
                Counter(
                    event["args"]["provider"]
                    for event in events
                    if "provider" in event.get("args", {})
                )
            )
        del pipeline
    return counts


def describe(mode, report):
    yield f"\n{mode.upper()}  session startup {report['init_ms']:.3f} ms"
    for name, session in report["sessions"].items():
        yield f"  {name}: {session['device']}  runs={session['runs']}  fallback={session['fallback']}"
    pages = report["pages"]
    for p in pages:
        times = p["median_ms"]
        yield f"\n{p['name']}  first={p['first_ms']['total']:.3f} ms  warm median (ms)"
        yield "  " + "  ".join(f"{k}={v:.3f}" for k, v in times.items() if k != "ort")
        yield "  ORT ms  " + "  ".join(f"{k}={v:.3f}" for k, v in times["ort"].items() if v)
        yield f"  expected {p['expected']!r}"
        yield f"  actual   {p['actual']!r}"
        yield (
            f"  exact={p['matches']}/{p['count']}  CER={p['cer']:.2%}  raw={p['raw_count']}  "
            f"boxes={p['boxes_valid']}  languages={p['languages_valid']}  stable={p['stable']}"
        )
        for b in p["blocks"]:
            yield (
                f"  #{b['id']} {b['detected_lang']} {b['box_2d']} valid={b['valid']} "
                f"{b['bg_type']} bg={b['bg_color']} text={b['text_color']} "
                f"patch={b['patch_base64_bytes']} B bg_ms={b['background_ms']:.3f} "
                f"sfx={b['is_sfx_candidate']}"
            )
    total = sum(p["median_ms"]["total"] for p in pages)
    yield (
        f"\n{mode}  exact={sum(p['matches'] for p in pages)}/{sum(p['count'] for p in pages)}  "
        f"warm total={total:.3f} ms  mean/page={total / len(pages):.3f} ms"
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cfg = Settings.from_env()
    start = perf_counter()
    paths = ModelManager(cfg).ensure()
    info = {
        "assets_ms": round((perf_counter() - start) * 1000, 3),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ort": ort.__version__,
        "providers": available_providers(),
        "precision": cfg.manga_ocr_precision,
    }
    pages = list(samples())
    reports = {}
    with (OUTPUT / "benchmark.txt").open("w", encoding="utf-8") as log:

        def emit(line):
            print(line, flush=True)
            print(line, file=log, flush=True)

        emit(str(info))
        emit("One first pass, then three warm passes. Median page run shown. SFX included.")
        for mode in ("cpu", "directml", "auto"):
            report = benchmark(replace(cfg, device_mode=mode), paths, pages)
            reports[mode] = report
            for line in describe(mode, report):
                emit(line)
        counts = assignment_probe(cfg, paths, pages)
        emit("\nSeparate DirectML profile, kernel events by provider")
        for name, count in counts.items():
            emit(f"  {name}  {count}")
        emit(
            "Auto policy on this machine: "
            + ", ".join(f"{name}={s['device']}" for name, s in reports["auto"]["sessions"].items())
        )
    data = {"environment": info, "benchmarks": reports, "directml_kernel_events": counts}
    (OUTPUT / "benchmark.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if any(
        not p["boxes_valid"] or not p["stable"] or not p["languages_valid"] or p["cer"]
        for report in reports.values()
        for p in report["pages"]
    ):
        raise SystemExit("Mismatch found. Inspect benchmark.json and the overlays.")


if __name__ == "__main__":
    main()
