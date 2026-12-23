import cv2
import numpy as np
import pytest

from app.ocr import bg_blender, small_text
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble, merge_detections, split_columns
from app.ocr.recognizer_ml import MultilingualRecognizer


def row(x, y, width=100, height=10, rise=0, score=0.97):
    right = x + width
    box = Box(x, y + min(0, rise), right, y + height + max(0, rise))
    polygon = ((x, y), (right, y + rise), (right, y + rise + height), (x, y + height))
    return Detection(box, score, polygon)


def test_recover_missed_microtext_and_preserve_native_coordinates():
    image = np.full((600, 880, 3), 255, np.uint8)
    for x in range(71, 173, 10):
        cv2.rectangle(image, (x, 62), (x + 5, 69), (0,) * 3, 1)
    called = []

    def detect(crop):
        called.append(crop.shape)
        y, x = np.nonzero(crop[:, :, 0] < 140)
        return [row(int(x.min()), int(y.min()), int(np.ptp(x)) + 1, int(np.ptp(y)) + 1)]

    found, groups = small_text.refine(image, [], detect)
    assert len(called) == 1 and not groups
    assert len(found) == 1
    assert max(abs(a - b) for a, b in zip(found[0].box, (71, 62, 177, 70), strict=True)) <= 1
    assert found[0].polygon[0] == found[0].box[:2]
    # Already-covered rows should not cause another inference.
    assert small_text.refine(image, found, detect) == (found, [])
    assert len(called) == 1


def test_recover_both_ends_of_partial_note_without_combining_other_boxes(monkeypatch):
    img = np.full((140, 460, 3), 250, np.uint8)
    strips = [
        small_text.Strip(Box(158, 60, 401, 67), 5, 27, 179),
        small_text.Strip(Box(66, 60, 133, 67), 6, 7, 0),
    ]
    monkeypatch.setattr(small_text, "_strips", lambda *_: strips)
    full = row(60, 59, 345, 9)

    def enlarged(*_):
        return [full]

    monkeypatch.setattr(small_text, "_rescan", enlarged)
    center = row(158, 60, 179, 8)
    assert small_text.refine(img, [center], None) == ([full], [])
    left = row(67, 60, 68, 8)
    assert small_text.refine(img, [left, center], None) == ([left, center], [])


def test_no_unbounded_inference_on_blank_or_noise(monkeypatch):
    blank = np.full((256, 320, 3), 255, np.uint8)

    def fail(*_):
        pytest.fail("No inference expected")

    assert small_text.refine(blank, [], fail) == ([], [])
    dense = [row(50, 25)] * 321
    assert small_text.refine(blank, dense, fail) == (dense, [])
    attempts = []

    def retry(*args):
        attempts.append(True)
        return [row(50, 45, 90, 9, score=0.35)]

    monkeypatch.setattr(small_text, "_rescan", retry)
    monkeypatch.setattr(
        small_text,
        "_strips",
        lambda *_: [small_text.Strip(Box(45, y, 130, y + 6), 6, 7, 0) for y in range(25, 220, 20)],
    )
    assert small_text.refine(blank, [], fail) == ([], [])
    assert len(attempts) == 5


def test_tilted_rows_are_ordered_and_isolated_from_neighbors(monkeypatch):
    rgb = np.full((260, 340, 3), 255, np.uint8)
    tilted = [row(30, y, 128, 10, -14) for y in (56, 68, 80, 92, 104)]
    neighbor = row(161, 66, 80, 15)
    raw = tilted[::2] + [neighbor]
    monkeypatch.setattr(small_text, "_rescan", lambda *_: list(reversed(tilted)))
    rest, paragraphs = small_text.refine(rgb, raw, None)
    assert rest == [neighbor]
    assert len(paragraphs) == 1 and paragraphs[0].inclined_paragraph
    assert paragraphs[0].lines == tilted
    assert paragraphs[0].box == Box(30, 42, 158, 114)
    assert not small_text.stray_mark(neighbor.box, paragraphs)
    assert small_text.stray_mark(Box(40, 115, 51, 125), paragraphs)
    # A new detection split by a large blank band must not replace the originals.
    bad = tilted[:2] + [tilted[-1], row(30, 115, 128, 10, -14)]
    monkeypatch.setattr(small_text, "_rescan", lambda *_: bad)
    assert small_text.refine(rgb, raw, None) == (raw, [])


def test_missed_note_keeps_confident_reading_if_new_words_disagree(monkeypatch):
    rgb = np.full((80, 320, 3), 240, np.uint8)
    note = row(4, 12, 255, 9)
    reader = MultilingualRecognizer({})
    monkeypatch.setattr(reader, "_line", lambda *_: ("A very different text", 0.99))
    original = "EARLYMORNINGTRAIN"
    assert reader._recheck_note(rgb, note, original, 0.92) == (original, 0.92)
    monkeypatch.setattr(reader, "_line", lambda *_: ("It is a red train", 0.95))
    assert reader._recheck_note(rgb, note, "Itisaredtrain", 0.89) == ("It is a red train", 0.95)


def test_two_stacks_but_not_two_words_or_spanning_text():
    rgb = np.full((140, 340, 3), 255, np.uint8)
    labels = [row(x, y, 90, 20) for y in (25, 51, 77) for x in (40, 142)]
    (combined,) = merge_detections(labels, rgb, "en")
    left, right = split_columns(combined)
    assert left.lines == labels[::2] and right.lines == labels[1::2]
    (first,) = merge_detections(labels[:2], rgb, "en")
    assert split_columns(first) == [first]
    (together,) = merge_detections(labels + [row(40, 101, 192, 20)], rgb, "en")
    assert split_columns(together) == [together]
    vertical = Bubble(combined.box, combined.lines, "vertical")
    assert split_columns(vertical) == [vertical]


def test_fragmented_strokes_use_row_height_and_keep_exterior_rule():
    image = np.full((84, 192, 3), 182, np.uint8)
    lines = [row(15, y, 160, 15) for y in (18, 38, 58)]
    for line in lines:
        x, y, _, _ = line.box
        for col in range(x + 6, 170, 9):
            cv2.rectangle(image, (col - 2, y + 1), (col + 4, y + 13), (255,) * 3, -1)
            for off in (3, 7, 11):
                image[y + off : y + off + 2, col : col + 3] = 0
    image[:, 16:18] = 0
    region = Box(10, 13, 180, 78)
    group = Bubble(Box(15, 18, 175, 73), lines, "horizontal")
    clean = bg_blender._row_repair(image, region, image, group, (0, 0))
    assert clean is not None and clean[:, 16:18].max() == 0
    assert clean[19:72, 21:170].min() > 130
    assert np.array_equal(clean[:8], image[:8])
    # Don't paint over an already clean patch or assume a dark area is text.
    plain = np.full_like(image, 182)
    assert bg_blender._row_repair(image, region, plain, group, (0, 0)) is None
    assert bg_blender._row_repair(plain, region, plain, group, (0, 0)) is None
    # Dark midtones in a successfully restored ramp must not trigger a second fill.
    ramp = np.empty_like(image)
    ramp[:] = np.linspace(90, 145, image.shape[0])[:, None, None]
    assert bg_blender._row_repair(image, region, ramp, group, (0, 0)) is None
