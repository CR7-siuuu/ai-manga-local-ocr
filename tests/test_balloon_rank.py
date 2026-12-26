"""Regression tests for the held-out generated panels and learned split decision."""

import numpy as np

from app.ocr.balloon_rank import predict
from app.ocr.balloon_weights import BIAS, WEIGHTS
from app.ocr.balloons import _room, _trailing_dots, refine
from app.ocr.detector import Box, Detection
from app.ocr.merger import Bubble
from benchmarks.balloons.train import VARIANTS, correct, panels, variant


def test_held_out_sheet_has_separate_art_and_matching_ink_partitions():
    train = {key.split("/")[0] for key, _, _ in panels("train")}
    checked = []
    for key, image, label in panels("test"):
        assert key.split("/")[0] not in train
        paper, ink, _, truth = variant(image, label, *VARIANTS[0])
        candidate = predict(paper, ink)
        if label is None:
            assert candidate is None, key
        else:
            assert candidate and correct(ink, truth, candidate.axis, candidate.cut), key
            checked.append(candidate.axis)
    assert set(checked) == {0, 1}


def test_horizontal_gap_in_joined_vertical_dialogue_survives_ocr_grouping():
    _, image, label = next(row for row in panels("train") if row[0] == "3/1")
    paper, ink, _, truth = variant(image, label, *VARIANTS[0])
    choice = predict(paper, ink)
    assert choice and choice.axis == 1 and correct(ink, truth, choice.axis, choice.cut)
    # With a disabled model there is no gap decision from this scorer.
    assert predict(paper, ink, -10.0, (0.0,) * len(WEIGHTS)) is None
    upper = Detection(Box(132, 101, 216, 222), 0.96)
    lower = Detection(Box(61, 273, 148, 391), 0.96)
    joined = Bubble(upper.box.union(lower.box), [upper, lower], "vertical")
    first, second = refine(image[:, :, ::-1], [joined], "auto", "ja")
    assert first.lines == [upper] and second.lines == [lower]
    assert first.bubble_box.y2 < second.bubble_box.y1
    assert first.box.y2 < second.box.y1
    # The two original passages overlap in x, which rules out a vertical cut.
    assert first.box.x1 < second.box.x2


def test_flat_paper_and_unequal_columns_cannot_force_a_split():
    paper = np.ones((330, 190), np.uint8)
    ink = np.zeros_like(paper, dtype=bool)
    ink[12:107, 140:170] = True
    ink[168:318, 25:55] = True
    assert np.isfinite(BIAS) and np.isfinite(WEIGHTS).all()
    assert predict(paper, ink) is None


def test_serrated_edge_and_trailing_punctuation():
    paper = np.ones((320, 180), np.uint8)
    paper[110:120, 123:135] = 0
    room = _room(paper, Box(70, 40, 95, 250), 0, 180)
    assert room.x1 < 70 and 95 < room.x2 < 123
    ink = np.zeros_like(paper, dtype=bool)
    ink[188:194, 105:110] = True  # edge of the preceding character
    for y in (210, 222, 234, 246):
        ink[y : y + 6, 60:65] = True
    assert _trailing_dots(ink, 200)
    ink[258:264, 91:97] = True
    assert not _trailing_dots(ink, 200)
