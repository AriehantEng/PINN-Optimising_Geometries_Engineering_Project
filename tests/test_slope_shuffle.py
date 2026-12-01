"""The shuffle test of the slope rule (bifurcation/slope_shuffle.py): the rule
itself on hand-made cases, the stored count it is reported with, and the stored
result reproducing from its seed."""

import json
import pathlib

import numpy as np
import pytest

from bifurcation import slope_shuffle as S

ROOT = pathlib.Path(__file__).resolve().parent.parent
SLOPES = ROOT / "docs/re_study/tierA/diagnostics_local_slope.json"
RESULTS = [ROOT / "docs/re_study/tierA/slope_shuffle.json",
           ROOT / "docs/re_study/tierA/slope_shuffle_1e6.json"]


@pytest.mark.parametrize("predicted, measured, expected", [
    (0.010, 0.008, True), (0.010, 0.014, True),          # the band's two ends
    (0.010, 0.0079, False), (0.010, 0.0141, False),
    (-0.005, -0.006, True), (-0.005, 0.006, False),      # a sign change never agrees
    (0.0002, 0.0004, True),                              # both small: the difference decides
    (-0.0001, 0.0001, True), (-0.0002, 0.0002, False),   # |difference| 0.0002, then 0.0004
    (0.0001, 0.00045, False),
    (0.0004, 0.0008, False),                             # one shift not small: the ratio decides
])
def test_the_rule_on_hand_made_cases(predicted, measured, expected):
    assert bool(S.agrees(predicted, measured)) is expected


def test_the_true_pairing_agrees_in_sixteen_of_eighteen_runs():
    names, predicted, measured = S.load(SLOPES)
    ok = S.agrees(predicted, measured)
    assert len(names) == 18 and int(ok.sum()) == 16
    assert sorted(n for n, a in zip(names, ok) if not a) == [
        "parametric_re0.1_3090_q0.2_corners_s21", "parametric_re0.1_3090_q0.65_corners_s21"]


def test_a_shuffle_keeps_the_predictions_and_only_reorders_them():
    p = np.array([1.0, 2.0, 3.0, 4.0])
    rng = np.random.default_rng(0)
    rows = rng.permuted(np.tile(p, (50, 1)), axis=1)
    assert all(sorted(r) == sorted(p) for r in rows)
    assert np.array_equal(S.shuffled_counts(p, p, 50, 0), S.shuffled_counts(p, p, 50, 0))


@pytest.mark.parametrize("stored", RESULTS, ids=lambda p: p.stem)
def test_each_stored_result_reproduces_from_its_seed(stored):
    r = json.loads(stored.read_text())
    _, predicted, measured = S.load(SLOPES)
    counts = S.shuffled_counts(predicted, measured, r["shuffles"], r["seed"])
    values, frequency = np.unique(counts, return_counts=True)
    assert {str(int(v)): int(f) for v, f in zip(values, frequency)} == r["shuffled_distribution"]
    assert int(counts.max()) == r["shuffled_max"] and r["observed"] == 16
