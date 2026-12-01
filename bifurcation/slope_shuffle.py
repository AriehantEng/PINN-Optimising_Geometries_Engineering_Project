"""Shuffle test of the slope rule: does the local error slope predict each
run's argmin error, or would any pairing of predictions with runs agree as
often?

The slope rule (docs/re_study/tierA/results.md, section 6) predicts a PINN's
argmin error from the slope e' of its pressure-drop error at the reference
optimum: delta_s ~ -e'/(J''/J). A run AGREES when

    measured / predicted lies in [0.8, 1.4], or
    both shifts are below 0.0005 in size (where the ratio means nothing)
    and |measured - predicted| <= 0.0003.

On the 18 runs it counts (the twelve Tier A runs and the six earlier q = 0.5
runs at Re_h = 0.1 and 10) the rule agrees in 16. The shuffle test pairs the
measured errors with the predictions in a random order, many times, and counts
the agreements each pairing gets: if the slopes carried no information about
their own run, the true pairing would be typical of these counts.

    python -m bifurcation.slope_shuffle \\
        --slopes docs/re_study/tierA/diagnostics_local_slope.json \\
        --shuffles 100000 --seed 2026 --out docs/re_study/tierA/slope_shuffle

The predictions and measurements are read from diagnostics_local_slope.json
(bifurcation/tier_a_diagnostics.py), so nothing here solves or trains.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

RATIO_BAND = (0.8, 1.4)
SMALL_SHIFT = 0.0005
SMALL_DIFFERENCE = 0.0003

#: the runs the slope rule is counted on: Tier A (seed 21) and the earlier
#: q = 0.5 runs at Re_h 0.1 and 10; controls and amendment 3 are not counted
RUNS = tuple(
    [f"parametric_re{re}_0120_q0.5_corners_s21" for re in ("0.1", "10")]
    + [f"parametric_re{re}_1515_q0.2_corners_s21" for re in ("0.1", "10")]
    + [f"parametric_re{re}_3090_q{q}_corners_s21"
       for q in ("0.2", "0.35", "0.65", "0.8") for re in ("0.1", "10")]
    + [f"parametric_re0.1_3090_corners_s2{k}" for k in (1, 2, 3)]
    + ["parametric_re10_3090_equal_corners", "parametric_re10_3090_corners_s22",
       "parametric_re10_3090_corners_s23"])


def agrees(predicted, measured):
    """The slope rule, elementwise, on arrays of the same shape."""
    predicted = np.asarray(predicted, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = measured / predicted
    in_band = (ratio >= RATIO_BAND[0]) & (ratio <= RATIO_BAND[1])
    small = (np.abs(predicted) < SMALL_SHIFT) & (np.abs(measured) < SMALL_SHIFT)
    return in_band | (small & (np.abs(measured - predicted) <= SMALL_DIFFERENCE))


def shuffled_counts(predicted, measured, shuffles, seed):
    """Agreements under `shuffles` random pairings of predictions with runs."""
    predicted = np.asarray(predicted, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pairings = rng.permuted(np.tile(predicted, (shuffles, 1)), axis=1)
    return agrees(pairings, np.asarray(measured, dtype=np.float64)[None, :]).sum(axis=1)


def load(slopes_path):
    """(names, predicted, measured) for RUNS, in RUNS order."""
    stored = json.loads(pathlib.Path(slopes_path).read_text())
    by_name = {pathlib.Path(key).name: value for key, value in stored.items()}
    missing = [name for name in RUNS if name not in by_name]
    if missing:
        raise KeyError(f"{slopes_path} has no local slope for {missing}")
    return (list(RUNS), np.array([by_name[n]["predicted"] for n in RUNS]),
            np.array([by_name[n]["measured"] for n in RUNS]))


def run(slopes_path, shuffles, seed, out):
    names, predicted, measured = load(slopes_path)
    observed = agrees(predicted, measured)
    counts = shuffled_counts(predicted, measured, shuffles, seed)
    values, frequency = np.unique(counts, return_counts=True)
    result = {
        "rule": {"ratio_band": list(RATIO_BAND), "small_shift": SMALL_SHIFT,
                 "small_difference": SMALL_DIFFERENCE},
        "slopes": str(slopes_path), "runs": len(names), "shuffles": shuffles, "seed": seed,
        "observed": int(observed.sum()),
        "disagree": [n for n, ok in zip(names, observed) if not ok],
        "shuffled_max": int(counts.max()), "shuffled_mean": float(counts.mean()),
        "shuffled_distribution": {int(v): int(f) for v, f in zip(values, frequency)},
        "shuffles_at_or_above_observed": int(np.count_nonzero(counts >= observed.sum())),
    }
    out = pathlib.Path(out)
    out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    lines = [
        "## Shuffle test of the slope rule", "",
        f"Rule: measured/predicted in [{RATIO_BAND[0]}, {RATIO_BAND[1]}], or, where both shifts "
        f"are below {SMALL_SHIFT}, |measured - predicted| <= {SMALL_DIFFERENCE}. Data: "
        f"`{slopes_path}` (produced by `bifurcation/tier_a_diagnostics.py`).", "",
        f"- True pairing: **{result['observed']} of {len(names)}** runs agree "
        f"(disagree: {', '.join(result['disagree']) or 'none'}).",
        f"- {shuffles:,} random pairings (seed {seed}): at most **{result['shuffled_max']}** "
        f"agree, mean {result['shuffled_mean']:.2f}; "
        f"{result['shuffles_at_or_above_observed']} reach {result['observed']}.", "",
        "| agreements | shuffles |", "|---|---|",
        *[f"| {v} | {f:,} |" for v, f in result["shuffled_distribution"].items()],
    ]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--slopes", required=True)
    parser.add_argument("--shuffles", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True, help="output stem: writes .json and .md")
    args = parser.parse_args(argv)
    run(args.slopes, args.shuffles, args.seed, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
