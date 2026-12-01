# PINN for branching channel flow

A physics-informed neural network for the 2D steady incompressible
Navier–Stokes equations, building toward geometry optimisation of a 1→2 channel
bifurcation.

**Phase 1 is not a research result.** Plane Poiseuille flow was solved
analytically in the 19th century. The deliverable is a trustworthy harness and
a test suite that will catch silent errors in Phase 2, where no analytic
solution exists.

Read `SPEC-phase1-poiseuille.md` for the specification, `CLAUDE.md` for the
working rules, and `docs/spec-deviations.md` for every place the two diverge
and why.

The repository now holds three parts. `src/` is the Phase 1 harness described
below. `developing_flow/` is Network 1 (developing flow in a straight channel,
against a finite-element reference). `bifurcation/` is the bifurcation study:
Network 2 and its parametric version, Network 3, the finite-element reference,
and the Reynolds-number study the paper reports. To reproduce the paper's
numbers, see [Reproducing the reported optima](#reproducing-the-reported-optima).

## Install

```bash
pip install -r requirements.txt -c requirements-ci.txt
```

Python 3.11. `requirements.txt` gives lower bounds; `requirements-ci.txt` pins
the exact versions CI and the study ran with, so install with both. A plain
`pip install -r requirements.txt` gets whatever is newest, which can move
results in their last digits, and a resumed run refuses a checkpoint whose
library versions differ from the ones that wrote it.

JAX runs on CPU here. Nothing in the project assumes a GPU.

**Just want to run it?** Open `PINN_Poiseuille.ipynb` in Google Colab and hit
Runtime → Run all. It is fully self-contained: no clone, no setup, the whole
project is embedded in the first cell. Regenerate it with
`python tools/make_notebook.py` after changing any source file.

**Want to understand the code?** `docs/code-guide.md` walks through every
module, the design decisions and why they were made, what each test rules out,
and the sources behind each implemented technique.

**New here? Read `docs/RUNNING.md`** — it walks through verifying the code,
training a model, and using the trained model, with the exact commands and
where to run them.

## Commands

```bash
python -m src.run --config experiments/<name>.yaml   # run an experiment
pytest tests/ -q                                     # full suite, SPEC targets
pytest tests/ -q -m "not slow"                       # skip training-based tests
pytest tests/ -q --schedule short                    # CI smoke, NOT the gate
python -m src.report --run runs/<id>                 # accuracy table for a run
python -m src.report --all --table                   # every run, one line each
```

`--schedule short` trains a much smaller network for far fewer steps and
asserts documented smoke bounds. It is not the default, so a plain
`pytest tests/ -q` always runs the real SPEC targets.

## Bifurcation study: entry points

The training and study entry points take `--config <file>.yaml` (configs sit
beside the code, e.g. `bifurcation/p_re10_3090_equal_corners.yaml`) and refuse
a missing or unknown key. Finished runs are kept in `bifurcation/runs/`.

| Command | What it does |
|---|---|
| `python -m bifurcation.parametric --config bifurcation/p_<tag>.yaml [--resume]` | Network 2, parametric (the width split is an input): train, then evaluate against finite elements |
| `python -m bifurcation.flow --config bifurcation/b_<tag>.yaml [--resume]` | Network 2 on one bifurcation |
| `python -m bifurcation.geometric --config bifurcation/n3_<tag>.yaml` | Network 3: best widths from the daughters' angles and the flow share |
| `python -m bifurcation.answer_key --config bifurcation/answer_keys_<tag>.yaml --out <stem>` | Finite-element answer keys for a set of parametric runs |
| `python -m bifurcation.design_study`, `.width_rules`, `.baselines`, `.junction_re`, `.sensitivity` | Finite-element design studies, each with its own config |
| `python -m bifurcation.tight_search ...` | The tight re-search of both optima behind the paper's numbers (next section) |
| `python -m bifurcation.slope_shuffle ...` | The shuffle test of the slope rule (next section) |
| `python -m bifurcation.tier_a_diagnostics` | The Reynolds-number study's diagnostics, from stored runs; rewrites `docs/re_study/tierA/diagnostics*` |
| `python -m bifurcation.re_export --run <dir> --out <dir>` | Export one finished parametric run for the study |
| `bash bifurcation/re_study_queue.sh`, `bash bifurcation/tier_a*_queue.sh` | The study's run queues: one job at a time, resumable, a failed step recorded beside its run |

Network 1: `python -m developing_flow.pinn --config developing_flow/re10.yaml`;
its finite-element reference is `python -m developing_flow.reference --config <file>
--nx <n> --ny <n> --x-grading <g>`.

## Reproducing the reported optima

**Use `bifurcation.tight_search`, not the `optimum` block of a run's
`metrics.json`.** `bifurcation.parametric` evaluates a finished run by bounded
Brent searches with `evaluation.search_xatol` = 0.002, which is the same size as
the P1 pass mark. So the `argmin_error` stored in each run's `metrics.json` is
loose. The paper's optima come from `bifurcation/tight_search.py` (commit
0b5148b). It reruns both searches by the same procedure at xatol = 1e-5,
measures the reference optimum's uncertainty ε_s (remeshing noise, the mesh's
own shift, and a fitted vertex), and stores ε_s with each result:

```bash
python -m bifurcation.tight_search reference --out <dir> --xatol 1e-5 \
    --scan-step 0.0005 --scan-points 4 --mesh-delta 0.01 --check-mesh 0.005 5 --workers 4
python -m bifurcation.tight_search pinn --out <dir> --xatol 1e-5
python -m bifurcation.tight_search pinn-check --out <dir> --probe 1e-5
python -m bifurcation.tight_search report --out <dir>
```

With `--out docs/re_study/tight_search`, the committed results are reused.
Every finite-element solve is cached in `solves.jsonl`, so the reference step
reruns each search from the cache in minutes and rewrites the same
`reference.json`. The PINN step skips the runs already in `pinn.json`. With a
new directory everything is recomputed: about two hours for the reference step
(505 solves, 35–130 s each, on four cores) and under an hour for the PINN step.
The verdicts and counts are in `recount.md`, and the method is in
`tight_search.py`'s docstring.

The slope rule's shuffle test (Section 3.3) reads the stored local slopes and
trains nothing:

```bash
python -m bifurcation.slope_shuffle --slopes docs/re_study/tierA/diagnostics_local_slope.json \
    --shuffles 100000 --seed 2026 --out docs/re_study/tierA/slope_shuffle
```

## Reading the output

Accuracy is **always** the relative L2 error against the analytic solution,
measured on a fixed evaluation grid that is disjoint from the training points.
The loss value is a diagnostic and is never an accuracy claim — the failure
mode this project exists to catch is a low loss with a wrong solution.
`src/report.py` prints the two under separate headings for that reason.

## Layout

```
src/
  physics/      residuals, scaling, analytic solutions, autodiff derivatives
  geometry/     domain, wall distance function phi, collocation sampling
  models/       MLP, Fourier features, modified MLP, RWF, hard-BC ansatz
  training/     losses, weights.py, optimisers, training loop
  evaluation/   L2 metrics, conservation checks, residual maps, plots
  config.py     strict config loading
  run.py        config -> experiment
  report.py     run directory -> accuracy table
experiments/    one YAML per run; no logic
tests/
runs/           written by the code, git-ignored, never edited by hand
docs/
developing_flow/  Network 1: developing flow, its finite-element reference
bifurcation/      Networks 2 and 3, the bifurcation's finite-element reference,
                  the design and Reynolds-number studies; runs/ keeps finished networks
tools/            build the notebook, the single-file version and the reports
```

`physics/` does not import from `models/` or `training/`.

## Rules that are enforced, not just documented

* **float64 everywhere**, enabled in `src/__init__.py` before any array can be
  created, and asserted at session start in the test suite.
* **No silent config fallbacks.** A missing key raises. An unknown key raises.
  A key that would have no effect under the active choices raises, so a config
  always describes exactly what was run.
* **No-slip is exact**, not a penalty: `u = φ(y) N_u` with `φ = 1 - y²`. Tested
  to be bitwise zero on both walls for arbitrary parameters.
* **All loss weighting lives in `src/training/weights.py`.** Residual functions
  return unweighted residuals.
* **Never widen a tolerance to make a test pass.** If a test fails, it is
  reported as a failure.

## Test suite

| # | Test | File |
|---|------|------|
| 1 | Case A relative L2 on `u` ≤ 1e-5 (**the gate**) | `tests/test_accuracy.py` |
| 2 | Case A `max\|v*\|` ≤ 1e-5 | `tests/test_accuracy.py` |
| 3 | Mass conservation across 10 stations, 1e-6 | `tests/test_accuracy.py` |
| 4 | Parent/daughter flux — Phase 2 placeholder | `tests/test_accuracy.py` |
| 5 | Autodiff vs central finite differences, 1e-7 | `tests/test_autodiff.py` |
| 6 | Method of manufactured solutions | `tests/test_mms.py` |
| 7 | Non-dimensionalisation round trip | `tests/test_scaling.py` |
| 8 | Determinism, 1e-12 | `tests/test_accuracy.py` |
| 9 | Case B profile + entrance length | `tests/test_accuracy.py` |

Test 4 is an `xfail(strict=True)`: it is a Phase 2 placeholder that becomes a
hard failure the moment it starts passing. See `docs/spec-deviations.md` item 3.
