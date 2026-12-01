"""Failures that are tolerated are still reported: a checkpoint that cannot be
written, and a falsifiability check that cannot run. Both used to be swallowed
by a bare `except Exception: pass`."""

import pathlib

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from src.config import parse_config
from src.evaluation.falsifiability import Check, degenerate_targets
from src.training.loop import write_checkpoint

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_a_written_checkpoint_holds_the_parameters(tmp_path):
    params = {"W": jnp.arange(6.0).reshape(2, 3), "b": jnp.ones(2)}
    path = tmp_path / "runs" / "checkpoint.npz"
    assert write_checkpoint(path, params, "lbfgs 10") is True
    with np.load(path) as saved:
        assert saved["flat"].dtype == np.float64 and saved["flat"].size == 8
        assert str(saved["label"]) == "lbfgs 10"
    assert not path.with_suffix(".tmp.npz").exists()


def test_a_checkpoint_that_cannot_be_written_warns_instead_of_passing_silently(tmp_path):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("a file where the checkpoint's directory should be")
    with pytest.warns(RuntimeWarning, match="checkpoint not written"):
        assert write_checkpoint(blocker / "checkpoint.npz", {"b": jnp.ones(2)}, "adam 5") is False


def test_a_check_that_crashes_is_reported_and_not_counted_as_degenerate():
    config = parse_config(yaml.safe_load((ROOT / "experiments/caseA_re10.yaml").read_text()))

    def crashes(config, model, params):
        raise KeyError("a bug in the check")

    checks = (Check("always passes", lambda c, m, p: True), Check("crashes", crashes))
    with pytest.warns(RuntimeWarning, match="'crashes' raised KeyError"):
        assert degenerate_targets(config, checks=checks) == ["always passes"]
