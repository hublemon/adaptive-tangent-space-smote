"""The synthetic runner end to end on one tiny configuration (experiment smoke test)."""

import numpy as np
import pandas as pd
import pytest

yaml = pytest.importorskip("yaml")

from experiments import run_synthetic  # noqa: E402
from experiments.arms import ARM_SETS, CORE, get_arms, make_classifier  # noqa: E402
from experiments.common import split_synthetic, stable_seed  # noqa: E402

CONFIG = {
    "name": "unit",
    "seed": 7,
    "replicates": 2,
    "test_positives": 150,
    "reference_minority": 150,
    "bayes_positives": 300,
    "classifiers": ["knn"],
    "extra_classifiers": {"S1": ["logistic"]},
    "centre": {"r": 2, "D": 5, "n_min": 24, "IR": 8, "sigma": 0.05},
    "designs": [
        {"name": "unit", "arms": ["none", "G0A2", "G3A2", "G4A2", "G5A2"], "families": ["S1"]}
    ],
}


def run(tmp_path, config):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    arguments = [str(path), "--jobs", "1", "--work", str(tmp_path / "work")]
    run_synthetic.main([*arguments, "--output", str(tmp_path / "out")])
    return pd.read_csv(tmp_path / "out" / "rows.csv.gz")


def test_core_arms_follow_the_design_table():
    assert len(CORE) == 24 and len(set(ARM_SETS["sweep"])) == len(ARM_SETS["sweep"])
    built = {name: get_arms([name])[0].build(3) for name in CORE}
    assert built["G0A0"].max_dim == 1 and built["G0A0"].acceptance == "none"
    g1 = built["G1A2"]
    assert (g1.projection, g1.dim_estimator, g1.max_dim) == ("ambient", "fixed", 2)
    assert built["G2A1"].projection == "ambient"
    assert built["G2A1"].acceptance == ("contract", "majority")
    assert built["G3A2"].get_params() == type(built["G3A2"])(random_state=3).get_params()
    assert built["G3A3"].clique_ratio == 2.0
    assert type(built["G4A2"]).__name__ == "RandomSubspaceATS"
    assert type(built["G5A2"]).__name__ == "ShuffledDimensionATS"
    skip, spread, ratio = (
        get_arms([name])[0].build(0) for name in ("G3A2_skip", "spread_0.25", "G3A2_ratio0.5")
    )
    assert skip.fallback == "skip" and ratio.sampling_strategy == 0.5
    assert (spread.max_dim, spread.acceptance, spread.spread) == (1, "none", 0.25)
    assert get_arms(["none"])[0].build(0) is None
    assert get_arms(["class_weight"])[0].class_weight
    with pytest.raises(KeyError):
        get_arms(["not_an_arm"])
    with pytest.raises(KeyError):
        make_classifier("svm", 0)


def test_random_subspace_and_shuffled_dimension_arms():
    rng = np.random.default_rng(0)
    flat = np.zeros((80, 6))
    flat[:, :2] = rng.uniform(-1, 1, (80, 2))
    flat += rng.normal(0, 0.02, flat.shape)
    line = np.zeros((40, 6))
    line[:, 2] = np.linspace(3, 5, 40)
    line += rng.normal(0, 1e-4, line.shape)
    X = np.vstack([flat, line, rng.normal(0, 1, (480, 6)) + [0, 0, 0, 3, 0, 0]])
    y = np.r_[np.ones(120, dtype=int), np.zeros(480, dtype=int)]
    reference, random_axes, shuffled = (
        get_arms([name])[0].build(1) for name in ("G3A0", "G4A0", "G5A0")
    )
    base = reference.fit_resample(X, y)[0]
    assert not np.allclose(random_axes.fit_resample(X, y)[0], base)
    assert np.array_equal(random_axes.local_dimensions_, reference.local_dimensions_)
    shuffled.fit_resample(X, y)
    assert len(set(reference.local_dimensions_)) > 1
    assert not np.array_equal(shuffled.local_dimensions_, reference.local_dimensions_)
    assert np.array_equal(np.sort(shuffled.local_dimensions_), np.sort(reference.local_dimensions_))


def test_cells_expand_and_merge_by_identifier():
    config = dict(
        CONFIG,
        designs=[
            {
                "name": "sweep",
                "arms": ["none", "G3A2"],
                "families": ["S1"],
                "vary": {"n_min": [12, 24], "D": ["r+1", 5], "r": [1, 4]},
            },
            {
                "name": "grid",
                "arms": ["G0A2"],
                "families": ["S1", "S4"],
                "grid": {"n_min": [12, 24], "rho_obs": [0, 1]},
            },
            {"name": "extra", "arms": ["smote"], "cells": [{"family": "S3", "n_patches": 4}]},
        ],
    )
    cells = {cell["id"]: cell for cell in run_synthetic.expand_cells(config)}
    centre = cells["S1_r2_D5_n24_IR8_s0.05"]
    assert centre["arms"] == ["none", "G3A2", "G0A2"]
    assert set(centre["designs"]) == {"sweep", "grid"}
    assert centre["classifiers"] == ["logistic", "knn"]
    assert "S1_r2_D3_n24_IR8_s0.05" in cells and "S1_r4_D5_n24_IR8_s0.05" in cells
    assert cells["S4_r2_D5_n12_IR8_s0.05_obs0"]["rho_obs"] == 0
    assert cells["S3_r2_D5_n24_IR8_s0.05_c4"]["classifiers"] == ["knn"]
    # Five distinct S1 cells (the S1 grid adds none), four S4 cells and one S3 cell.
    assert len(cells) == 5 + 4 + 1
    assert stable_seed("a", 1) == stable_seed("a", 1) != stable_seed("a", 2)


def test_runner_is_resumable_and_keeps_training_and_test_apart(tmp_path):
    rows = run(tmp_path, CONFIG)
    assert len(rows) == 2 * 5 * 2 and set(rows["status"]) == {"ok"}
    assert rows["bayes_ap"].between(0.5, 1).all()
    assert rows.groupby("rep")["data_seed"].nunique().eq(1).all()
    assert rows["data_seed"].nunique() == 2
    assert (rows["n_test"] == 150 * 9).all() and (rows["n_train"] == 24 * 9).all()
    resampled = rows[rows["arm"] != "none"]
    assert (resampled["n_resampled_minority"] == 24 * 8).all()
    for column in ("intrusion_rate", "manifold_distance_over_sigma", "spread_nearest", "ap"):
        assert resampled[column].notna().all()
    assert rows.loc[rows["arm"] == "none", "intrusion_rate"].isna().all()
    assert (rows.loc[rows["arm"] == "G0A2", "path_simplex"] == 0).all()
    sampler_level = resampled.groupby(["rep", "arm"])["spread_nearest"].nunique()
    assert sampler_level.eq(1).all()

    stored = sorted((tmp_path / "work" / "rows").rglob("rep_*.csv"))
    before = [path.stat().st_mtime_ns for path in stored]
    again = run(tmp_path, CONFIG)
    assert [path.stat().st_mtime_ns for path in stored] == before
    pd.testing.assert_frame_equal(rows, again)

    extended = dict(
        CONFIG, designs=[dict(CONFIG["designs"][0], arms=[*CONFIG["designs"][0]["arms"], "smote"])]
    )
    more = run(tmp_path, extended)
    assert len(more) == len(rows) + 2 * 2
    kept = more[more["arm"] != "smote"].reset_index(drop=True)
    pd.testing.assert_frame_equal(rows, kept[rows.columns])


def test_failures_are_recorded_not_replaced(tmp_path, monkeypatch):
    from experiments import arms

    original = arms._build

    def broken(name, seed):
        if name == "G3A2":
            raise RuntimeError("deliberate failure")
        return original(name, seed)

    monkeypatch.setattr(arms, "_build", broken)
    monkeypatch.setattr(run_synthetic, "get_arms", lambda spec: [arms.Arm(n, "x") for n in spec])
    rows = run(tmp_path, dict(CONFIG, designs=[dict(CONFIG["designs"][0], arms=["none", "G3A2"])]))
    failed = rows[rows["arm"] == "G3A2"]
    assert set(failed["status"]) == {"failed"} and failed["ap"].isna().all()
    assert failed["error"].str.contains("deliberate failure").all()
    assert set(rows.loc[rows["arm"] == "none", "status"]) == {"ok"}


def test_synthetic_rows_are_identified_only_for_appending_samplers():
    X = np.arange(12.0).reshape(6, 2)
    appended = np.vstack([X, [[1.0, 1.0]]])
    assert np.array_equal(split_synthetic(X, appended), [[1.0, 1.0]])
    assert split_synthetic(X, appended[1:]) is None
    assert len(split_synthetic(X, X)) == 0


@pytest.mark.parametrize("name", ARM_SETS["sweep"])
def test_every_arm_resamples_a_small_problem(name):
    if name in ("safe_level_smote", "ln_smote", "mwmote"):
        pytest.importorskip("smote_variants")
    if name == "geometric_smote":
        pytest.importorskip("imblearn_extra")
    if name == "loras":
        pytest.importorskip("pyloras")
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(30, 4)), rng.normal(2.5, 1, size=(240, 4))])
    y = np.r_[np.ones(30, dtype=int), np.zeros(240, dtype=int)]
    sampler = get_arms([name])[0].build(0)
    if sampler is None:
        return
    Xr, yr = sampler.fit_resample(X, y)
    assert len(Xr) == len(yr) and np.isfinite(Xr).all()
    assert np.sum(yr == 1) > 30
