"""The real-data runner on stand-in datasets, and the diagnosis report."""

import importlib

import numpy as np
import pandas as pd
import pytest

yaml = pytest.importorskip("yaml")

# The package exports the function ``diagnose``; this is the module of the same name.
diagnosis = importlib.import_module("ats_smote.diagnose")

from ats_smote import AdaptiveTangentSpaceSMOTE  # noqa: E402
from ats_smote.bench import make_dgp  # noqa: E402
from experiments import run_real  # noqa: E402

CONFIG = {
    "name": "unit_real",
    "seed": 3,
    "n_splits": 3,
    "split_tiers": [{"max_cost": 2000, "n_repeats": 2}, {"max_cost": None, "n_repeats": 1}],
    "exclude_train_rows_above": 100000,
    "fit_seconds_limit": 60,
    "classifiers": ["logistic", "knn"],
    "arms": ["none", "smote", "G0A2", "G3A2", "smote_enn"],
}


def stand_in_datasets():
    data = {}
    for name, (n_min, n_maj, seed) in {"small": (24, 240, 0), "big": (60, 900, 1)}.items():
        X, y = make_dgp("S1", r=2, D=5, sigma=0.05, seed=seed).sample(
            n_min, n_maj, np.random.default_rng(seed)
        )
        data[name] = (X, y)
    return data, {"small": "aa", "big": "bb"}


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(run_real, "load_datasets", stand_in_datasets)


def run(tmp_path, config, *extra):
    path = tmp_path / "real.yaml"
    path.write_text(yaml.safe_dump(config))
    run_real.main(
        [str(path), "--jobs", "1", "--work", str(tmp_path / "w"), "--output", str(tmp_path / "o")]
        + list(extra)
    )
    return pd.read_csv(tmp_path / "o" / "rows.csv.gz")


def test_dataset_table_flags_follow_the_size_rules():
    data, checksums = stand_in_datasets()
    table = run_real.dataset_table(data, checksums, CONFIG).set_index("dataset")
    assert table.loc["small", "train_cost"] == 176 * 5 and table.loc["small", "n_repeats"] == 2
    assert table.loc["big", "train_cost"] == 640 * 5 and table.loc["big", "n_repeats"] == 1
    assert not table["excluded"].any()
    strict = run_real.dataset_table(data, checksums, dict(CONFIG, exclude_train_rows_above=500))
    strict = strict.set_index("dataset")
    assert strict.loc["big", "excluded"] and strict.loc["big", "n_repeats"] == 0
    assert not strict.loc["small", "excluded"]
    assert table.loc["small", "few_test_positives"] and not table.loc["big", "few_test_positives"]
    assert table.loc["small", "train_minority"] == 16 and table.loc["small", "sha256"] == "aa"
    assert not table["mostly_discrete"].any()


def test_real_runner_shares_splits_and_resumes(tmp_path, patched):
    rows = run(tmp_path, CONFIG)
    assert set(rows["status"]) == {"ok"}
    # Two repeats of three folds for the small dataset, one repeat for the large one.
    assert rows.groupby("dataset")["split"].nunique().to_dict() == {"big": 3, "small": 6}
    assert len(rows) == (3 + 6) * 5 * 2
    assert rows.groupby(["dataset", "split"])["split_id"].nunique().eq(1).all()
    small = rows[rows["dataset"] == "small"]
    assert (small["n_train"] + small["n_test"] == 264).all()
    assert (
        small.groupby("repeat")["n_test_minority"].apply(lambda s: s.iloc[::10].sum()).eq(24).all()
    )
    assert rows.loc[rows["arm"] == "none", "spread_nearest"].isna().all()
    assert rows.loc[rows["arm"].isin(["smote", "G0A2", "G3A2"]), "spread_nearest"].notna().all()
    assert rows.loc[rows["arm"] == "smote_enn", "spread_nearest"].isna().all()
    assert (rows.loc[rows["arm"] == "G0A2", "path_simplex"] == 0).all()
    again = run(tmp_path, CONFIG)
    pd.testing.assert_frame_equal(rows, again)
    (tmp_path / "p").mkdir()
    partial = run(tmp_path / "p", CONFIG, "--datasets", "small", "--max-splits", "1")
    assert set(partial["dataset"]) == {"small"} and set(partial["split"]) == {0}
    first = rows[(rows["dataset"] == "small") & (rows["split"] == 0)].reset_index(drop=True)
    columns = ["arm", "classifier", "ap", "split_id", "arm_seed"]
    pd.testing.assert_frame_equal(partial[columns], first[columns])


def test_slow_fits_are_recorded_as_timeouts(tmp_path, patched, monkeypatch):
    import time

    from experiments import arms

    class Slow:
        def fit_resample(self, X, y):
            time.sleep(5)
            return X, y

    original = arms._build
    monkeypatch.setattr(
        arms, "_build", lambda name, seed: Slow() if name == "smote" else original(name, seed)
    )
    rows = run(
        tmp_path, dict(CONFIG, fit_seconds_limit=0.5, arms=["none", "smote"]), "--datasets", "small"
    )
    slow = rows[rows["arm"] == "smote"]
    assert set(slow["status"]) == {"timeout"} and slow["ap"].isna().all()
    assert set(rows.loc[rows["arm"] == "none", "status"]) == {"ok"}


def test_meta_features_and_listing(tmp_path, patched, monkeypatch):
    monkeypatch.setattr(run_real, "OUTPUT", tmp_path)
    path = tmp_path / "real.yaml"
    path.write_text(yaml.safe_dump(CONFIG))
    run_real.main([str(path), "--list"])
    assert len(pd.read_csv(tmp_path / "real_datasets.csv")) == 2
    run_real.main([str(path), "--meta", "--jobs", "1", "--output", str(tmp_path / "o")])
    meta = pd.read_csv(tmp_path / "o" / "meta_features.csv").set_index("dataset")
    assert {"local_dimension_median", "intrinsic_dimension", "type_safe", "n3"} <= set(meta.columns)
    assert meta.loc["big", "n_minority"] == 60


def test_diagnose_reports_structure_without_fitting_the_argument():
    X, y = make_dgp("S1", r=2, D=6, sigma=0.02, seed=0).sample(120, 1200, np.random.default_rng(0))
    sampler = AdaptiveTangentSpaceSMOTE(max_dim=2)
    report = diagnosis.diagnose(X, y, sampler)
    assert not hasattr(sampler, "diagnostics_")
    assert report["size"] == dict(
        n_samples=1320, n_features=6, n_minority=120, n_majority=1200, imbalance_ratio=10.0
    )
    assert sum(report["local_dimension"]["counts"].values()) == 120
    assert max(report["local_dimension"]["counts"]) <= 2
    assert abs(sum(report["paths"].values()) - 1) < 1e-12
    assert abs(sum(report["minority_types"].values()) - 1) < 1e-12
    assert 0 <= report["overlap"]["n3"] <= 1 and report["discrete_feature_share"] == 0
    assert report["trial_rows"] == 1080
    assert report["usage_rule"] == diagnosis.evaluate_usage_rule(report["summary"])
    text = diagnosis.format_diagnosis(report)
    assert "minority 120" in text and "usage rule" in text
    small = diagnosis.diagnose(X, y, max_generated=50)
    assert small["trial_rows"] == 50


def test_usage_rule_evaluation():
    summary = dict(local_dimension_median=2.0, n_minority=100)
    assert diagnosis.evaluate_usage_rule(summary, rule=None) == diagnosis.evaluate_usage_rule(
        summary, diagnosis.USAGE_RULE
    )
    rule = dict(
        source="unit test",
        conditions={
            "dimension": ("local_dimension_median", ">=", 2),
            "size": ("n_minority", ">=", 150),
        },
    )
    outcome = diagnosis.evaluate_usage_rule(summary, rule)
    assert outcome["expected"] == "no gain"
    assert outcome["conditions"]["dimension"]["met"] and not outcome["conditions"]["size"]["met"]
    assert diagnosis.evaluate_usage_rule(dict(summary, n_minority=200), rule)["expected"] == "gain"
    low = dict(source="x", conditions={"overlap": ("n3", "<=", 0.2)})
    assert diagnosis.evaluate_usage_rule(dict(n3=0.1), low)["expected"] == "gain"


def test_registered_usage_rule_expects_no_gain_for_any_dataset():
    """The synthetic phase diagram showed no gain cell, so the rule has no conditions."""
    rule = diagnosis.USAGE_RULE
    assert rule["conditions"] == {} and rule["when_met"] == rule["otherwise"] == "no gain"
    for summary in (dict(n_minority=10), dict(n_minority=10000, local_dimension_median=3.0)):
        outcome = diagnosis.evaluate_usage_rule(summary)
        assert outcome["defined"] and outcome["expected"] == "no gain"
    import ats_smote

    assert ats_smote.diagnose is diagnosis.diagnose
    X, y = make_dgp("S1", r=2, D=6, sigma=0.02, seed=0).sample(60, 600, np.random.default_rng(0))
    text = ats_smote.format_diagnosis(ats_smote.diagnose(X, y))
    assert "usage rule: expected no gain" in text and "grid_nmin_r.csv" in text


def test_meta_feature_functions():
    rng = np.random.default_rng(0)
    for dimension in (1, 2, 4):
        estimate = diagnosis.twonn_dimension(rng.uniform(size=(1500, dimension)))
        assert abs(estimate - dimension) < 0.3 * dimension
    assert np.isnan(diagnosis.twonn_dimension(np.zeros((30, 2))))
    X = np.r_[np.zeros((20, 1)), np.ones((20, 1)), [[0.0]]] + rng.normal(0, 0.01, (41, 1))
    y = np.r_[np.ones(20), np.zeros(20), [0]]
    types = diagnosis.minority_types(X, y, 1)
    assert types["safe"] > 0.8 and types["outlier"] == 0
    isolated = np.r_[rng.normal(0, 0.01, (30, 1)), [[5.0]], [[0.0]]]
    labels = np.r_[np.zeros(30), [1], [1]]
    assert diagnosis.minority_types(isolated, labels, 1)["outlier"] == 1.0
    error = diagnosis.nearest_neighbor_error(X, y, 1)
    assert error["n3"] < 0.1
    mixed = diagnosis.nearest_neighbor_error(rng.normal(size=(400, 2)), rng.integers(0, 2, 400), 1)
    assert 0.3 < mixed["n3"] < 0.7
    assert (
        diagnosis.discrete_feature_share(np.c_[rng.integers(0, 3, 50), rng.normal(size=50)]) == 0.5
    )
    assert np.allclose(diagnosis.standardize(np.c_[np.arange(4.0), np.ones(4)]).std(axis=0), [1, 0])
