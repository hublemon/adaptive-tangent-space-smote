"""The report pipeline on fabricated rows with known effects."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis import cost, real, report, stats, synthetic, tables_md
from experiments.arms import ARM_SETS

CENTRE = dict(r=2, D=10, n_min=40, IR=20, sigma=0.05, radius=1.0, n_patches=2, rho_obs=1.0)
EFFECT = {"G3A2": 0.03, "G0A2": 0.0, "G2A2": 0.03, "G3A0": -0.02, "G3A1": 0.03}


def cell_id(cell):
    return "_".join(f"{key}{cell[key]:g}" if key != "family" else cell[key] for key in cell)


def fabricate_synthetic(directory, replicates=16, seed=0):
    rng = np.random.default_rng(seed)
    cells = []

    def add(designs, classifiers=("knn", "rf", "hgb"), **overrides):
        cell = dict(family="S1", **CENTRE)
        cell.update(overrides)
        cell["cell"] = cell_id(cell)
        cells.append(dict(cell, designs=designs, classifiers=classifiers))

    for family in ("S1", "S2", "S3", "S4"):
        primary = family in ("S1", "S2")
        add("primary_centres;grid_nmin_r" if primary else "family_centres", family=family)
    for family in ("S1", "S2"):
        for n_min in (10, 20, 40):
            for r in (1, 2, 5):
                if not (n_min == 40 and r == 2):
                    add("grid_nmin_r", family=family, n_min=n_min, r=r)
    for rho in (0.0, 0.3):
        add("sweep_rho_obs", family="S4", rho_obs=rho)
        add("grid_rho_nmin", classifiers=(), family="S4", rho_obs=rho, n_min=20)
    for sigma in (0.02, 0.2):
        for radius in (2.0, 0.5):
            add("grid_sigma_curvature", (), family="S2cap", sigma=sigma, radius=radius)
    records = []
    for cell in cells:
        guarded = cell["n_min"] < 17
        for rep in range(replicates):
            base = rng.uniform(0.3, 0.5)
            for arm in ARM_SETS["grid"]:
                # Tangent arms gain 0.03 only at r = 2 with enough minority rows.
                effect = EFFECT.get(arm, 0.0) if (cell["r"] == 2 and not guarded) else 0.0
                spread = {"ros": 0.0, "G0A0": 0.25}.get(arm, 0.2)
                if arm.startswith("spread_"):
                    spread = 0.25 * float(arm.split("_")[1])
                closer = cell["sigma"] > 0.1
                shared = dict(
                    cell=cell["cell"],
                    rep=rep,
                    arm=arm,
                    status="ok",
                    error="",
                    spread_nearest=spread + rng.normal(0, 0.002),
                    intrusion_rate=(0.1 if arm == "G3A2" else 0.2) + rng.normal(0, 0.01),
                    intrusion_train=0.1,
                    manifold_distance=((0.8 if closer else 1.2) if arm == "G3A2" else 1.0)
                    + rng.normal(0, 0.01),
                    path_simplex=0.0 if guarded else 0.7,
                    path_segment=1.0 if guarded else 0.3,
                    path_duplicate=0.0,
                    path_skipped=0.0,
                    dimension_mean=1.0 if guarded else 2.0,
                    dimension_accuracy=0.5,
                    acceptance_rate=0.8,
                    seconds_resample=0.01,
                    git_commit="abc",
                    preregistration_sha256="def",
                    **{k: cell[k] for k in ("family", *CENTRE)},
                )
                for model in cell["classifiers"] or ("sampler_only",):
                    row = dict(shared, classifier=model)
                    if model != "sampler_only":
                        row["ap"] = base + effect + rng.normal(0, 0.002)
                        row["roc_auc"] = 0.8 + effect
                    records.append(row)
    main = directory / "main"
    main.mkdir(parents=True)
    pd.DataFrame(records).to_csv(main / "rows.csv.gz", index=False)
    table = pd.DataFrame(cells).assign(bayes_ap=0.8, replicates=replicates, arms=18)
    table["classifiers"] = table["classifiers"].apply(";".join)
    table.to_csv(main / "cells.csv", index=False)
    return directory


@pytest.fixture(scope="module")
def synthetic_report(tmp_path_factory):
    base = fabricate_synthetic(tmp_path_factory.mktemp("report"))
    return base, report.build_synthetic(base)


def test_primary_family_recovers_the_planted_effects(synthetic_report):
    _, out = synthetic_report
    primary = out["primary"].set_index(["family", "contrast"])
    assert len(primary) == 14 and set(primary["ci_level"].round(5)) == {round(1 - 0.05 / 14, 5)}
    for family in ("S1", "S2"):
        assert primary.loc[(family, "P1"), "verdict"] == "gain"
        assert abs(primary.loc[(family, "P1"), "mean"] - 0.03) < 0.005
        assert primary.loc[(family, "P2"), "verdict"] == "equivalent"
        assert primary.loc[(family, "P6"), "verdict"] == "equivalent"
        assert primary.loc[(family, "P7"), "verdict"] == "gain"
    assert (primary["holm_p"] >= primary["wilcoxon_p"]).all()
    centres = out["centres"].set_index(["family", "contrast"])
    assert centres.loc[("S1", "rules"), "verdict"] == "gain"
    assert abs(centres.loc[("S1", "rules"), "mean"] - 0.05) < 0.005
    assert set(out["arms"]["family"]) == {"S1", "S2", "S3", "S4"}
    assert np.allclose(out["arms"]["bayes_regret"], 0.8 - out["arms"]["ap"])


def test_grid_flags_constructed_cells_and_applies_the_h2_rule(synthetic_report):
    _, out = synthetic_report
    grid = out["grid"]
    p1 = grid[grid["contrast"] == "P1"]
    assert len(p1) == 18
    assert (p1.loc[p1["n_min"] == 10, "constructed"] != "").all()
    assert (p1.loc[p1["r"] == 5, "constructed"] != "").all()
    assert p1.loc[p1["constructed"] != "", "q"].isna().all()
    free = p1[p1["constructed"] == ""]
    assert set(free["r"]) == {1, 2} and free["q"].notna().all()
    assert (free.loc[free["r"] == 2, "verdict"] == "gain").all()
    assert (free.loc[free["r"] == 1, "verdict"] == "equivalent").all()
    outcome = report.hypothesis_h2(grid)
    assert outcome["S1"]["outcome"] == outcome["S2"]["outcome"] == "supported"
    assert outcome["S1"]["region_cells"] == outcome["S1"]["region_gain"] == 2
    flipped = grid.copy()
    flipped.loc[(flipped["r"] == 1) & (flipped["contrast"] == "P1"), "verdict"] = "gain"
    assert report.hypothesis_h2(flipped)["S1"]["outcome"] == "rejected"
    types = report.result_types(out["primary"], out["centres"])
    assert types["A_needs_H2"] and not types["B"] and not types["C"] and not types["D"]


def test_geometry_tables_and_figures_are_written(synthetic_report):
    base, out = synthetic_report
    support = out["h3"]
    assert (support["ci_high"] < 0).all() and abs(support["mean"].mean() + 0.1) < 0.01
    distance = out["h2prime"].set_index(["sigma", "radius"])["sign"]
    assert set(distance[0.2]) == {"closer"} and set(distance[0.02]) == {"farther"}
    assert out["counts"]["failed"] == 0 and out["counts"]["preregistration"] == ["def"]
    for name in (
        "primary_contrasts",
        "phase_diagram_P1",
        "phase_diagram_P7",
        "spread_curve",
        "intrusion_rho_obs",
        "projection_manifold_distance",
        "path_composition",
    ):
        assert (base / "figures" / f"{name}.png").stat().st_size > 5000
    secondary = out["secondary"]
    assert set(secondary["metric"]) == {"roc_auc"} and set(secondary["contrast"]) == {
        "P1",
        "A2_vs_A0",
        "vs_none",
    }
    centre = secondary[(secondary["family"] == "S1") & (secondary["contrast"] == "P1")].iloc[0]
    assert abs(centre["mean"] - 0.03) < 1e-9
    for name in ("primary_family", "grid_nmin_r", "arms_at_centres", "failures_synthetic"):
        assert (base / "tables" / f"{name}.csv").exists()


def test_synthetic_helpers():
    cells = pd.DataFrame([dict(cell="a", family="S1", **CENTRE)])
    assert synthetic.is_centre(cells).all()
    assert not synthetic.is_centre(cells.assign(n_min=80)).any()
    assert synthetic.constructed(dict(n_min=10, r=2, D=10)).startswith("n_min < 17")
    assert "max_dim" in synthetic.constructed(dict(n_min=40, r=5, D=10))
    assert "two ambient" in synthetic.constructed(dict(n_min=40, r=1, D=2))
    assert synthetic.constructed(dict(n_min=40, r=3, D=10)) == ""
    rows = pd.DataFrame(
        dict(cell="a", arm="x", classifier="knn", status=["ok", "failed"], error=["", "boom"])
    )
    assert synthetic.failures(rows)["rows"].tolist() == [1]
    assert len(synthetic.failures(rows[rows["status"] == "ok"])) == 0


def fabricate_real(base, seed=1):
    rng = np.random.default_rng(seed)
    names = [f"d{i}" for i in range(12)]
    datasets = pd.DataFrame(
        dict(
            dataset=[*names, "huge"],
            n_repeats=[2] * 12 + [0],
            excluded=[False] * 12 + [True],
            mostly_discrete=[i % 4 == 0 for i in range(13)],
            few_test_positives=[i % 5 == 0 for i in range(13)],
        )
    )
    arms = [a for a in ARM_SETS["real"]]
    records = []
    for index, name in enumerate(names):
        gain = 0.04 if index < 6 else 0.0
        for split in range(10):
            base_ap = rng.uniform(0.3, 0.6)
            for arm in arms:
                bonus = gain if arm == "G3A2" else 0.0
                for model in real.CLASSIFIERS:
                    records.append(
                        dict(
                            dataset=name,
                            split=split,
                            arm=arm,
                            classifier=model,
                            status="ok",
                            ap=base_ap + bonus + rng.normal(0, 0.004),
                            test_prevalence=0.1,
                            spread_nearest={"ros": 0.0, "smote": 0.25}.get(arm, 0.2),
                            path_simplex=0.6,
                            path_segment=0.4,
                            path_duplicate=0.0,
                            acceptance_rate=0.7,
                            dimension_mean=2.0,
                            seconds_resample=0.1,
                        )
                    )
    rows = pd.DataFrame(records)
    rows.loc[(rows["dataset"] == "d11") & (rows["arm"] == "adasyn"), "status"] = "failed"
    (base / "real").mkdir(parents=True)
    rows.to_csv(base / "real" / "rows.csv.gz", index=False)
    datasets.to_csv(base / "real_datasets.csv", index=False)
    meta = pd.DataFrame(
        dict(
            dataset=names,
            local_dimension_median=[2.0] * 6 + [1.0] * 6,
            train_minority=np.arange(12) * 10 + 50,
            n_features=10,
        )
    )
    meta.to_csv(base / "real" / "meta_features.csv", index=False)
    prior = pd.DataFrame(dict(dataset=names, expected=["gain"] * 5 + ["no gain"] * 7))
    prior.to_csv(base / "real" / "prior_classification.csv", index=False)


def test_real_report_tests_the_primary_contrast_and_the_prior_classification(tmp_path, capsys):
    fabricate_real(tmp_path)
    out = real.build(tmp_path)
    eligibility = pd.read_csv(tmp_path / "tables" / "real_eligibility.csv").set_index("dataset")
    assert "adasyn: failed" in eligibility.loc["d11", "exclusion"]
    assert "50,000" in eligibility.loc["huge", "exclusion"]
    table = out["table"].set_index("dataset")
    assert len(table) == 11 and "d11" not in table.index
    # Normalised AP: (AP - 0.1) / 0.9, so a 0.04 gain becomes 0.0444.
    assert abs(table.loc["d0", "P1"] - 0.04 / 0.9) < 0.005
    assert abs(table.loc["d8", "P1"]) < 0.005
    prediction = out["prediction"]
    # d5 gains but was classified "no gain": 10 of 11 correct.
    assert prediction["hits"] == 10 and prediction["datasets"] == 11
    assert prediction["confusion"]["expected_no gain_observed_gain"] == 1
    assert prediction["group_difference"]["ci_low"] > 0
    cross = out["cross"].set_index("contrast")
    assert cross.loc["P1 (primary)", "n"] == 11
    assert cross.loc["P1 (primary)", "wilcoxon_p"] < 0.05
    assert cross.loc["P1 (primary)", "verdict"] in ("gain", "undetermined")
    within = pd.read_csv(tmp_path / "tables" / "real_within_dataset.csv")
    d0 = within[(within["dataset"] == "d0") & (within["contrast"] == "P1")].iloc[0]
    assert d0["ci_low"] > 0 and d0["n"] == 10
    ranks = pd.read_csv(tmp_path / "tables" / "real_method_ranks.csv")
    assert ranks.iloc[0]["arm"] == "G3A2" and len(ranks) == 13
    assert (tmp_path / "figures" / "real_cd_diagram.png").stat().st_size > 5000
    assert (tmp_path / "figures" / "real_p1_by_dataset.png").stat().st_size > 5000
    assert real.bootstrap_group_difference(np.ones(3), np.array([True, True, True])) is None
    capsys.readouterr()


def test_cost_report_ratios_bounds_and_slopes(tmp_path, capsys):
    directory = tmp_path / "cost"
    directory.mkdir()
    rows = []
    for data in ("S1",):
        for n in (1000, 10000, 100000):
            rows.append(
                dict(method="smote", data=data, n=n, d=16, axis="n", seconds=n / 1e6, status="ok")
            )
            rows.append(
                dict(method="G3A2", data=data, n=n, d=16, axis="n", seconds=n / 1e5, status="ok")
            )
            rows.append(
                dict(method="G0A2", data=data, n=n, d=16, axis="n", seconds=n / 2e5, status="ok")
            )
            status = "ok" if n < 100000 else "timeout"
            rows.append(
                dict(method="ats_v01", data=data, n=n, d=16, axis="n",
                     seconds=n / 1e3 if status == "ok" else np.nan, status=status)
            )  # fmt: skip
    for d in (2, 8, 32):
        for method, factor in (("smote", 1), ("G3A2", 10), ("G3A2_kd_tree", d), ("G3A2_brute", 12)):
            rows.append(
                dict(
                    method=method,
                    data="S1",
                    n=10000,
                    d=d,
                    axis="d",
                    seconds=factor / 100,
                    status="ok",
                )
            )
    summary = pd.DataFrame(rows).assign(
        stage_knn=0.1, stage_accept=0.2, stage_total=0.3, rss_growth_mb=5.0, tracemalloc_peak_mb=4.0
    )
    summary.to_csv(directory / "summary.csv", index=False)
    slopes = [
        dict(method=m, data="S1", slope=1.0, sizes="1000;10000;100000")
        for m in ("smote", "G3A2", "G0A2")
    ]
    pd.DataFrame(slopes).to_csv(directory / "slopes.csv", index=False)
    result = cost.build(tmp_path)
    at = result["ratios"]["S1"]["n=100000"]
    assert at["v02_over_smote"]["value"] == pytest.approx(10)
    assert (
        at["v01_over_v02"]["value"] == pytest.approx(600)
        and "lower bound" in at["v01_over_v02"]["note"]
    )
    assert result["ratios"]["S1"]["n=10000"]["v01_over_v02"]["value"] == pytest.approx(100)
    common = result["slopes"]["S1"]["common_range"]
    assert common["sizes"] == [1000, 10000, 100000]
    assert common["G3A2"] == pytest.approx(1.0) and common["difference"] == pytest.approx(0)
    assert cost.common_range_slopes(summary, "S1", "G3A2", "ats_v01")["sizes"] == [1000, 10000]
    assert cost.common_range_slopes(summary, "blobs") is None
    assert json.loads((tmp_path / "tables" / "cost_h4.json").read_text())["limit_seconds"] == 600
    assert (tmp_path / "figures" / "cost_scaling.png").stat().st_size > 5000
    assert (tmp_path / "figures" / "cost_dimension.png").stat().st_size > 5000
    capsys.readouterr()


def test_contrast_labels_cover_the_registered_contrasts():
    assert set(report.CONTRAST_LABELS) == set(stats.CONTRASTS)
    assert "matched spread" in report.CONTRAST_LABELS["P7"]


def test_markdown_tables_are_rendered_from_the_csv_tables(synthetic_report, tmp_path, capsys):
    base, _ = synthetic_report
    tables_md.main(["--base", str(base)])
    text = (base / "TABLES.md").read_text()
    assert "## 주 가족: S1·S2 중심점의 P1–P7" in text and "| S1 | P1 | 16 |" in text
    assert "구성상" in text and "예측 영역" in text and "실패한 행은 없다" in text
    assert "## 실데이터" not in text
    fabricate_real(tmp_path)
    real.build(tmp_path)
    tables_md.main(["--base", str(tmp_path)])
    text = (tmp_path / "TABLES.md").read_text()
    assert "## 실데이터: 데이터셋 간 검정" in text and "P1 (primary)" in text
    assert "이득 기대" in text and "adasyn: failed" in text
    assert tables_md.number(float("nan")) == "–" and tables_md.number(0.01234, 3, True) == "+0.012"
    assert tables_md.interval(-0.001, 0.002) == "[-0.0010, +0.0020]"
    capsys.readouterr()
