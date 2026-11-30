import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import stats as scipy_stats

from analysis import stats


def rows_for(scores, spreads=None, classifiers=("knn", "rf", "hgb"), cell="c"):
    """Rows where arm ``a`` scores ``scores[a][rep] + offset(classifier)``."""
    records = []
    for arm, values in scores.items():
        for rep, value in enumerate(values):
            for offset, classifier in enumerate(classifiers):
                records.append(
                    dict(
                        cell=cell,
                        rep=rep,
                        arm=arm,
                        classifier=classifier,
                        status="ok",
                        ap=value + 0.01 * offset,
                        spread_nearest=(spreads or {}).get(arm, [np.nan] * len(values))[rep],
                    )
                )
    return pd.DataFrame(records)


def test_replicate_scores_average_classifiers_and_drop_incomplete_units():
    rows = rows_for({"G3A2": [0.5, 0.6], "G0A2": [0.4, 0.7]})
    scores = stats.replicate_scores(rows)
    assert_allclose(scores["G3A2"], [0.51, 0.61])
    rows.loc[(rows.arm == "G0A2") & (rows.rep == 1) & (rows.classifier == "rf"), "status"] = (
        "failed"
    )
    scores = stats.replicate_scores(rows)
    assert np.isnan(scores.loc[("c", 1), "G0A2"]) and scores.loc[("c", 0), "G0A2"] == pytest.approx(
        0.41
    )
    differences = stats.contrast_differences(rows)
    assert differences["P1"].notna().sum() == 1


def test_contrasts_follow_the_preregistered_table():
    arms = ["G0A2", "G1A2", "G2A2", "G3A2", "G4A2", "G5A2", "G3A1"]
    values = {arm: [0.1 * (i + 1)] * 3 for i, arm in enumerate(arms)}
    differences = stats.contrast_differences(rows_for(values))
    expected = dict(P1=0.3, P2=0.1, P3=0.1, P4=-0.1, P5=-0.2, P6=-0.3)
    for name, value in expected.items():
        assert_allclose(differences[name], value)
    assert differences["P7"].isna().all()
    assert list(stats.CONTRASTS) == [f"P{i}" for i in range(1, 8)]


def test_matched_spread_interpolates_the_smote_curve_per_replicate():
    curve = stats.SPREAD_CURVE
    spreads = {arm: [x, x] for arm, x in zip(curve, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])}
    scores = {arm: [y, y + 1] for arm, y in zip(curve, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])}
    spreads["G3A2"], scores["G3A2"] = [0.25, 0.9], [0.7, 0.7]
    spreads["G0A2"], scores["G0A2"] = [0.3, 0.3], [0.0, 0.0]
    differences = stats.contrast_differences(rows_for(scores, spreads))
    # Replicate 0: the curve reads 0.5 at spread 0.25. Replicate 1: clamped at the last point.
    assert_allclose(differences["P7"], [0.7 - 0.5, 0.7 - 2.0])
    shuffled = dict(spreads)
    shuffled["spread_0.25"], shuffled["spread_0.50"] = (
        spreads["spread_0.50"],
        spreads["spread_0.25"],
    )
    crossed = stats.contrast_differences(rows_for(scores, shuffled))
    assert np.isfinite(crossed["P7"]).all()


def test_intervals_and_decision_rule():
    rng = np.random.default_rng(0)
    values = rng.normal(0.03, 0.01, 40)
    low, high = stats.bca_interval(values)
    assert low < values.mean() < high and high - low < 0.01
    wide = stats.bca_interval(values, level=1 - 0.05 / 14)
    assert wide[0] < low and wide[1] > high
    assert stats.bca_interval([0.2, 0.2, 0.2]) == (0.2, 0.2)
    assert np.isnan(stats.bca_interval([0.1])[0])
    assert stats.verdict(0.006, 0.02) == "gain"
    assert stats.verdict(-0.02, -0.006) == "harm"
    assert stats.verdict(-0.004, 0.004) == "equivalent"
    assert stats.verdict(-0.001, 0.02) == "undetermined"
    assert stats.verdict(0.001, 0.02) == "undetermined"
    assert stats.verdict(np.nan, np.nan) == "no data"
    summary = stats.summarize_differences(values)
    assert summary["verdict"] == "gain" and summary["n"] == 40 and summary["wilcoxon_p"] < 1e-6
    assert stats.summarize_differences(rng.normal(0, 0.001, 60))["verdict"] == "equivalent"
    assert stats.summarize_differences([np.nan])["verdict"] == "no data"
    assert stats.wilcoxon_p(np.zeros(5)) == 1.0


def test_multiplicity_adjustments_match_hand_computation():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    assert_allclose(stats.holm(p), [0.04, 0.09, 0.09, np.nan, 0.5])
    assert_allclose(stats.benjamini_hochberg(p), [0.04, 0.16 / 3, 0.16 / 3, np.nan, 0.5])
    assert stats.required_replicates(0.02) == pytest.approx((2.8016 * 0.02 / 0.01) ** 2, rel=1e-3)


def test_nadeau_bengio_is_more_conservative_than_a_plain_t_test():
    rng = np.random.default_rng(1)
    differences = rng.normal(0.01, 0.02, 20)
    corrected = stats.nadeau_bengio(differences, n_splits=5, n_repeats=4)
    plain = scipy_stats.ttest_1samp(differences, 0)
    assert corrected["p"] > plain.pvalue and abs(corrected["t"]) < abs(plain.statistic)
    scale = np.sqrt((1 / 20 + 1 / 4) * differences.var(ddof=1))
    assert_allclose(corrected["t"], differences.mean() / scale)
    assert corrected["ci_low"] < corrected["mean"] < corrected["ci_high"]
    assert np.isnan(stats.nadeau_bengio([0.1], 5)["p"])
    assert stats.nadeau_bengio([0.1, 0.1, 0.1], 5)["p"] == 1.0


def test_friedman_nemenyi_ranks_and_critical_difference():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(27, 1))
    table = pd.DataFrame(
        base + np.array([0.3, 0.2, 0.0, -0.3]) + rng.normal(0, 0.05, (27, 4)), columns=list("abcd")
    )
    table.loc[0, "a"] = np.nan
    result = stats.friedman_nemenyi(table)
    assert list(result["ranks"].index) == list("abcd") and result["n"] == 26 and result["k"] == 4
    assert result["p"] < 1e-6
    # Demsar (2006): q_0.05 = 2.569 for four methods.
    assert_allclose(result["critical_difference"], 2.569 * np.sqrt(4 * 5 / (6 * 26)), rtol=1e-3)
    assert np.isnan(stats.friedman_nemenyi(table[["a", "b"]])["p"])


def test_bayesian_signed_rank_assigns_mass_to_the_right_region():
    pytest.importorskip("baycomp")
    rng = np.random.default_rng(3)
    better = stats.bayesian_signed_rank(rng.normal(0.05, 0.01, 27))
    assert better["p_arm"] > 0.95
    worse = stats.bayesian_signed_rank(rng.normal(-0.05, 0.01, 27))
    assert worse["p_reference"] > 0.95
    same = stats.bayesian_signed_rank(rng.normal(0.0, 0.0005, 27))
    assert same["p_rope"] > 0.95
    assert sum(same.values()) == pytest.approx(1.0)
    assert stats.bayesian_signed_rank([0.1]) is None
