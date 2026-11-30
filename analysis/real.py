"""Tables and figures of the real-data benchmark.

The unit of the cross-dataset tests is the dataset. A split's value is the
mean over the four classifiers of the normalised average precision
``(AP - pi) / (1 - pi)``, with ``pi`` the positive share of that test split;
a dataset's value is the mean over its splits.
"""

import json

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from . import figures, stats

CLASSIFIERS = ("logistic", "knn", "rf", "hgb")
N_SPLITS = 5
ARM_NAMES = {
    "none": "no resampling",
    "ros": "random oversampling",
    "smote": "SMOTE",
    "borderline_smote": "Borderline-SMOTE",
    "adasyn": "ADASYN",
    "smote_enn": "SMOTE-ENN",
    "geometric_smote": "Geometric SMOTE",
    "simplicial_smote": "Simplicial SMOTE (re-impl.)",
    "G0A2": "ATS G0·A2 (segments + rules)",
    "G1A2": "ATS G1·A2",
    "G2A2": "ATS G2·A2",
    "G3A1": "ATS G3·A1",
    "G3A2": "ATS G3·A2 (default)",
}
META = (
    "local_dimension_median",
    "share_dimension_at_least_two",
    "intrinsic_dimension",
    "train_minority",
    "minority_per_dimension",
    "n_features",
    "discrete_feature_share",
    "n3",
    "type_safe",
    "simplex_share",
)


def load(base):
    rows = pd.read_csv(base / "real" / "rows.csv.gz", low_memory=False)
    rows["ap_norm"] = (rows["ap"] - rows["test_prevalence"]) / (1 - rows["test_prevalence"])
    datasets = pd.read_csv(base / "real_datasets.csv")
    meta = pd.read_csv(base / "real" / "meta_features.csv")
    prior = pd.read_csv(base / "real" / "prior_classification.csv")
    return rows, datasets, meta, prior


def eligibility(rows, datasets, arms):
    """Datasets with every arm and classifier successful on every planned split."""
    records = []
    for record in datasets.itertuples():
        part = rows[rows["dataset"] == record.dataset]
        planned = N_SPLITS * record.n_repeats
        expected = planned * len(arms) * len(CLASSIFIERS)
        ok = part[part["status"] == "ok"]
        bad = part[part["status"] != "ok"]
        if record.excluded:
            reason = "not run: more than 50,000 training rows (compute cost)"
        elif len(bad):
            reason = "; ".join(
                f"{arm}: {status} x{count}"
                for (arm, status), count in bad.groupby(["arm", "status"]).size().items()
            )
        elif len(ok) < expected:
            reason = f"incomplete: {len(ok)} of {expected} rows"
        else:
            reason = ""
        records.append(dict(dataset=record.dataset, planned_splits=planned, exclusion=reason))
    return pd.DataFrame(records)


def bootstrap_group_difference(values, groups, seed=0, resamples=9999):
    """Difference of group means with a percentile bootstrap interval over datasets."""
    first, second = values[groups], values[~groups]
    if not len(first) or not len(second):
        return None
    rng = np.random.default_rng(seed)
    draws = np.array(
        [
            rng.choice(first, len(first)).mean() - rng.choice(second, len(second)).mean()
            for _ in range(resamples)
        ]
    )
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(
        difference=float(first.mean() - second.mean()), ci_low=float(low), ci_high=float(high)
    )


def cross_dataset(values, label):
    """Registered cross-dataset tests of one contrast on dataset-level differences."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    summary = stats.summarize_differences(values)
    bayes = stats.bayesian_signed_rank(values)
    return dict(contrast=label, **summary, **(bayes or {}))


def build(base):
    rows, datasets, meta, prior = load(base)
    tables, figs = base / "tables", base / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    arms = sorted(rows["arm"].unique())
    eligible = eligibility(rows, datasets, arms)
    eligible.to_csv(tables / "real_eligibility.csv", index=False)
    kept = eligible.loc[eligible["exclusion"] == "", "dataset"]
    rows = rows[rows["dataset"].isin(kept)]

    unit = ("dataset", "split")
    differences = stats.contrast_differences(
        rows, CLASSIFIERS, "ap_norm", unit, curve=stats.SPREAD_CURVE_REAL
    ).dropna(axis=1, how="all")
    scores = stats.replicate_scores(rows, CLASSIFIERS, "ap_norm", unit)
    differences["vs_smote"] = scores["G3A2"] - scores["smote"]
    differences["vs_none"] = scores["G3A2"] - scores["none"]
    per_dataset = differences.groupby(level="dataset").mean()

    # Within-dataset inference (corrected resampled t-test), for datasets that allow it.
    info = datasets.set_index("dataset")
    records = []
    for name, part in differences.groupby(level="dataset"):
        for contrast in ("P1", "P7"):
            test = stats.nadeau_bengio(part[contrast], N_SPLITS, int(info.loc[name, "n_repeats"]))
            records.append(dict(dataset=name, contrast=contrast, **test))
    within = pd.DataFrame(records).merge(
        datasets[["dataset", "few_test_positives", "mostly_discrete", "n_repeats"]], on="dataset"
    )
    within.to_csv(tables / "real_within_dataset.csv", index=False)

    table = (
        per_dataset.reset_index()
        .merge(prior, on="dataset", how="left")
        .merge(datasets[["dataset", "mostly_discrete", "few_test_positives"]], on="dataset")
        .merge(meta[["dataset", *[m for m in META if m in meta.columns]]], on="dataset", how="left")
    )
    table["observed_gain"] = table["P1"] > stats.ROPE
    table["hit"] = table["observed_gain"] == (table["expected"] == "gain")
    table.to_csv(tables / "real_by_dataset.csv", index=False)

    tests = [cross_dataset(table["P1"], "P1 (primary)")]
    for name in ("P7", "P2", "P3", "P6", "vs_smote", "vs_none"):
        if name in table.columns:
            tests.append(cross_dataset(table[name], name))
    for flag, label in ((False, "P1, not mostly discrete"), (True, "P1, mostly discrete")):
        tests.append(cross_dataset(table.loc[table["mostly_discrete"] == flag, "P1"], label))
    cross = pd.DataFrame(tests)
    cross.to_csv(tables / "real_cross_dataset.csv", index=False)

    expected_gain = (table["expected"] == "gain").to_numpy()
    prediction = dict(
        datasets=int(len(table)),
        expected_gain=int(expected_gain.sum()),
        observed_gain=int(table["observed_gain"].sum()),
        hit_rate=float(table["hit"].mean()),
        hits=int(table["hit"].sum()),
        confusion={
            f"expected_{a}_observed_{b}": int(
                ((table["expected"] == a) & (table["observed_gain"] == (b == "gain"))).sum()
            )
            for a in ("gain", "no gain")
            for b in ("gain", "no gain")
        },
        group_difference=bootstrap_group_difference(table["P1"].to_numpy(), expected_gain),
    )
    correlations = []
    for column in META:
        if (
            column in table.columns
            and table[column].notna().sum() >= 5
            and table[column].nunique() > 1
        ):
            rho, p = scipy_stats.spearmanr(table[column], table["P1"], nan_policy="omit")
            correlations.append(dict(meta_feature=column, spearman=float(rho), p=float(p)))
    pd.DataFrame(correlations).to_csv(tables / "real_meta_correlations.csv", index=False)
    prediction["spearman"] = correlations
    (tables / "real_prior_prediction.json").write_text(json.dumps(prediction, indent=2) + "\n")

    methods = scores.groupby(level="dataset").mean()
    methods = methods[[arm for arm in ARM_NAMES if arm in methods.columns]]
    friedman = stats.friedman_nemenyi(methods)
    ranking = friedman["ranks"].rename("average_rank").reset_index().rename(columns={"arm": "arm"})
    ranking["mean_ap_norm"] = ranking["arm"].map(methods.mean())
    ranking.to_csv(tables / "real_method_ranks.csv", index=False)
    (tables / "real_friedman.json").write_text(
        json.dumps({k: v for k, v in friedman.items() if k != "ranks"}, indent=2) + "\n"
    )
    figures.critical_difference(
        friedman["ranks"].rename(index=ARM_NAMES),
        friedman["critical_difference"],
        figs / "real_cd_diagram.png",
        f"Average ranks of normalised AP over {friedman['n']} datasets "
        f"(Friedman p = {friedman['p']:.3g})",
        highlight=[v for k, v in ARM_NAMES.items() if k.startswith("G")],
    )
    drawn = table.merge(
        within[within["contrast"] == "P1"][["dataset", "ci_low", "ci_high"]], on="dataset"
    )
    figures.dot_intervals(
        drawn,
        figs / "real_p1_by_dataset.png",
        "P1 on real data: G3·A2 − G0·A2, normalised AP (corrected 95% intervals)",
        label="dataset",
        value="P1",
        low="ci_low",
        high="ci_high",
        group="expected",
        x_label="paired Δ normalised AP (mean of four classifiers)",
        group_labels={"gain": "expected to gain", "no gain": "not expected to gain"},
    )

    by_classifier = []
    for name in CLASSIFIERS:
        part = stats.contrast_differences(
            rows, (name,), "ap_norm", unit, curve=stats.SPREAD_CURVE_REAL
        )
        means = part.groupby(level="dataset")[["P1", "P7"]].mean()
        for contrast in ("P1", "P7"):
            by_classifier.append(dict(classifier=name, **cross_dataset(means[contrast], contrast)))
    pd.DataFrame(by_classifier).to_csv(tables / "real_cross_dataset_by_classifier.csv", index=False)

    first = rows[rows["arm"] == "G3A2"].drop_duplicates(["dataset", "split"])
    paths = first.groupby("dataset")[
        [
            "path_simplex",
            "path_segment",
            "path_duplicate",
            "acceptance_rate",
            "dimension_mean",
            "seconds_resample",
        ]
    ].mean()
    paths.reset_index().to_csv(tables / "real_paths_G3A2.csv", index=False)
    print(cross.round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in prediction.items() if k != "spearman"}, indent=2))
    print(ranking.round(3).to_string(index=False))
    return dict(table=table, cross=cross, prediction=prediction, friedman=friedman)
