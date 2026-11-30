"""Tables of the synthetic experiment, computed from ``rows.csv.gz`` and ``cells.csv``.

Definitions follow docs/PREREGISTRATION.md. The unit of analysis is one
replicate (one independent dataset); its score is the mean over kNN, random
forest and gradient boosting.
"""

import numpy as np
import pandas as pd

from . import stats

PRIMARY_FAMILY_CELLS = ("S1", "S2")
FAMILY_SIZE = 14  # P1-P7 at the S1 and S2 centres
CENTRE = dict(r=2, D=10, n_min=40, IR=20, sigma=0.05, radius=1.0, n_patches=2, rho_obs=1.0)
# Predicted region of H2 on the (n_min, r) grid: r of two or three and n_min >= 10 r.
MAX_DIM = 3
GUARD_MINORITY = 17  # below this the default sampler uses segments only


def load(directory):
    rows = pd.read_csv(directory / "rows.csv.gz", low_memory=False)
    cells = pd.read_csv(directory / "cells.csv")
    return rows, cells


def is_centre(cells):
    mask = pd.Series(True, index=cells.index)
    for key, value in CENTRE.items():
        mask &= np.isclose(cells[key].astype(float), value)
    return mask


def constructed(cell):
    """Why a cell's P1 result is fixed by the design rather than by the data, or ''."""
    reasons = []
    if cell["n_min"] < GUARD_MINORITY:
        reasons.append("n_min < 17: every anchor uses segments, so G3A2 equals G0A2")
    if cell["r"] > MAX_DIM:
        reasons.append("r > max_dim: the local dimension is underestimated by design")
    if cell["r"] == 1 and cell["D"] == cell["r"] + 1:
        reasons.append("r = 1 in two ambient dimensions")
    return "; ".join(reasons)


def differences(rows, classifiers=stats.PRIMARY_CLASSIFIERS, metric="ap"):
    """Per-replicate paired differences of P1-P7 plus the secondary contrasts."""
    table = stats.contrast_differences(rows, classifiers, metric)
    scores = stats.replicate_scores(rows, classifiers, metric)
    extras = {
        "A2_vs_A0": ("G3A2", "G0A0"),  # full method vs plain SMOTE
        "rules": ("G3A2", "G3A0"),  # acceptance rules at fixed geometry
        "rules_segments": ("G0A2", "G0A0"),  # acceptance rules on segments
        "vs_none": ("G3A2", "none"),
    }
    for name, (arm, reference) in extras.items():
        if arm in scores.columns and reference in scores.columns:
            table[name] = scores[arm] - scores[reference]
    return table


def summarize(table, level, seed=0):
    """One row per (cell, contrast) with mean, SD, interval, verdict and Wilcoxon p."""
    records = []
    for cell, part in table.groupby(level="cell"):
        for name in table.columns:
            summary = stats.summarize_differences(part[name], level=level, seed=seed)
            records.append(dict(cell=cell, contrast=name, **summary))
    return pd.DataFrame(records)


def primary_family(rows, cells):
    """P1-P7 at the S1 and S2 centres with family-wise corrected intervals."""
    centre = cells[is_centre(cells) & cells["family"].isin(PRIMARY_FAMILY_CELLS)]
    table = differences(rows[rows["cell"].isin(centre["cell"])])[list(stats.CONTRASTS)]
    out = summarize(table, level=1 - 0.05 / FAMILY_SIZE)
    out["holm_p"] = stats.holm(out["wilcoxon_p"].to_numpy())
    out = out.merge(centre[["cell", "family"]], on="cell")
    out["question"] = out["contrast"].map({k: v[2] for k, v in stats.CONTRASTS.items()})
    return out.sort_values(["family", "contrast"]).reset_index(drop=True)


def cell_contrasts(rows, cells, design=None, contrasts=None, level=0.95):
    """Every cell of a design: contrasts with 95% intervals and FDR within the design.

    The FDR family is the set of non-constructed cells of the design, per
    contrast and family.
    """
    chosen = cells
    if design is not None:
        chosen = cells[cells["designs"].str.split(";").apply(lambda names: design in names)]
    table = differences(rows[rows["cell"].isin(chosen["cell"])])
    if not len(table):
        return pd.DataFrame(columns=["cell", "contrast", "mean", "verdict", "family", "q"])
    if contrasts is not None:
        table = table[[c for c in contrasts if c in table.columns]]
    out = summarize(table, level=level).merge(chosen, on="cell")
    out["constructed"] = out.apply(constructed, axis=1)
    out["q"] = np.nan
    for _, index in out.groupby(["family", "contrast"]).groups.items():
        free = [i for i in index if not out.loc[i, "constructed"]]
        out.loc[free, "q"] = stats.benjamini_hochberg(out.loc[free, "wilcoxon_p"].to_numpy())
    out["significant"] = out["q"] < 0.05
    return out


def arm_summary(rows, cells, cell_ids=None, classifiers=stats.PRIMARY_CLASSIFIERS):
    """Mean and standard error of each arm's AP and geometry metrics per cell."""
    if cell_ids is not None:
        rows = rows[rows["cell"].isin(cell_ids)]
    scores = stats.replicate_scores(rows, classifiers)
    long = scores.stack().rename("ap").reset_index()
    summary = long.groupby(["cell", "arm"])["ap"].agg(["mean", "std", "count"])
    summary["se"] = summary["std"] / np.sqrt(summary["count"])
    summary = summary.rename(columns=dict(mean="ap", std="ap_sd", count="n", se="ap_se"))
    geometry = [
        "intrusion_rate",
        "manifold_distance_over_sigma",
        "coverage_gain",
        "support_precision",
        "support_recall",
        "spread_nearest",
        "dimension_accuracy",
        "path_simplex",
        "path_segment",
        "path_duplicate",
        "acceptance_rate",
        "seconds_resample",
    ]
    present = [column for column in geometry if column in rows.columns]
    first = rows.drop_duplicates(["cell", "rep", "arm"])
    summary = summary.join(first.groupby(["cell", "arm"])[present].mean())
    summary = summary.reset_index().merge(cells[["cell", "family", "bayes_ap"]], on="cell")
    summary["bayes_regret"] = summary["bayes_ap"] - summary["ap"]
    return summary


def by_classifier(rows, cells, contrasts=("P1", "P7"), classifiers=None):
    """The same contrasts for each classifier separately (secondary)."""
    names = classifiers or sorted(set(rows["classifier"]) - {"sampler_only"})
    parts = []
    for name in names:
        table = differences(rows, classifiers=(name,))
        table = table[[c for c in contrasts if c in table.columns]]
        parts.append(summarize(table, level=0.95).assign(classifier=name))
    return pd.concat(parts).merge(cells[["cell", "family"]], on="cell")


def paired_metric(rows, arm, reference, column, level=0.95):
    """Paired per-replicate difference of a sampler-level column between two arms."""
    values = stats.arm_values(rows, column)
    if arm not in values.columns or reference not in values.columns:
        return pd.DataFrame()
    delta = (values[arm] - values[reference]).rename("delta").to_frame()
    out = summarize(delta, level=level).drop(columns=["verdict", "contrast"])
    means = values.groupby(level="cell")[[arm, reference]].mean()
    return out.merge(means.reset_index(), on="cell")


def spread_tables(rows, cells, cell_ids, classifiers=stats.PRIMARY_CLASSIFIERS):
    """The SMOTE spread-AP curve and the overlaid arms for the given cells."""
    rows = rows[rows["cell"].isin(cell_ids)]
    scores = stats.replicate_scores(rows, classifiers)
    spreads = stats.arm_values(rows, "spread_nearest")
    curve, points = [], []
    for cell in cell_ids:
        if cell not in scores.index.get_level_values("cell"):
            continue
        s, x = scores.xs(cell, level="cell"), spreads.xs(cell, level="cell")
        for arm in stats.SPREAD_CURVE:
            if arm in s.columns:
                curve.append(dict(cell=cell, arm=arm, spread=x[arm].mean(), ap=s[arm].mean()))
        for arm in ("G3A2", "G0A2", "G3A0"):
            if arm in s.columns:
                low, high = stats.bca_interval(s[arm])
                points.append(
                    dict(
                        cell=cell,
                        arm=arm,
                        spread=x[arm].mean(),
                        ap=s[arm].mean(),
                        ap_low=low,
                        ap_high=high,
                    )
                )
    return pd.DataFrame(curve), pd.DataFrame(points)


def path_table(rows, cells, arm="G3A2"):
    """Mean generation-path shares of one arm per cell."""
    first = rows[rows["arm"] == arm].drop_duplicates(["cell", "rep"])
    columns = ["path_simplex", "path_segment", "path_duplicate", "path_skipped"]
    table = first.groupby("cell")[[*columns, "dimension_mean", "acceptance_rate"]].mean()
    return table.reset_index().merge(cells, on="cell")


def failures(rows):
    bad = rows[rows["status"] != "ok"]
    if not len(bad):
        return pd.DataFrame(columns=["cell", "arm", "classifier", "error", "rows"])
    return bad.groupby(["cell", "arm", "classifier", "error"]).size().rename("rows").reset_index()
