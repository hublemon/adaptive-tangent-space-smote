"""Tables and figures of the cost measurements (time, memory, scaling)."""

import json

import numpy as np
import pandas as pd

from . import figures

SHOWN = [
    "smote",
    "G3A2",
    "G0A2",
    "ats_v01",
    "geometric_smote",
    "simplicial_smote",
    "loras",
    "smote_enn",
]
LABELS = {
    "smote": "SMOTE",
    "G3A2": "ATS v0.2 (default)",
    "G0A2": "ATS v0.2 segments + rules",
    "G3A0": "ATS v0.2 no rules",
    "G3A2_kd_tree": "ATS v0.2, kd-tree",
    "G3A2_brute": "ATS v0.2, brute force",
    "ats_v01": "ATS v0.1",
    "geometric_smote": "Geometric SMOTE",
    "simplicial_smote": "Simplicial SMOTE (re-impl.)",
    "loras": "LoRAS",
    "smote_enn": "SMOTE-ENN",
    "borderline_smote": "Borderline-SMOTE",
}
LIMIT = 600.0


def ratio(summary, data, n, numerator, denominator):
    """Time ratio at one size; a timed-out numerator gives a lower bound."""
    part = summary[(summary["data"] == data) & (summary["n"] == n) & (summary["axis"] == "n")]
    part = part.set_index("method")
    if numerator not in part.index or denominator not in part.index:
        return dict(value=None, note="not measured")
    top, bottom = part.loc[numerator], part.loc[denominator]
    if bottom["status"] != "ok":
        return dict(value=None, note=f"{denominator} {bottom['status']}")
    if top["status"] != "ok":
        return dict(
            value=float(LIMIT / bottom["seconds"]),
            note=f"lower bound: {numerator} {top['status']} at {LIMIT:.0f} s",
        )
    return dict(value=float(top["seconds"] / bottom["seconds"]), note="")


def common_range_slopes(summary, data, first="G3A2", second="smote"):
    """Log-log slopes of two methods over the sizes both completed, and their difference."""
    part = summary[
        (summary["data"] == data) & (summary["axis"] == "n") & (summary["status"] == "ok")
    ]
    wide = part.pivot_table(index="n", columns="method", values="seconds", aggfunc="first")
    if first not in wide.columns or second not in wide.columns:
        return None
    both = wide[[first, second]].dropna()
    if len(both) < 2:
        return None
    fit = {
        name: float(np.polyfit(np.log(both.index.to_numpy(float)), np.log(both[name]), 1)[0])
        for name in (first, second)
    }
    return dict(
        sizes=[int(n) for n in both.index],
        **fit,
        difference=fit[first] - fit[second],
    )


def build(base):
    directory = base / "cost"
    summary = pd.read_csv(directory / "summary.csv")
    slopes = pd.read_csv(directory / "slopes.csv")
    tables, figs = base / "tables", base / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    summary.assign(label=summary["method"].map(LABELS)).to_csv(
        tables / "cost_summary.csv", index=False
    )
    slopes.assign(label=slopes["method"].map(LABELS)).to_csv(
        tables / "cost_slopes.csv", index=False
    )

    result = dict(limit_seconds=LIMIT, ratios={}, slopes={})
    for data in sorted(summary["data"].unique()):
        result["ratios"][data] = {
            f"n={n}": dict(
                v02_over_smote=ratio(summary, data, n, "G3A2", "smote"),
                v01_over_v02=ratio(summary, data, n, "ats_v01", "G3A2"),
                segments_over_smote=ratio(summary, data, n, "G0A2", "smote"),
            )
            for n in sorted(summary.loc[summary["axis"] == "n", "n"].unique())
        }
        part = slopes[slopes["data"] == data].set_index("method")["slope"]
        result["slopes"][data] = {
            method: float(value) for method, value in part.items() if np.isfinite(value)
        }
        # Slopes are only comparable over sizes that both methods completed.
        result["slopes"][data]["common_range"] = common_range_slopes(summary, data)
    (tables / "cost_h4.json").write_text(json.dumps(result, indent=2) + "\n")

    ok = summary[summary["status"] == "ok"]
    scaling = ok[(ok["axis"] == "n") & ok["method"].isin(SHOWN)].copy()
    scaling["method"] = pd.Categorical(scaling["method"], SHOWN, ordered=True)
    scaling = scaling.sort_values(["method", "n"])
    scaling["panel"] = scaling["data"].map(
        {"S1": "S1 patch in 16 features", "blobs": "Gaussian blobs, 16 features"}
    )
    figures.series_lines(
        scaling.assign(method=scaling["method"].astype(str)),
        figs / "cost_scaling.png",
        "fit_resample time against the number of rows (median, single thread, IR = 20)",
        x="n",
        y="seconds",
        series="method",
        x_label="rows n",
        y_label="seconds",
        panel="panel",
        categorical_x=False,
        logx=True,
        logy=True,
        labels=LABELS,
    )
    by_d = ok[
        (ok["axis"] == "d")
        & ok["method"].isin(["smote", "G3A2", "G3A2_kd_tree", "G3A2_brute", "G0A2"])
    ]
    if len(by_d):
        order = ["smote", "G3A2", "G3A2_kd_tree", "G3A2_brute", "G0A2"]
        by_d = by_d.assign(method=pd.Categorical(by_d["method"], order, ordered=True))
        by_d = by_d.sort_values(["method", "d"]).assign(method=lambda t: t["method"].astype(str))
        figures.series_lines(
            by_d,
            figs / "cost_dimension.png",
            "fit_resample time against the number of features (n = 10,000, median)",
            x="d",
            y="seconds",
            series="method",
            x_label="features d",
            y_label="seconds",
            categorical_x=False,
            logx=True,
            logy=True,
            labels=LABELS,
        )
    stages = [c for c in summary.columns if c.startswith("stage_") and c != "stage_total"]
    breakdown = ok[ok["method"].isin(["G3A2", "G0A2", "G3A0"]) & (ok["axis"] == "n")]
    breakdown[
        ["method", "data", "n", "seconds", *stages, "rss_growth_mb", "tracemalloc_peak_mb"]
    ].to_csv(tables / "cost_stage_breakdown.csv", index=False)

    arms_path = tables / "arms_at_centres.csv"
    if arms_path.exists():
        arms = pd.read_csv(arms_path)
        centre = arms[(arms["family"] == "S1") & arms["seconds_resample"].notna()]
        centre = centre[~centre["arm"].str.contains("ratio|skip|spread")]
        if len(centre):
            figures.labelled_scatter(
                centre,
                figs / "cost_performance.png",
                "Resampling time and AP at the S1 centre (mean of 60 datasets)",
                x="seconds_resample",
                y="ap",
                label="arm",
                x_label="fit_resample seconds (840 training rows, log scale)",
                y_label="AP (mean of kNN, RF, HGB)",
                highlight=[arm for arm in centre["arm"] if arm.startswith("G")],
                annotate={"G0A0", "G3A0", "G0A2", "G3A2"}
                | {arm for arm in centre["arm"] if not arm.startswith("G")},
                note=(
                    "All 24 G x A arms are drawn; four are named. "
                    "G0A0 is SMOTE in distribution, G3A2 the default."
                ),
            )
    print(json.dumps(result, indent=2))
    return result
