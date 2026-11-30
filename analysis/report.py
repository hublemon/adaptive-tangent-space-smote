"""python -m analysis.report {synthetic,real,cost,all}

Rebuild every table and figure of the v0.2 report from the raw rows.

Inputs: ``results/v0.2/main``, ``results/v0.2/real`` and ``results/v0.2/cost``.
Outputs: ``results/v0.2/tables/*.csv`` and ``results/v0.2/figures/*.png``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures, stats, synthetic

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "v0.2"
CONTRAST_LABELS = {
    name: f"{arm} − {'SMOTE at matched spread' if ref == stats.MATCHED else ref}"
    for name, (arm, ref, _) in stats.CONTRASTS.items()
}
ARM_LABELS = {
    "G3A2": "G3·A2 tangent simplex + rules (default)",
    "G0A2": "G0·A2 segments + rules",
    "G3A0": "G3·A0 tangent simplex, no rules",
    "G3A1": "G3·A1 contract + majority",
    "G3A3": "G3·A3 + clique",
    "G0A0": "G0·A0 = SMOTE",
    "smote": "SMOTE",
}


def has_design(cells, name):
    return cells["designs"].str.split(";").apply(lambda names: name in names)


def write(table, name, tables):
    tables.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables / f"{name}.csv", index=False)
    return table


# ------------------------------------------------------------------- synthetic


def build_synthetic(base=BASE):
    rows, cells = synthetic.load(base / "main")
    tables, figs = base / "tables", base / "figures"
    modelled = rows[rows["classifier"] != "sampler_only"]
    out = {}

    primary = write(synthetic.primary_family(modelled, cells), "primary_family", tables)
    out["primary"] = primary
    figures.contrast_forest(
        primary.assign(
            panel=primary["family"] + " centre",
            label=primary["contrast"].map(CONTRAST_LABELS),
        ),
        figs / "primary_contrasts.png",
        "Pre-specified contrasts at the S1 and S2 centres (60 independent datasets each)",
    )

    centre_ids = cells.loc[synthetic.is_centre(cells), "cell"]
    centres = synthetic.cell_contrasts(modelled[modelled["cell"].isin(centre_ids)], cells)
    centres = centres[centres["cell"].isin(centre_ids)]
    out["centres"] = write(centres, "centre_contrasts", tables)
    out["arms"] = write(
        synthetic.arm_summary(modelled, cells, set(centre_ids)), "arms_at_centres", tables
    )

    grid = synthetic.cell_contrasts(modelled, cells, "grid_nmin_r")
    grid["predicted_gain"] = grid["r"].isin([2, 3]) & (grid["n_min"] >= 10 * grid["r"])
    out["grid"] = write(grid, "grid_nmin_r", tables)
    for name in ("P1", "P7"):
        part = grid[grid["contrast"] == name].assign(constructed=lambda t: t["constructed"] != "")
        if len(part):
            figures.phase_diagram(
                part,
                figs / f"phase_diagram_{name}.png",
                f"{name}: {CONTRAST_LABELS[name]}, mean paired ΔAP "
                "(30 independent datasets per cell, 60 at the centre)",
                bar_label="mean paired ΔAP (blue: first arm better)",
                x_label="training minority rows (n_min)",
                y_label="intrinsic dimension r",
            )

    sweep = synthetic.cell_contrasts(modelled, cells, "sweep_S1")
    out["sweep"] = write(sweep, "sweep_S1", tables)
    others = cells[
        has_design(cells, "sweep_patches")
        | has_design(cells, "sweep_curvature")
        | has_design(cells, "sweep_rho_obs")
        | has_design(cells, "family_centres")
    ]
    out["other_sweeps"] = write(
        synthetic.cell_contrasts(modelled[modelled["cell"].isin(others["cell"])], others),
        "sweep_other_families",
        tables,
    )
    out["by_classifier"] = write(
        synthetic.by_classifier(modelled[modelled["cell"].isin(centre_ids)], cells),
        "centre_contrasts_by_classifier",
        tables,
    )

    # Secondary metrics at the centres: descriptive 95% intervals, no ROPE verdict.
    secondary = []
    at_centres = modelled[modelled["cell"].isin(centre_ids)]
    for metric in ("roc_auc", "recall_fpr01", "recall_fpr05", "brier", "ece", "recall_default"):
        if metric not in at_centres.columns:
            continue
        table = synthetic.differences(at_centres, metric=metric)[["P1", "A2_vs_A0", "vs_none"]]
        part = synthetic.summarize(table, level=0.95).drop(columns="verdict")
        secondary.append(part.assign(metric=metric))
    if secondary:
        secondary = pd.concat(secondary).merge(cells[["cell", "family"]], on="cell")
        out["secondary"] = write(secondary, "centre_secondary_metrics", tables)

    curve, points = synthetic.spread_tables(modelled, cells, list(centre_ids))
    if len(curve):
        family = cells.set_index("cell")["family"]
        curve["panel"], points["panel"] = curve["cell"].map(family), points["cell"].map(family)
        write(curve, "spread_curve", tables)
        write(points, "spread_points", tables)
        figures.spread_curve(
            curve,
            points.assign(arm=points["arm"].map(ARM_LABELS)),
            figs / "spread_curve.png",
            "AP against the spread of synthetic rows at the family centres",
        )

    # H3: intrusion under a partly observed boundary (S4).
    s4 = cells[cells["family"] == "S4"]
    s4_rows = rows[rows["cell"].isin(s4["cell"])]
    first = s4_rows.drop_duplicates(["cell", "rep", "arm"])
    intrusion = (
        first.groupby(["cell", "arm"])
        .agg(
            intrusion_rate=("intrusion_rate", "mean"),
            intrusion_se=("intrusion_rate", "sem"),
            intrusion_train=("intrusion_train", "mean"),
            n=("intrusion_rate", "count"),
        )
        .reset_index()
        .merge(s4[["cell", "rho_obs", "n_min"]], on="cell")
    )
    out["intrusion"] = write(intrusion, "s4_intrusion_by_arm", tables)
    support = synthetic.paired_metric(s4_rows, "G3A2", "G3A1", "intrusion_rate")
    if len(support):
        support = support.merge(s4[["cell", "rho_obs", "n_min"]], on="cell")
        support["constructed"] = support["n_min"] < synthetic.GUARD_MINORITY
        free = ~support["constructed"]
        support["q"] = np.nan
        support.loc[free, "q"] = stats.benjamini_hochberg(support.loc[free, "wilcoxon_p"])
        out["h3"] = write(support, "s4_support_rule_intrusion", tables)
    shown = intrusion[
        (intrusion["n_min"] == 40) & intrusion["arm"].isin(["G3A0", "G3A1", "G3A2", "G0A2", "G0A0"])
    ].assign(
        low=lambda t: (t["intrusion_rate"] - 1.96 * t["intrusion_se"]).clip(lower=0),
        high=lambda t: t["intrusion_rate"] + 1.96 * t["intrusion_se"],
    )
    if len(shown):
        order = ["G3A0", "G3A1", "G3A2", "G0A2", "G0A0"]
        shown = shown.set_index("arm").loc[[a for a in order if a in set(shown["arm"])]]
        figures.series_lines(
            shown.reset_index(),
            figs / "intrusion_rho_obs.png",
            "S4: share of synthetic rows intruding into the true majority support (n_min = 40)",
            x="rho_obs",
            y="intrusion_rate",
            series="arm",
            low="low",
            high="high",
            x_label="rate at which training observes the interior majority (ρ_obs)",
            y_label="intrusion rate",
            labels=ARM_LABELS,
            note="Bands: mean ± 1.96 standard errors over 30 datasets.",
        )

    # H2': distance to the true manifold, noise x curvature (S2cap, no classifier).
    cap = cells[has_design(cells, "grid_sigma_curvature")]
    cap_rows = rows[rows["cell"].isin(cap["cell"])]
    distance = synthetic.paired_metric(cap_rows, "G3A2", "G2A2", "manifold_distance")
    if len(distance):
        distance = distance.merge(cap[["cell", "sigma", "radius"]], on="cell")
        distance["curvature"] = 1 / distance["radius"]
        distance["q"] = stats.benjamini_hochberg(distance["wilcoxon_p"])
        distance["sign"] = np.select(
            [distance["ci_high"] < 0, distance["ci_low"] > 0], ["closer", "farther"], "unclear"
        )
        out["h2prime"] = write(distance, "s2cap_projection_manifold_distance", tables)
        figures.phase_diagram(
            distance.assign(
                family="S2cap (unit-area cap, r = 2, D = 10, n_min = 40)",
                constructed=False,
                significant=distance["q"] < 0.05,
                verdict=distance["sign"],
            ),
            figs / "projection_manifold_distance.png",
            "Distance to the true manifold: tangent projection (G3·A2) − ambient simplex (G2·A2)",
            x="sigma",
            y="curvature",
            x_label="normal noise σ⊥",
            y_label="curvature 1/R",
            bar_label="mean paired difference in distance (red: projection closer)",
            marks={"closer": "closer", "farther": "farther", "unclear": "·"},
            note="closer / farther: the 95% interval excludes zero.   * FDR q < 0.05",
        )

    paths = synthetic.path_table(rows, cells)
    out["paths"] = write(paths, "paths_G3A2", tables)
    grid_paths = paths[has_design(paths, "grid_nmin_r") & (paths["r"] == 2)]
    if len(grid_paths):
        figures.stacked_shares(
            grid_paths,
            figs / "path_composition.png",
            "Generation paths of the default sampler (G3·A2) at r = 2",
            category="n_min",
            parts=["path_simplex", "path_segment", "path_duplicate"],
            labels=["simplex (r ≥ 2)", "segment", "duplicate"],
            panel="family",
            x_label="training minority rows (n_min)",
        )

    first = rows[rows["arm"] == "G3A2"].drop_duplicates(["cell", "rep"])
    accuracy = (
        first.groupby("cell")[["dimension_accuracy", "dimension_mean"]]
        .mean()
        .reset_index()
        .merge(cells, on="cell")
    )
    out["dimension"] = write(accuracy, "dimension_accuracy_G3A2", tables)
    out["failures"] = write(synthetic.failures(rows), "failures_synthetic", tables)
    out["counts"] = dict(
        rows=len(rows),
        cells=int(cells["cell"].nunique()),
        failed=int((rows["status"] != "ok").sum()),
        commits=sorted(rows["git_commit"].dropna().unique().tolist()),
        preregistration=sorted(rows["preregistration_sha256"].dropna().unique().tolist()),
    )
    (tables / "synthetic_provenance.json").write_text(json.dumps(out["counts"], indent=2) + "\n")
    return out


def hypothesis_h2(grid):
    """Apply the registered H2 rule to the (n_min, r) grid, per family."""
    result = {}
    p1 = grid[(grid["contrast"] == "P1") & (grid["constructed"] == "")]
    for family, part in p1.groupby("family"):
        region = part[part["predicted_gain"]]
        line = part[part["r"] == 1]
        gains = int(((region["verdict"] == "gain") & region["significant"]).sum())
        harms = int((region["verdict"] == "harm").sum())
        supported = (
            gains * 2 >= len(region)
            and harms == 0
            and bool((line["verdict"] == "equivalent").all())
        )
        rejected = (
            int((region["verdict"] == "gain").sum()) == 0
            or harms > 0
            or bool((line["verdict"] == "gain").any())
        )
        result[family] = dict(
            region_cells=len(region),
            region_gain=gains,
            region_harm=harms,
            region_verdicts=region["verdict"].value_counts().to_dict(),
            r1_verdicts=line["verdict"].value_counts().to_dict(),
            gain_outside_region=int((part.loc[~part["predicted_gain"], "verdict"] == "gain").sum()),
            outcome="supported" if supported else "rejected" if rejected else "undetermined",
        )
    return result


def result_types(primary, centres):
    """Which of the registered result types A-D apply."""
    p1 = primary[primary["contrast"] == "P1"].set_index("family")["verdict"]
    p7 = primary[primary["contrast"] == "P7"].set_index("family")["verdict"]
    extra = centres[centres["family"].isin(["S1", "S2"])].set_index(["family", "contrast"])
    rules = extra.xs("rules", level="contrast")["verdict"]
    smote = extra.xs("A2_vs_A0", level="contrast")["verdict"]
    return dict(
        P1=p1.to_dict(),
        P7=p7.to_dict(),
        rules=rules.to_dict(),
        vs_smote=smote.to_dict(),
        B=bool((p1 == "equivalent").all() and (rules == "gain").any()),
        C=bool(((smote == "gain") & (p7.reindex(smote.index) != "gain")).any()),
        D=bool((p1 == "harm").any() and not (p1 == "gain").any()),
        A_needs_H2=bool((p1 == "gain").any()),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", choices=["synthetic", "real", "cost", "all"])
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args(argv)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    if args.part in ("synthetic", "all"):
        out = build_synthetic(args.base)
        columns = [
            "family",
            "contrast",
            "n",
            "mean",
            "sd",
            "ci_low",
            "ci_high",
            "verdict",
            "holm_p",
        ]
        print(out["primary"][columns].round(4).to_string(index=False))
        print(json.dumps(hypothesis_h2(out["grid"]), indent=2))
        print(json.dumps(result_types(out["primary"], out["centres"]), indent=2))
    if args.part in ("real", "all"):
        from . import real

        real.build(args.base)
    if args.part in ("cost", "all"):
        from . import cost

        cost.build(args.base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
