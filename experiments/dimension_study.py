"""python -m experiments.dimension_study

Choose the default local-dimension estimator by accuracy on data whose
intrinsic dimension is known, as docs/DESIGN_v0.2.md prescribes. No classifier
is trained and no performance metric is computed.

Selection rule, fixed before running:

- selection cells: families S1 and S2, r in {1, 2, 3}, n_min in {40, 80, 160},
  D = 10, sigma = 0.05, imbalance ratio 20; 30 independent datasets per cell;
- score of an estimator: mean over the 18 cells of the share of anchors whose
  selected dimension equals r (sampler defaults otherwise: max_dim = 3,
  k_dim = 8, training-sample standardisation);
- the estimator with the highest score becomes the default; "variance" is kept
  when it is within 0.01 of the best.

Cells outside the selection set are reported for context only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ats_smote import AdaptiveTangentSpaceSMOTE
from ats_smote.bench import make_dgp

from .common import stable_seed

ESTIMATORS = ("variance", "gap", "mle")
SELECTION = [
    dict(family=family, r=r, n_min=n_min, D=10, sigma=0.05)
    for family in ("S1", "S2")
    for r in (1, 2, 3)
    for n_min in (40, 80, 160)
]
CONTEXT = [
    dict(family=family, r=2, n_min=40, D=D, sigma=sigma)
    for family in ("S1", "S2")
    for D, sigma in [
        (10, 0.0),
        (10, 0.02),
        (10, 0.1),
        (10, 0.2),
        (3, 0.05),
        (30, 0.05),
        (100, 0.05),
    ]
] + [dict(family=family, r=2, n_min=20, D=10, sigma=0.05) for family in ("S1", "S2")]


def run_cell(cell, selection, replicates, imbalance=20):
    rows = []
    with threadpool_limits(limits=1):
        for rep in range(replicates):
            seed = stable_seed("dimension-study", sorted(cell.items()), rep)
            dgp = make_dgp(cell["family"], r=cell["r"], D=cell["D"], sigma=cell["sigma"], seed=seed)
            X, y = dgp.sample(
                cell["n_min"], cell["n_min"] * imbalance, np.random.default_rng(seed + 1)
            )
            X = StandardScaler().fit_transform(X)
            for estimator in ESTIMATORS:
                sampler = AdaptiveTangentSpaceSMOTE(
                    dim_estimator=estimator,
                    acceptance="none",
                    sampling_strategy={1: cell["n_min"] + 1},
                    store_metadata=False,
                    random_state=0,
                )
                sampler.fit_resample(X, y)
                found = sampler.local_dimensions_
                rows.append(
                    dict(
                        cell,
                        selection=selection,
                        rep=rep,
                        estimator=estimator,
                        accuracy=float(np.mean(found == cell["r"])),
                        mean_dimension=float(np.mean(found)),
                        **{f"share_{d}": float(np.mean(found == d)) for d in (1, 2, 3)},
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=Path("results/v0.2/dimension_study"))
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    tasks = [(cell, True) for cell in SELECTION] + [(cell, False) for cell in CONTEXT]
    results = Parallel(n_jobs=args.jobs)(
        delayed(run_cell)(cell, selection, args.replicates) for cell, selection in tasks
    )
    rows = pd.DataFrame([row for part in results for row in part])
    args.output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output / "rows.csv", index=False)
    keys = ["selection", "family", "r", "n_min", "D", "sigma"]
    table = rows.groupby([*keys, "estimator"])["accuracy"].mean().unstack("estimator")
    table = table.sort_index(ascending=[False, True, True, True, True, True])
    table.round(4).to_csv(args.output / "accuracy_by_cell.csv")
    cell_means = rows[rows["selection"]].groupby([*keys, "estimator"])["accuracy"].mean()
    score = cell_means.groupby("estimator").mean()
    best = score.idxmax()
    chosen = "variance" if score["variance"] >= score[best] - 0.01 else best
    summary = dict(
        rule=(
            "highest mean accuracy over the 18 selection cells; "
            "'variance' kept if within 0.01 of the best"
        ),
        replicates=args.replicates,
        score={name: float(value) for name, value in score.items()},
        chosen=chosen,
    )
    (args.output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(table.round(3).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
