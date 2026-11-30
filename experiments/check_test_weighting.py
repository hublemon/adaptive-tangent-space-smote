"""python -m experiments.check_test_weighting

Check that scoring on a test sample with fewer, up-weighted negatives estimates
the same average precision as the full test sample at the true class ratio.

For each replicate one test sample with 2,000 positives and 2,000 x IR
negatives is drawn. Every model is scored twice on it: on all rows, and on the
positives plus the first ``negatives_per_positive`` x 2,000 negatives, each
negative weighted by ``IR / negatives_per_positive``. The two estimates target
the same population quantity; the check reports how far they differ, for
single arms and for the paired difference between two arms.

The datasets use the pilot seed, not the seed of the main experiment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ats_smote.bench import make_dgp

from .arms import get_arms, make_classifier
from .common import stable_seed

ARMS = ("none", "G0A2", "G3A2")
CLASSIFIERS = ("knn", "rf", "hgb")
POSITIVES = 2000


def one_replicate(family, rep, per_positive, n_min=40, imbalance=20):
    seed = stable_seed("test-weighting", family, rep)
    rows = []
    with threadpool_limits(limits=1):
        dgp = make_dgp(family, seed=seed)
        rng = np.random.default_rng(seed + 1)
        X, y = dgp.sample(n_min, n_min * imbalance, rng)
        positives = dgp.sample_minority(POSITIVES, rng)
        negatives = dgp.sample_majority(POSITIVES * imbalance, rng)
        scaler = StandardScaler().fit(X)
        X = scaler.transform(X)
        X_test = scaler.transform(np.vstack([positives, negatives]))
        y_test = np.r_[np.ones(POSITIVES, dtype=int), np.zeros(len(negatives), dtype=int)]
        kept = np.r_[np.arange(POSITIVES), POSITIVES + np.arange(POSITIVES * per_positive)]
        weight = np.where(y_test[kept] == 1, 1.0, imbalance / per_positive)
        for arm in get_arms(list(ARMS)):
            sampler = arm.build(seed % (2**31 - 1))
            X_fit, y_fit = (X, y) if sampler is None else sampler.fit_resample(X, y)
            for name in CLASSIFIERS:
                model = make_classifier(name, 0).fit(X_fit, y_fit)
                score = model.predict_proba(X_test)[:, 1]
                rows.append(
                    dict(
                        family=family,
                        rep=rep,
                        arm=arm.name,
                        classifier=name,
                        ap_full=average_precision_score(y_test, score),
                        ap_weighted=average_precision_score(
                            y_test[kept], score[kept], sample_weight=weight
                        ),
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=Path("results/v0.2/test_weighting"))
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--negatives-per-positive", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    tasks = [(family, rep) for family in ("S1", "S2") for rep in range(args.replicates)]
    parts = Parallel(n_jobs=args.jobs)(
        delayed(one_replicate)(family, rep, args.negatives_per_positive) for family, rep in tasks
    )
    rows = pd.DataFrame([row for part in parts for row in part])
    args.output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output / "rows.csv", index=False)
    error = rows["ap_weighted"] - rows["ap_full"]
    wide = rows.groupby(["family", "rep", "arm"])[["ap_full", "ap_weighted"]].mean().unstack("arm")
    paired_full = wide["ap_full"]["G3A2"] - wide["ap_full"]["G0A2"]
    paired_weighted = wide["ap_weighted"]["G3A2"] - wide["ap_weighted"]["G0A2"]
    summary = dict(
        negatives_per_positive=args.negatives_per_positive,
        replicates=args.replicates,
        single_arm=dict(
            mean_error=float(error.mean()),
            sd_error=float(error.std(ddof=1)),
            max_abs_error=float(error.abs().max()),
            correlation=float(np.corrcoef(rows["ap_full"], rows["ap_weighted"])[0, 1]),
        ),
        paired_difference=dict(
            mean_error=float((paired_weighted - paired_full).mean()),
            sd_error=float((paired_weighted - paired_full).std(ddof=1)),
            max_abs_error=float((paired_weighted - paired_full).abs().max()),
            sd_of_difference_full=float(paired_full.std(ddof=1)),
            sd_of_difference_weighted=float(paired_weighted.std(ddof=1)),
        ),
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
