"""python -m experiments.stage1_gate

Stage 1 sanity gate of docs/DESIGN_v0.2.md: on the v0.1 sparse annulus, the
v0.2 generator forced to planes without any filter (arm G1·A0, small-class
protection switched off through ``k_dim=3``) must intrude into the true
majority support far less than the v0.1 generator without its boundary check.

The protocol is the v0.1 benchmark's: five seeds x three stratified folds,
scaling fitted on the training fold, intrusion measured in original units.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ats_smote import AdaptiveTangentSpaceSMOTE

from .datasets import annulus, support_metrics
from .legacy_v01 import AdaptiveTangentSpaceSMOTE as LegacySampler

G1 = dict(projection="ambient", dim_estimator="fixed", max_dim=2, k_dim=3)


def samplers(seed):
    return {
        "v0.1 ats_no_boundary": LegacySampler(random_state=seed, check_boundary=False),
        "smote": SMOTE(random_state=seed),
        "v0.2 G1·A0 (forced planes, no filter)": AdaptiveTangentSpaceSMOTE(
            random_state=seed, acceptance="none", **G1
        ),
        "v0.2 G1·A1 (contract + majority)": AdaptiveTangentSpaceSMOTE(
            random_state=seed, acceptance=("contract", "majority"), **G1
        ),
        "v0.2 G1·A2 (contract + majority + support)": AdaptiveTangentSpaceSMOTE(
            random_state=seed, **G1
        ),
        "v0.2 default (segments: 8 minority rows)": AdaptiveTangentSpaceSMOTE(random_state=seed),
    }


def run(seeds=range(5)):
    X, y = annulus(n_minority=12)
    rates, generated, reasons = {}, {}, {}
    for seed in seeds:
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        for train, _ in folds.split(X, y):
            scaler = StandardScaler().fit(X[train])
            X_train, y_train = scaler.transform(X[train]), y[train]
            for name, sampler in samplers(seed).items():
                resampled, _ = sampler.fit_resample(X_train, y_train)
                synthetic = scaler.inverse_transform(resampled[len(X_train) :])
                rates.setdefault(name, []).append(
                    support_metrics("annulus", synthetic)["intrusion_rate"]
                )
                generated.setdefault(name, []).append(len(synthetic))
                diagnostics = getattr(sampler, "diagnostics_", {})
                for reason, count in diagnostics.get("geometry_reasons", {}).items():
                    key = reasons.setdefault(name, {})
                    key[reason] = key.get(reason, 0) + count
    rows = [
        dict(
            method=name,
            intrusion_rate_mean=float(np.mean(values)),
            intrusion_rate_std=float(np.std(values, ddof=1)),
            splits=len(values),
            generated_per_split=float(np.mean(generated[name])),
            geometry_reasons=reasons.get(name, {}),
        )
        for name, values in rates.items()
    ]
    return dict(
        dataset="annulus_sparse (12 minority rows, 8 per training fold)",
        protocol="5 seeds x 3 stratified folds, training-fold scaling",
        train_minority=int(y.sum() * 2 / 3),
        methods=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.2/stage1_gate.json"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for row in result["methods"]:
        print(
            f"{row['method']:44s} intrusion {row['intrusion_rate_mean']:.3f} "
            f"± {row['intrusion_rate_std']:.3f}  {row['geometry_reasons']}"
        )
