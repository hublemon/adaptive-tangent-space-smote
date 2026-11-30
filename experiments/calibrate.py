"""python -m experiments.calibrate

Find, for each benchmark family, the separation ``delta`` at which the
Bayes-optimal average precision is about 0.8 at the centre point (r = 2,
sigma = 0.05, imbalance ratio 20). The Bayes score depends on neither the
ambient dimension nor the training size, so it is evaluated in D = r + 1.

Only the true distribution is used: no sampler or classifier is involved.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from ats_smote.bench import FAMILIES, make_dgp

CENTRE = dict(r=2, sigma=0.05)
IMBALANCE = 20


def bayes_ap(family, delta, n_positive, seed=0, **options):
    dgp = make_dgp(family, D=CENTRE["r"] + 1, delta=delta, seed=seed, **CENTRE, **options)
    X, y = dgp.sample(
        n_positive, n_positive * IMBALANCE, np.random.default_rng(seed + 1), split="test"
    )
    return float(average_precision_score(y, dgp.bayes_score(X, 1 / (1 + IMBALANCE))))


def calibrate(family, target=0.8, tolerance=0.002, n_positive=5000, steps=16):
    low, high = 0.02, 0.6
    history = []
    for _ in range(steps):
        delta = 0.5 * (low + high)
        value = bayes_ap(family, delta, n_positive)
        history.append((delta, value))
        if abs(value - target) < tolerance:
            break
        low, high = (delta, high) if value < target else (low, delta)
    delta = round(history[-1][0], 3)
    # Report the rounded value on fresh draws.
    check = [bayes_ap(family, delta, n_positive, seed=s) for s in (11, 12, 13)]
    return dict(
        family=family,
        delta=delta,
        bayes_ap_mean=float(np.mean(check)),
        bayes_ap_sd=float(np.std(check, ddof=1)),
        search=[dict(delta=d, bayes_ap=v) for d, v in history],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.2/calibration.json"))
    args = parser.parse_args()
    result = dict(target=0.8, centre=dict(CENTRE, imbalance_ratio=IMBALANCE), families=[])
    for family in FAMILIES:
        row = calibrate(family)
        result["families"].append(row)
        print(
            f"{family:6s} delta={row['delta']:.3f}  Bayes AP {row['bayes_ap_mean']:.3f}"
            f" ± {row['bayes_ap_sd']:.3f}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
