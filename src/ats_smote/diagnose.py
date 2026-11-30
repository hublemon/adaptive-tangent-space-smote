"""Look at a dataset before resampling it.

:func:`diagnose` reports the quantities that the v0.2 experiments relate to
the behaviour of the sampler: class sizes, local and global intrinsic
dimension of the minority class, the Napierala-Stefanowski types of minority
rows, class overlap, feature discreteness, the generation paths the sampler
would take, and whether the data meet the conditions of ``USAGE_RULE``.

The report describes the supplied rows only. Fit it on training data.
"""

from collections import Counter

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .sampler import AdaptiveTangentSpaceSMOTE
from .validation import validate_data

MINORITY_TYPES = ("safe", "borderline", "rare", "outlier")

# Conditions under which the synthetic phase diagram favours tangent simplices
# over segments with the same rules (contrast P1). Written from the synthetic
# results before any real-data result was produced; see docs/WHEN_TO_USE.md.
#
# In the registered (n_min, r) grid no cell showed a gain: all 40 cells of
# families S1 and S2 were "equivalent" or "undetermined" against the ROPE of
# +/- 0.005 AP, and the largest mean difference was +0.0044. The registered
# consequence is a rule without conditions: no dataset is expected to gain.
USAGE_RULE = dict(
    source=(
        "results/v0.2/tables/grid_nmin_r.csv, contrast P1 (G3A2 - G0A2): "
        "no cell of the (n_min, r) grid shows a gain"
    ),
    conditions={},
    when_met="no gain",
    otherwise="no gain",
)


def standardize(X):
    """Zero-mean, unit-variance columns; constant columns are left at zero."""
    X = np.asarray(X, dtype=float)
    scale = X.std(axis=0)
    return (X - X.mean(axis=0)) / np.where(scale > 0, scale, 1.0)


def twonn_dimension(points, discard=0.1):
    """TwoNN intrinsic dimension (Facco et al., 2017).

    The ratio of each row's second to first nearest-neighbour distance is
    Pareto distributed with the intrinsic dimension as its shape. The
    dimension is the slope through the origin of ``-log(1 - F)`` on
    ``log(ratio)``, ignoring the largest ``discard`` share of ratios. Rows with
    a duplicate are dropped. Returns NaN with fewer than ten usable rows.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return np.nan
    distance = NearestNeighbors(n_neighbors=3).fit(points).kneighbors(points)[0]
    usable = distance[:, 1] > 0
    ratio = np.sort(distance[usable, 2] / distance[usable, 1])
    count = len(ratio)
    if count < 10:
        return np.nan
    keep = max(2, int(np.floor(count * (1 - discard))))
    x = np.log(ratio[:keep])
    y = -np.log(1 - np.arange(1, keep + 1) / count)
    if not np.any(x > 0):
        return np.nan
    return float((x @ y) / (x @ x))


def minority_types(X, y, minority, k=5):
    """Shares of safe, borderline, rare and outlier minority rows.

    A minority row is typed by how many of its ``k`` nearest other rows share
    its class (Napierala and Stefanowski, 2016, for k = 5): 4-5 safe, 2-3
    borderline, 1 rare, 0 outlier. For other ``k`` the same proportions apply.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    rows = np.flatnonzero(y == minority)
    k = min(k, len(X) - 1)
    if not len(rows) or k < 1:
        return dict.fromkeys(MINORITY_TYPES, np.nan)
    index = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X[rows], return_distance=False)
    same = np.empty(len(rows), dtype=int)
    for position, (row, neighbours) in enumerate(zip(rows, index)):
        others = neighbours[neighbours != row][:k]
        same[position] = int(np.sum(y[others] == minority))
    share = same / k
    labels = np.select([share >= 0.7, share >= 0.3, share > 0], MINORITY_TYPES[:3], "outlier")
    counts = Counter(labels.tolist())
    return {name: counts.get(name, 0) / len(rows) for name in MINORITY_TYPES}


def nearest_neighbor_error(X, y, minority, max_majority=5000, random_state=0):
    """N3 overlap: leave-one-out 1-NN error, by class and prior-weighted.

    Every minority row is evaluated. At most ``max_majority`` majority rows
    are evaluated (a random subset), each against all rows.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    minority_rows = np.flatnonzero(y == minority)
    majority_rows = np.flatnonzero(y != minority)
    if len(majority_rows) > max_majority:
        rng = np.random.default_rng(random_state)
        majority_rows = np.sort(rng.choice(majority_rows, max_majority, replace=False))
    rows = np.r_[minority_rows, majority_rows]
    index = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X[rows], return_distance=False)
    nearest = np.where(index[:, 0] == rows, index[:, 1], index[:, 0])
    wrong = y[nearest] != y[rows]
    minority_error = float(wrong[: len(minority_rows)].mean())
    majority_error = float(wrong[len(minority_rows) :].mean())
    prior = np.mean(y == minority)
    return dict(
        n3=float(prior * minority_error + (1 - prior) * majority_error),
        n3_minority=minority_error,
        n3_majority=majority_error,
    )


def discrete_feature_share(X, max_unique=10):
    """Share of features taking at most ``max_unique`` distinct values."""
    X = np.asarray(X)
    return float(np.mean([len(np.unique(X[:, j])) <= max_unique for j in range(X.shape[1])]))


def evaluate_usage_rule(report, rule=None):
    """Compare a report with ``USAGE_RULE``.

    A rule is ``dict(source, conditions, when_met, otherwise)``: ``conditions``
    maps a name to ``(summary key, ">=" or "<=", threshold)``; the expectation
    is ``when_met`` (default "gain") if every condition holds and ``otherwise``
    (default "no gain") if not. A rule without conditions always returns
    ``when_met``. Returns ``dict(defined=False)`` when no rule is set.
    """
    rule = USAGE_RULE if rule is None else rule
    if rule is None:
        return dict(defined=False)
    checks = {}
    for name, (key, operator, threshold) in rule["conditions"].items():
        value = report[key]
        passed = bool(value >= threshold) if operator == ">=" else bool(value <= threshold)
        checks[name] = dict(
            key=key, value=value, operator=operator, threshold=threshold, met=passed
        )
    met = all(check["met"] for check in checks.values())
    expected = rule.get("when_met", "gain") if met else rule.get("otherwise", "no gain")
    return dict(defined=True, conditions=checks, expected=expected, source=rule["source"])


def diagnose(X, y, sampler=None, *, scale=True, max_generated=2000, random_state=0):
    """Describe how the sampler would treat ``(X, y)`` without returning new rows.

    Parameters
    ----------
    X, y : dense binary data, as accepted by the sampler.
    sampler : AdaptiveTangentSpaceSMOTE or None
        Configuration to diagnose; ``None`` uses the defaults. It is cloned,
        so the argument is not fitted.
    scale : bool, default=True
        Standardise the columns first. Set False when ``X`` is already in the
        units the sampler will see.
    max_generated : int, default=2000
        Cap on the trial generation used to estimate path shares.
    random_state : int, default=0

    Returns
    -------
    dict with keys ``size``, ``local_dimension``, ``intrinsic_dimension``,
    ``minority_types``, ``overlap``, ``discrete_feature_share``, ``paths``,
    ``rejections``, ``acceptance_rate`` and ``usage_rule``.
    """
    X, y, classes, counts = validate_data(X, y)
    index = int(np.argmin(counts))
    minority = classes[index]
    n_min, n_maj = int(counts[index]), int(counts[1 - index])
    discrete = discrete_feature_share(X)
    if scale:
        X = standardize(X)
    base = AdaptiveTangentSpaceSMOTE() if sampler is None else sampler
    parameters = base.get_params()
    requested = max(0, n_maj - n_min)
    parameters.update(
        sampling_strategy={minority: n_min + min(requested, max_generated)},
        random_state=random_state,
        store_metadata=False,
    )
    trial = type(base)(**parameters)
    trial.fit_resample(X, y)
    diagnostics = trial.diagnostics_
    dimensions = np.asarray(getattr(trial, "local_dimensions_", []))
    total = max(1, diagnostics["generated"] + diagnostics["skipped"])
    attempts = diagnostics["attempts"]
    report = dict(
        size=dict(
            n_samples=len(y),
            n_features=X.shape[1],
            n_minority=n_min,
            n_majority=n_maj,
            imbalance_ratio=n_maj / n_min,
        ),
        local_dimension=dict(
            counts=diagnostics["dimension_counts"],
            median=float(np.median(dimensions)) if len(dimensions) else np.nan,
            mean=float(np.mean(dimensions)) if len(dimensions) else np.nan,
            share_at_least_two=float(np.mean(dimensions >= 2)) if len(dimensions) else np.nan,
            reasons=diagnostics["geometry_reasons"],
        ),
        intrinsic_dimension=twonn_dimension(X[y == minority]),
        minority_types=minority_types(X, y, minority),
        overlap=nearest_neighbor_error(X, y, minority, random_state=random_state),
        discrete_feature_share=discrete,
        paths={
            name: diagnostics[name] / total
            for name in ("simplex", "segment", "duplicate", "skipped")
        },
        rejections={
            name: (value / attempts if attempts else np.nan)
            for name, value in diagnostics["rejections"].items()
        },
        acceptance_rate=(
            (diagnostics["generated"] - diagnostics["duplicate"]) / attempts if attempts else np.nan
        ),
        trial_rows=diagnostics["requested"],
    )
    flat = dict(
        n_minority=n_min,
        n_features=X.shape[1],
        imbalance_ratio=n_maj / n_min,
        local_dimension_median=report["local_dimension"]["median"],
        local_dimension_mean=report["local_dimension"]["mean"],
        share_dimension_at_least_two=report["local_dimension"]["share_at_least_two"],
        intrinsic_dimension=report["intrinsic_dimension"],
        simplex_share=report["paths"]["simplex"],
        duplicate_share=report["paths"]["duplicate"],
        acceptance_rate=report["acceptance_rate"],
        discrete_feature_share=discrete,
        n3=report["overlap"]["n3"],
        **{"type_" + name: value for name, value in report["minority_types"].items()},
    )
    flat["minority_per_dimension"] = (
        n_min / flat["local_dimension_median"] if flat["local_dimension_median"] else np.nan
    )
    report["summary"] = flat
    report["usage_rule"] = evaluate_usage_rule(flat)
    return report


def format_diagnosis(report):
    """Plain-text rendering of a :func:`diagnose` report."""
    size, local = report["size"], report["local_dimension"]
    types, paths = report["minority_types"], report["paths"]
    lines = [
        f"rows {size['n_samples']}, features {size['n_features']}, minority {size['n_minority']}, "
        f"imbalance ratio {size['imbalance_ratio']:.1f}",
        f"local dimension: counts {local['counts']}, median {local['median']:g}; "
        f"reasons {local['reasons']}",
        f"minority intrinsic dimension (TwoNN): {report['intrinsic_dimension']:.2f}",
        "minority types: " + ", ".join(f"{name} {types[name]:.0%}" for name in MINORITY_TYPES),
        f"1-NN error (N3): {report['overlap']['n3']:.3f} "
        f"(minority {report['overlap']['n3_minority']:.3f})",
        f"discrete features: {report['discrete_feature_share']:.0%}",
        "paths: " + ", ".join(f"{name} {share:.0%}" for name, share in paths.items()),
        f"acceptance rate: {report['acceptance_rate']:.2f}; rejections "
        + ", ".join(f"{name} {share:.0%}" for name, share in report["rejections"].items()),
    ]
    rule = report["usage_rule"]
    if rule["defined"]:
        lines.append(f"usage rule: expected {rule['expected']} over filtered segments")
        lines.append(f"  basis: {rule['source']}")
        for name, check in rule["conditions"].items():
            lines.append(
                f"  {'met    ' if check['met'] else 'not met'} {name}: {check['key']} = "
                f"{check['value']:.3g} (needs {check['operator']} {check['threshold']:g})"
            )
    else:
        lines.append("usage rule: not defined")
    return "\n".join(lines)
