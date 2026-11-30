"""Pre-specified contrasts, interval estimates, decision rules and tests.

Everything the report states about differences between arms is computed
here from the raw rows, following docs/PREREGISTRATION.md.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

ROPE = 0.005
PRIMARY_CLASSIFIERS = ("knn", "rf", "hgb")

# name: (arm, reference, question)
CONTRASTS = {
    "P1": ("G3A2", "G0A2", "tangent simplex vs segments under the same rules (H1)"),
    "P2": ("G3A2", "G2A2", "tangent projection vs ambient simplex (H2')"),
    "P3": ("G2A2", "G1A2", "adaptive dimension vs dimension fixed at two"),
    "P4": ("G3A2", "G4A2", "PCA directions vs a random subspace"),
    "P5": ("G3A2", "G5A2", "per-anchor dimensions vs shuffled dimensions"),
    "P6": ("G3A2", "G3A1", "with vs without the support rule (H3)"),
    "P7": ("G3A2", "matched_spread", "vs SMOTE at the same spread (F5)"),
}
# SMOTE at spread s, from random oversampling (s = 0) to plain SMOTE (s = 1).
SPREAD_CURVE = ("ros", "spread_0.10", "spread_0.25", "spread_0.50", "spread_0.75", "G0A0")
# On real data the s = 1 point is imbalanced-learn's SMOTE (the same distribution as G0A0).
SPREAD_CURVE_REAL = ("ros", "spread_0.10", "spread_0.25", "spread_0.50", "spread_0.75", "smote")
MATCHED = "matched_spread"


def replicate_scores(rows, classifiers=PRIMARY_CLASSIFIERS, metric="ap", unit=("cell", "rep")):
    """Metric averaged over ``classifiers`` for every (unit, arm).

    The result is indexed by ``unit`` with one column per arm. A value is NaN
    unless every listed classifier produced a successful row, so a failed arm
    drops out of paired comparisons instead of being averaged over fewer
    classifiers.
    """
    unit = list(unit)
    kept = rows[rows["classifier"].isin(classifiers) & (rows["status"] == "ok")]
    wide = kept.pivot_table(
        index=[*unit, "arm"], columns="classifier", values=metric, aggfunc="first"
    )
    wide = wide.reindex(columns=list(classifiers))
    return wide.mean(axis=1, skipna=False).unstack("arm")


def arm_values(rows, column, unit=("cell", "rep")):
    """A sampler-level column (identical across classifiers) per (unit, arm)."""
    unit = list(unit)
    return rows.groupby([*unit, "arm"])[column].first().unstack("arm")


def matched_spread(scores, spreads, target="G3A2", curve=SPREAD_CURVE):
    """Score of SMOTE at the target arm's spread, by interpolation.

    For each unit the points (measured spread, score) of the ``curve`` arms
    are joined by straight lines and read at the target arm's measured
    spread. Outside the curve's range the nearest end point is used. A unit
    with a missing curve point or target is NaN.
    """
    needed = [*curve, target]
    if any(arm not in scores.columns or arm not in spreads.columns for arm in needed):
        return pd.Series(np.nan, index=scores.index)
    out = np.full(len(scores), np.nan)
    x_all, y_all = spreads[list(curve)].to_numpy(float), scores[list(curve)].to_numpy(float)
    at = spreads[target].to_numpy(float)
    for i in range(len(scores)):
        x, y = x_all[i], y_all[i]
        if np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(at[i]):
            order = np.argsort(x, kind="stable")
            out[i] = np.interp(at[i], x[order], y[order])
    return pd.Series(out, index=scores.index)


def contrast_differences(
    rows, classifiers=PRIMARY_CLASSIFIERS, metric="ap", unit=("cell", "rep"), curve=SPREAD_CURVE
):
    """Paired differences of every pre-specified contrast, one row per unit.

    ``curve`` lists the arms of the SMOTE spread curve from s = 0 to s = 1.
    """
    scores = replicate_scores(rows, classifiers, metric, unit)
    spreads = arm_values(rows, "spread_nearest", unit)
    scores[MATCHED] = matched_spread(scores, spreads, curve=curve)
    out = pd.DataFrame(index=scores.index)
    for name, (arm, reference, _) in CONTRASTS.items():
        if arm in scores.columns and reference in scores.columns:
            out[name] = scores[arm] - scores[reference]
        else:
            out[name] = np.nan
    return out


def bca_interval(values, level=0.95, n_resamples=9999, seed=0):
    """BCa bootstrap confidence interval of the mean; (nan, nan) below two values."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    if np.ptp(values) == 0:
        return float(values[0]), float(values[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = stats.bootstrap(
            (values,),
            np.mean,
            confidence_level=level,
            n_resamples=n_resamples,
            method="BCa",
            random_state=np.random.default_rng(seed),
        )
    low, high = result.confidence_interval
    if not (np.isfinite(low) and np.isfinite(high)):
        result = stats.bootstrap(
            (values,),
            np.mean,
            confidence_level=level,
            n_resamples=n_resamples,
            method="percentile",
            random_state=np.random.default_rng(seed),
        )
        low, high = result.confidence_interval
    return float(low), float(high)


def verdict(low, high, rope=ROPE):
    """Decision rule: the whole interval above, inside or below the ROPE."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return "no data"
    if low > rope:
        return "gain"
    if high < -rope:
        return "harm"
    if low >= -rope and high <= rope:
        return "equivalent"
    return "undetermined"


def wilcoxon_p(values):
    """Two-sided Wilcoxon signed-rank p-value of paired differences."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or not np.any(values != 0):
        return 1.0 if len(values) else np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.wilcoxon(values).pvalue)


def holm(pvalues):
    """Holm step-down adjusted p-values (NaN entries stay NaN and are not counted)."""
    pvalues = np.asarray(pvalues, float)
    adjusted = np.full(len(pvalues), np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    order = valid[np.argsort(pvalues[valid])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def benjamini_hochberg(pvalues):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    pvalues = np.asarray(pvalues, float)
    adjusted = np.full(len(pvalues), np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    order = valid[np.argsort(pvalues[valid])[::-1]]
    running = 1.0
    for position, index in enumerate(order):
        rank = len(order) - position
        running = min(running, pvalues[index] * len(order) / rank)
        adjusted[index] = running
    return adjusted


def summarize_differences(differences, level=0.95, rope=ROPE, seed=0):
    """Mean, SD, BCa interval, verdict and Wilcoxon p of one set of paired differences."""
    values = np.asarray(differences, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=np.nan, sd=np.nan, ci_low=np.nan, ci_high=np.nan, verdict="no data")
    low, high = bca_interval(values, level, seed=seed)
    return dict(
        n=len(values),
        mean=float(values.mean()),
        sd=float(values.std(ddof=1)) if len(values) > 1 else np.nan,
        ci_low=low,
        ci_high=high,
        ci_level=level,
        verdict=verdict(low, high, rope),
        wilcoxon_p=wilcoxon_p(values),
        positive_share=float(np.mean(values > 0)),
    )


def required_replicates(sd, effect=0.01, alpha=0.05, power=0.8):
    """Replicates needed to detect ``effect`` with a two-sided paired test."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float((z * sd / effect) ** 2)


def nadeau_bengio(differences, n_splits, n_repeats=1):
    """Corrected resampled t-test for differences over repeated k-fold splits.

    The variance is inflated by the test/train size ratio 1 / (k - 1) to allow
    for the overlap between training sets (Nadeau and Bengio, 2003). Returns
    ``(mean, t, p, ci_low, ci_high)``.
    """
    values = np.asarray(differences, float)
    values = values[np.isfinite(values)]
    count = len(values)
    if count < 2:
        return dict(mean=np.nan, t=np.nan, p=np.nan, ci_low=np.nan, ci_high=np.nan, n=count)
    mean, variance = values.mean(), values.var(ddof=1)
    scale = np.sqrt((1 / count + 1 / (n_splits - 1)) * variance)
    if np.ptp(values) == 0:
        return dict(
            mean=float(mean), t=np.nan, p=1.0, ci_low=float(mean), ci_high=float(mean), n=count
        )
    t = mean / scale
    half = stats.t.ppf(0.975, count - 1) * scale
    return dict(
        mean=float(mean),
        t=float(t),
        p=float(2 * stats.t.sf(abs(t), count - 1)),
        ci_low=float(mean - half),
        ci_high=float(mean + half),
        n=count,
    )


def friedman_nemenyi(table, alpha=0.05):
    """Friedman test and Nemenyi critical difference over a datasets x methods table.

    Higher values are better. Rows with a missing value are dropped. Returns
    average ranks (1 = best), the Friedman statistic and p-value, and the
    critical difference of average ranks (Demsar, 2006).
    """
    complete = table.dropna()
    n, k = complete.shape
    ranks = complete.rank(axis=1, ascending=False).mean().sort_values()
    if n < 2 or k < 3:
        return dict(ranks=ranks, statistic=np.nan, p=np.nan, critical_difference=np.nan, n=n, k=k)
    statistic, p = stats.friedmanchisquare(*[complete[column] for column in complete.columns])
    q = stats.studentized_range.ppf(1 - alpha, k, 1e6) / np.sqrt(2)
    return dict(
        ranks=ranks,
        statistic=float(statistic),
        p=float(p),
        critical_difference=float(q * np.sqrt(k * (k + 1) / (6 * n))),
        n=n,
        k=k,
    )


def bayesian_signed_rank(differences, rope=ROPE, seed=0):
    """Posterior probabilities (reference better, practically equivalent, arm better).

    Bayesian signed-rank test with a ROPE (Benavoli et al., 2017) through
    ``baycomp``. Returns ``None`` when the package is not installed.
    """
    try:
        import baycomp
    except ImportError:
        return None
    values = np.asarray(differences, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        left, inside, right = baycomp.two_on_multiple(np.zeros(len(values)), values, rope=rope)
    finally:
        np.random.set_state(state)
    return dict(p_reference=float(left), p_rope=float(inside), p_arm=float(right))
