"""Measures of where synthetic rows fall, and of ranking quality at fixed operating points.

The first group needs a generator from :mod:`ats_smote.bench.dgp`; the rest
work on any arrays.
"""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_curve


def intrusion_rate(dgp, synthetic):
    """Share of synthetic rows closer to the true majority support than to the minority one."""
    if not len(synthetic):
        return np.nan
    return float(np.mean(dgp.is_intrusion(synthetic)))


def manifold_distance(dgp, synthetic):
    """Mean distance to the clean minority manifold, raw and in units of ``sigma``.

    Returns ``(mean_distance, mean_distance / sigma)``; the ratio is NaN when
    ``sigma`` is zero.
    """
    if not len(synthetic):
        return np.nan, np.nan
    mean = float(np.mean(dgp.manifold_distance(synthetic)))
    return mean, (mean / dgp.sigma if dgp.sigma > 0 else np.nan)


def nearest_distance(points, queries):
    """Distance from each query to its nearest point (brute force above 15 features)."""
    points, queries = np.asarray(points, float), np.asarray(queries, float)
    if points.shape[1] <= 15:
        return cKDTree(points).query(queries)[0]
    best = np.full(len(queries), np.inf)
    squared = (points**2).sum(axis=1)
    for low in range(0, len(queries), 1024):
        part = queries[low : low + 1024]
        distance = (part**2).sum(axis=1)[:, None] + squared[None, :] - 2 * part @ points.T
        best[low : low + 1024] = np.sqrt(np.maximum(distance.min(axis=1), 0.0))
    return best


def neighbor_scale(points, k=5):
    """Mean distance from a row to its ``k`` nearest other rows, averaged over rows."""
    points = np.asarray(points, float)
    k = min(k, len(points) - 1)
    if k < 1:
        return np.nan
    distance = cKDTree(points).query(points, k=k + 1)[0][:, 1:]
    return float(distance.mean())


def spread(synthetic, minority, anchors=None, k=5):
    """Spread of synthetic rows relative to the minority neighbour scale.

    With ``anchors`` (indices into ``minority``) the numerator is the mean
    distance to the generating anchor. Without them it is the mean distance to
    the nearest training minority row, which every oversampler supports and
    which is zero for exact duplicates.
    """
    scale = neighbor_scale(minority, k)
    if not len(synthetic) or not np.isfinite(scale) or scale <= 0:
        return np.nan
    if anchors is not None:
        distance = np.linalg.norm(np.asarray(synthetic) - np.asarray(minority)[anchors], axis=1)
    else:
        distance = nearest_distance(minority, synthetic)
    return float(distance.mean() / scale)


def coverage_gain(reference, minority, synthetic, epsilon=None):
    """Gain in the share of reference rows within ``epsilon`` of a training or synthetic row.

    ``reference`` are fresh rows from the true minority distribution.
    ``epsilon`` defaults to the median nearest-neighbour distance among the
    training minority rows. Returns ``(gain, coverage_before)``.
    """
    minority = np.asarray(minority, float)
    if epsilon is None:
        if len(minority) < 2:
            return np.nan, np.nan
        epsilon = float(np.median(cKDTree(minority).query(minority, k=2)[0][:, 1]))
    before = nearest_distance(minority, reference) <= epsilon
    if not len(synthetic):
        return 0.0, float(before.mean())
    after = before | (nearest_distance(synthetic, reference) <= epsilon)
    return float(after.mean() - before.mean()), float(before.mean())


def improved_precision_recall(real, generated, k=3):
    """Improved precision and recall of Kynkaanniemi et al. (2019).

    Each set's support is estimated as the union of balls around its rows with
    radius equal to the distance to the row's k-th nearest neighbour in the
    same set. Precision is the share of generated rows inside the real
    support; recall is the share of real rows inside the generated support.
    """
    real, generated = np.asarray(real, float), np.asarray(generated, float)
    if len(real) <= k or len(generated) <= k:
        return np.nan, np.nan

    def radius(points):
        gram = points @ points.T
        norms = np.diag(gram)
        squared = np.maximum(norms[:, None] + norms[None, :] - 2 * gram, 0.0)
        return np.sqrt(np.partition(squared, k, axis=1)[:, k])

    cross = np.sqrt(
        np.maximum(
            (real**2).sum(axis=1)[:, None]
            + (generated**2).sum(axis=1)[None, :]
            - 2 * real @ generated.T,
            0.0,
        )
    )
    precision = float(np.mean((cross <= radius(real)[:, None]).any(axis=0)))
    recall = float(np.mean((cross <= radius(generated)[None, :]).any(axis=1)))
    return precision, recall


def dimension_accuracy(local_dimensions, true_dimension):
    """Share of anchors whose selected dimension equals the true one."""
    if local_dimensions is None or not len(local_dimensions):
        return np.nan
    return float(np.mean(np.asarray(local_dimensions) == true_dimension))


def recall_at_fpr(y_true, score, fpr, sample_weight=None):
    """Recall at a fixed false-positive rate, read from the ROC curve.

    The largest recall whose false-positive rate does not exceed ``fpr``.
    """
    rates, recalls, _ = roc_curve(y_true, score, sample_weight=sample_weight)
    return float(recalls[rates <= fpr].max())


def expected_calibration_error(y_true, probability, bins=10, sample_weight=None):
    """Equal-width expected calibration error of positive-class probabilities."""
    y_true, probability = np.asarray(y_true, float), np.asarray(probability, float)
    weight = np.ones(len(y_true)) if sample_weight is None else np.asarray(sample_weight, float)
    index = np.minimum((probability * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        inside = index == b
        if inside.any():
            mass = weight[inside].sum()
            gap = np.average(y_true[inside], weights=weight[inside]) - np.average(
                probability[inside], weights=weight[inside]
            )
            total += mass / weight.sum() * abs(gap)
    return float(total)
