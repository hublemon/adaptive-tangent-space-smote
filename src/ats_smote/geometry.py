"""Batched weighted local PCA and local intrinsic-dimension estimators.

The geometry is linear: each anchor's neighbourhood is summarised by the
principal axes of a Gaussian-weighted, centred point cloud. No curvature is
estimated.
"""

from dataclasses import dataclass

import numpy as np

ESTIMATORS = ("variance", "gap", "mle", "fixed")
RANK_TOLERANCE = 1e-10
GAP_MARGIN = 1.1


@dataclass
class LocalPCA:
    """Per-anchor spectra of the dimension-estimation neighbourhoods.

    variance : (n, m) squared singular values, largest first
    axes : (n, n_axes, d) leading right singular vectors
    rank : (n,) numerical rank of each neighbourhood
    distinct : (n,) distinct rows among the anchor and its neighbours
    reduced : (n, m') spectrum without the furthest neighbour, or None
    """

    variance: np.ndarray
    axes: np.ndarray
    rank: np.ndarray
    distinct: np.ndarray
    reduced: np.ndarray | None


def _positive_median(sorted_distances):
    """Row-wise median of the positive entries of ascending rows (1.0 if none)."""
    width = sorted_distances.shape[1]
    count = (sorted_distances > 0).sum(axis=1)
    first = width - count
    low = np.clip(first + (count - 1) // 2, 0, width - 1)
    high = np.clip(first + count // 2, 0, width - 1)
    rows = np.arange(len(sorted_distances))
    median = 0.5 * (sorted_distances[rows, low] + sorted_distances[rows, high])
    return np.where(count > 0, median, 1.0)


def _weighted_singular(offsets, distances, compute_axes):
    """Singular values (and right vectors) of weighted, centred neighbourhoods.

    ``offsets`` is (b, k + 1, d) with the anchor's zero row first and
    ``distances`` the matching ascending norms. Weights are Gaussian in the
    distance, scaled by the median positive distance of the neighbourhood.
    """
    scale = _positive_median(distances)
    weights = np.exp(-0.5 * (distances / scale[:, None]) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    center = np.einsum("bk,bkd->bd", weights, offsets)
    matrix = (offsets - center[:, None, :]) * np.sqrt(weights)[:, :, None]
    if compute_axes:
        _, singular, axes = np.linalg.svd(matrix, full_matrices=False)
        return singular, axes
    return np.linalg.svd(matrix, compute_uv=False), None


def numerical_rank(variance):
    """Count of squared singular values above the relative rank tolerance."""
    if variance.shape[1] == 0:
        return np.zeros(len(variance), dtype=np.intp)
    leading = variance[:, :1]
    return np.where(
        leading[:, 0] > 0, (variance > leading * RANK_TOLERANCE**2).sum(axis=1), 0
    ).astype(np.intp)


def local_pca(points, neighbors, distances, n_axes, stability=False, chunk=4096):
    """Weighted PCA of every anchor's neighbourhood, computed in batches.

    Parameters
    ----------
    points : (n, d) minority rows; anchor ``i`` is ``points[i]``.
    neighbors, distances : (n, k) neighbour indices and ascending distances.
    n_axes : number of leading principal axes to keep per anchor.
    stability : also return the spectrum without the furthest neighbour.
    chunk : anchors per batched SVD; bounds the temporary memory.
    """
    n, k = neighbors.shape
    d = points.shape[1]
    width = min(k + 1, d)
    n_axes = min(n_axes, width)
    variance = np.zeros((n, width))
    axes = np.zeros((n, n_axes, d))
    distinct = np.zeros(n, dtype=np.intp)
    reduced = np.zeros((n, min(k, d))) if stability else None
    for low in range(0, n, chunk):
        high = min(low + chunk, n)
        offsets = np.zeros((high - low, k + 1, d))
        offsets[:, 1:] = points[neighbors[low:high]] - points[low:high, None, :]
        distance = np.zeros((high - low, k + 1))
        distance[:, 1:] = distances[low:high]
        singular, vectors = _weighted_singular(offsets, distance, True)
        variance[low:high] = singular**2
        axes[low:high] = vectors[:, :n_axes]
        same = (offsets[:, :, None, :] == offsets[:, None, :, :]).all(axis=3)
        distinct[low:high] = (k + 1) - np.tril(same, -1).any(axis=2).sum(axis=1)
        if stability:
            singular, _ = _weighted_singular(offsets[:, :-1], distance[:, :-1], False)
            reduced[low:high] = singular**2
    return LocalPCA(variance, axes, numerical_rank(variance), distinct, reduced)


def variance_dimension(variance, rank, max_dim, threshold):
    """Smallest dimension whose cumulative variance share reaches ``threshold``."""
    total = variance.sum(axis=1)
    share = np.cumsum(variance, axis=1) / np.where(total > 0, total, 1.0)[:, None]
    dimension = (share < threshold).sum(axis=1) + 1
    return np.clip(np.minimum(dimension, rank), 1, max_dim)


def gap_dimension(variance, rank, max_dim):
    """Dimension before the largest ratio between consecutive eigenvalues.

    Dimension j competes when j <= min(max_dim, rank) and a (j + 1)-th
    eigenvalue exists. An exactly rank-deficient neighbourhood (a numerically
    zero next eigenvalue) therefore returns its rank, but the end of the
    spectrum is not a gap: in an ambient space of m features the estimate is
    at most m - 1, and at least one.
    """
    n, width = variance.shape
    padded = np.zeros((n, max_dim + 1))
    padded[:, : min(width, max_dim + 1)] = variance[:, : max_dim + 1]
    tolerance = variance[:, :1] * RANK_TOLERANCE**2
    upper, lower = padded[:, :-1], padded[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(lower > tolerance, upper / np.where(lower > 0, lower, 1.0), np.inf)
    candidate = np.arange(1, max_dim + 1)[None, :]
    allowed = (candidate <= np.minimum(rank, max_dim)[:, None]) & (candidate < width)
    ratio = np.where(allowed, ratio, -np.inf)
    return np.clip(np.argmax(ratio, axis=1) + 1, 1, max_dim)


def mle_estimate(distances, neighbors):
    """Levina-Bickel local estimate, smoothed over each neighbourhood.

    The per-row inverse estimates are averaged over the anchor and its
    neighbours before inversion (MacKay and Ghahramani's correction). Rows
    without two positive, distinct distances return 1.
    """
    n, k = distances.shape
    if k < 3:
        return np.ones(n)
    inner = distances[:, :-1]
    valid = inner > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(valid, np.log(distances[:, -1:] / np.where(valid, inner, 1.0)), 0.0)
    terms = valid.sum(axis=1)
    inverse = logs.sum(axis=1) / np.maximum(terms - 1, 1)
    usable = (terms >= 2) & (inverse > 0)
    stacked = np.concatenate([inverse[:, None], inverse[neighbors]], axis=1)
    used = np.concatenate([usable[:, None], usable[neighbors]], axis=1)
    count = used.sum(axis=1)
    mean_inverse = np.where(used, stacked, 0.0).sum(axis=1) / np.maximum(count, 1)
    return np.where(
        (count > 0) & (mean_inverse > 0), 1.0 / np.where(mean_inverse > 0, mean_inverse, 1.0), 1.0
    )


def estimate_dimensions(pca, neighbors, distances, estimator, max_dim, threshold):
    """Select a local dimension per anchor.

    Returns ``(dimension, reason)``. ``reason`` is ``"selected"``,
    ``"fixed"``, ``"uncertain"`` (an adaptive estimate of two or more that
    failed a reliability check and was reset to one) or ``"zero_rank"``.

    Reliability checks: every adaptive estimator requires ``dimension + 2``
    distinct rows in the neighbourhood. ``"variance"`` additionally requires
    the same estimate after removing the furthest neighbour and a 10% margin
    between the last kept and the first dropped eigenvalue.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"dim_estimator must be one of {ESTIMATORS}.")
    variance, rank = pca.variance, pca.rank
    n = len(rank)
    rows = np.arange(n)
    limit = np.clip(np.minimum(rank, max_dim), 1, None)
    reason = np.full(n, "selected", dtype="U24")
    if estimator == "fixed":
        dimension = limit.copy()
        reason[:] = "fixed"
    else:
        if estimator == "variance":
            dimension = variance_dimension(variance, rank, max_dim, threshold)
            reduced_dimension = variance_dimension(
                pca.reduced, numerical_rank(pca.reduced), max_dim, threshold
            )
            following = variance[rows, np.minimum(dimension, variance.shape[1] - 1)]
            margin = (dimension == rank) | (variance[rows, dimension - 1] >= GAP_MARGIN * following)
            reliable = (reduced_dimension == dimension) & margin
        elif estimator == "gap":
            dimension = gap_dimension(variance, rank, max_dim)
            reliable = np.ones(n, dtype=bool)
        else:
            estimate = mle_estimate(distances, neighbors)
            dimension = np.clip(np.floor(estimate + 0.5).astype(np.intp), 1, limit)
            reliable = np.ones(n, dtype=bool)
        reliable &= pca.distinct >= dimension + 2
        uncertain = (dimension >= 2) & ~reliable
        dimension = np.where(uncertain, 1, dimension)
        reason[uncertain] = "uncertain"
    dimension = np.where(rank > 0, dimension, 1).astype(np.intp)
    reason[rank == 0] = "zero_rank"
    return dimension, reason
