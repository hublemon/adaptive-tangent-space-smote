"""Validation for the deliberately narrow dense, binary input contract."""

from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from scipy import sparse
from sklearn.utils.multiclass import check_classification_targets

from .acceptance import parse_acceptance
from .geometry import ESTIMATORS

PROJECTIONS = ("tangent", "ambient")
FALLBACKS = ("duplicate", "skip", "raise")


def validate_data(X, y):
    if sparse.issparse(X):
        raise ValueError("X must be a dense real array; sparse input is not supported.")
    X = np.asarray(X)
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X must be a nonempty 2-dimensional array.")
    if X.dtype.kind not in "iuf":
        raise ValueError("X must contain real numeric features, not categorical or complex values.")
    X = np.array(X, dtype=np.float64, copy=True)
    if not np.isfinite(X).all():
        raise ValueError("X must be finite: NaN and infinity are not supported.")
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must be 1-dimensional with the same number of rows as X.")
    if y.dtype.kind not in "biufUS":
        raise ValueError("y must contain numeric, boolean, or string class labels.")
    if y.dtype.kind in "f" and not np.isfinite(y).all():
        raise ValueError("y must contain finite labels, without NaN or infinity.")
    check_classification_targets(y)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Exactly two classes are required; multiclass input is not supported.")
    return X, y.copy(), classes, counts


def _is_bool(value):
    return isinstance(value, (bool, np.bool_))


def _positive_integer(value):
    return not _is_bool(value) and isinstance(value, Integral) and value >= 1


def _finite_real(value):
    return not _is_bool(value) and isinstance(value, Real) and bool(np.isfinite(value))


def validate_parameters(estimator):
    for name in ("k_neighbors", "max_dim", "max_attempts", "batch_size"):
        if not _positive_integer(getattr(estimator, name)):
            raise ValueError(f"{name} must be a positive integer.")
    if estimator.k_dim is not None and not _positive_integer(estimator.k_dim):
        raise ValueError("k_dim must be None or a positive integer.")
    for name in ("variance_threshold", "majority_ratio", "spread"):
        value = getattr(estimator, name)
        if not _finite_real(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be a finite number in (0, 1].")
    ratio = estimator.support_ratio
    if not (isinstance(ratio, str) and ratio == "auto") and not (_finite_real(ratio) and ratio > 0):
        raise ValueError("support_ratio must be 'auto' or a positive finite number.")
    ratio = estimator.clique_ratio
    if ratio is not None and not (_finite_real(ratio) and ratio > 0):
        raise ValueError("clique_ratio must be None or a positive finite number.")
    if not isinstance(estimator.dim_estimator, str) or estimator.dim_estimator not in ESTIMATORS:
        raise ValueError(f"dim_estimator must be one of {ESTIMATORS}.")
    if not isinstance(estimator.projection, str) or estimator.projection not in PROJECTIONS:
        raise ValueError(f"projection must be one of {PROJECTIONS}.")
    if not isinstance(estimator.fallback, str) or estimator.fallback not in FALLBACKS:
        raise ValueError(f"fallback must be one of {FALLBACKS}.")
    for name in ("segment_fallback", "store_metadata"):
        if not _is_bool(getattr(estimator, name)):
            raise ValueError(f"{name} must be boolean.")
    jobs = estimator.n_jobs
    if jobs is not None and (_is_bool(jobs) or not isinstance(jobs, Integral) or jobs == 0):
        raise ValueError("n_jobs must be None or a nonzero integer.")
    seed = estimator.random_state
    if seed is not None and (_is_bool(seed) or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("random_state must be None or a nonnegative integer.")
    return parse_acceptance(estimator.acceptance)


def generation_count(strategy, classes, counts):
    index = int(np.argmin(counts))
    minority = classes[index]
    n_min, n_maj = int(counts[index]), int(counts[1 - index])
    if isinstance(strategy, str) and strategy == "auto":
        target = n_maj
    elif isinstance(strategy, Mapping):
        if len(strategy) != 1 or minority not in strategy:
            raise ValueError("sampling_strategy dict must contain only the minority class.")
        target = strategy[minority]
        if isinstance(target, (bool, np.bool_)) or not isinstance(target, Integral):
            raise ValueError("sampling_strategy target must be an integer final class count.")
    elif isinstance(strategy, Real) and not isinstance(strategy, (bool, np.bool_)):
        if not np.isfinite(strategy) or not 0 < strategy <= 1:
            raise ValueError("sampling_strategy ratio must be in (0, 1].")
        target = int(float(strategy) * n_maj)
    else:
        raise ValueError("sampling_strategy must be 'auto', a float ratio, or a minority dict.")
    if target < n_min:
        raise ValueError("sampling_strategy would remove minority rows; oversampling only.")
    return minority, int(target - n_min)
