"""Anchor-centred r-simplex oversampling with switchable acceptance rules."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.base import BaseEstimator

from . import acceptance as rules
from .geometry import estimate_dimensions, local_pca
from .neighbors import NeighborIndex
from .validation import generation_count, validate_data, validate_parameters

REMOVED_PARAMETERS = {
    "adapt_dimension": 'dim_estimator="variance" (was True) or dim_estimator="fixed" (was False)',
    "check_boundary": 'acceptance=("contract", "majority") (was True) or acceptance="none"'
    " (was False)",
    "safety_ratio": "majority_ratio",
    "allow_fallback": 'segment_fallback=False together with fallback="raise" (was False)',
}

PATHS = ("simplex", "segment", "duplicate")
METADATA_DTYPE = np.dtype(
    [
        ("anchor_index", np.int64),
        ("path", "U9"),
        ("dimension", np.int16),
        ("radius", np.float64),
        ("attempts", np.int32),
    ]
)

_SIMPLEX, _SEGMENT, _DUPLICATE, _SKIPPED = 1, 2, 3, 4
_PATH_NAMES = np.array(["", *PATHS, "skipped"])
# Distance bounds decide a rule only when they clear it by this relative margin.
_BOUND_SLACK = 1e-12


class SamplingError(ValueError):
    """Requested count could not be synthesized under the chosen policy."""


@dataclass
class _LocalState:
    points: np.ndarray
    neighbors: np.ndarray
    neighbor_distance: np.ndarray
    dimensions: np.ndarray
    basis: np.ndarray | None
    movable: np.ndarray
    minority_index: NeighborIndex
    majority_index: NeighborIndex | None
    majority_distance: np.ndarray | None
    support_scale: float
    support_ratio: float
    clique_scale: np.ndarray | None


class AdaptiveTangentSpaceSMOTE(BaseEstimator):
    """Oversample finite dense binary data from anchor-centred local simplices.

    Each new row starts from a uniformly drawn minority anchor ``x_i`` with a
    local dimension ``r_i``. ``r_i`` of the anchor's ``k_neighbors`` nearest
    minority neighbours are drawn without replacement and the row is

        x_i + spread * P_i * sum_j w_j (x_j - x_i),   (w_0, w) ~ Dirichlet(1),

    a uniform draw from the simplex spanned by the anchor and those
    neighbours. ``P_i`` projects onto the leading ``r_i`` local principal axes
    (``projection="tangent"``) or is the identity (``"ambient"``). With
    ``r_i = 1`` the row is always an ambient segment point, so ``max_dim=1``,
    ``acceptance="none"`` and ``spread=1`` reproduce the SMOTE distribution.

    Parameters
    ----------
    sampling_strategy : 'auto', float, or dict, default='auto'
        Balance classes, request a final minority/majority ratio, or map the
        minority label to its final count. Existing rows are never removed.
    k_neighbors : int, default=5
        Minority neighbours a simplex may use, clipped to the available count.
    k_dim : int or None, default=None
        Minority neighbours used to estimate the local dimension and axes.
        ``None`` means ``max(2 * max_dim + 2, 8)``. When ``k_dim`` exceeds
        ``(n_minority - 1) / 2`` the neighbourhood is not local, every anchor
        gets dimension one and the reason ``insufficient_local_data`` is
        recorded.
    max_dim : int, default=3
        Largest local dimension. One generates segments only; ``projection``
        and ``dim_estimator`` are then ignored.
    dim_estimator : {'gap', 'variance', 'mle', 'fixed'}, default='gap'
        ``'gap'``: dimension before the largest ratio of consecutive local
        eigenvalues; at most one less than the number of features.
        ``'variance'``: smallest dimension reaching ``variance_threshold`` of
        the weighted local variance, reset to one when the estimate is
        unstable (the 0.1 rule). ``'mle'``: neighbourhood-averaged
        Levina-Bickel estimate. ``'fixed'``: ``min(max_dim, rank of the
        neighbourhood)``. The default was chosen by accuracy on data of known
        intrinsic dimension (``results/v0.2/dimension_study``).
    variance_threshold : float in (0, 1], default=0.9
        Used by ``dim_estimator='variance'`` only.
    projection : {'tangent', 'ambient'}, default='tangent'
        Whether simplices of dimension two or more are projected onto the
        local principal axes.
    acceptance : str or tuple of str, default=('contract', 'majority', 'support')
        Active rules among ``'contract'`` (C), ``'majority'`` (M) and
        ``'support'`` (S), or ``'none'``. See :mod:`ats_smote.acceptance`.
        Rejected candidates are redrawn; they are never shrunk onto a radius.
    majority_ratio : float in (0, 1], default=0.8
        ``rho`` in C: ``||x~ - x_i|| <= rho * d_maj(x_i)`` and in
        M: ``d_min(x~) < rho * d_maj(x~)``.
    support_ratio : 'auto' or float, default='auto'
        ``tau`` in S: ``d_min(x~) <= tau * h`` with ``h`` the median
        nearest-neighbour distance among training minority rows. ``'auto'``
        sets ``tau`` to the 95th percentile of those distances divided by
        their median.
    clique_ratio : float or None, default=None
        ``c`` in Q: every pair among the anchor and its selected neighbours is
        within ``c`` times the anchor's median sampling-neighbour distance.
        ``None`` disables Q. Q is independent of ``acceptance``.
    spread : float in (0, 1], default=1.0
        Multiplier ``s`` of the displacement from the anchor.
    max_attempts : int, default=20
        Candidates drawn per requested row and generation stage.
    segment_fallback : bool, default=True
        After ``max_attempts`` rejected simplex candidates, try segments.
    fallback : {'duplicate', 'skip', 'raise'}, default='duplicate'
        Policy once every stage is exhausted: copy the anchor, return fewer
        rows than requested, or raise :class:`SamplingError`. Duplicates are
        observed rows and are not claimed to satisfy the acceptance rules.
    store_metadata : bool, default=True
        Keep one provenance record per appended row in ``sample_metadata_``.
    batch_size : int, default=4096
        Rows processed per vectorised block. Bounds temporary memory and does
        not change the output.
    n_jobs : int or None, default=None
        Threads for neighbour queries. Does not change the output.
    random_state : nonnegative int or None, default=None
        Seed of private NumPy Generators; global RNG state is untouched.

    Attributes
    ----------
    diagnostics_ : dict
        ``requested``, ``generated``, per-path counts (``simplex``,
        ``segment``, ``duplicate``, ``skipped``), ``attempts``, ``rounds``,
        ``rejections`` by first failed rule (``clique``, ``radius``,
        ``support``, ``majority``), ``dimension_counts``,
        ``geometry_reasons``, the resolved ``support_scale`` and
        ``support_ratio``, acceptance ``queries`` and ``timing_seconds`` for
        the stages ``knn``, ``majority``, ``svd``, ``generate``, ``accept``.
    sample_metadata_ : structured ndarray or None
        Per appended row: ``anchor_index`` (row of the input ``X``), ``path``,
        the anchor's local ``dimension``, the contraction ``radius`` and the
        number of ``attempts``.
    local_dimensions_ : ndarray
        Selected dimension for each original minority row.

    Notes
    -----
    The rules use training rows only. They lower the rate of candidates that
    fall in observed majority regions or far from observed minority rows; an
    unobserved class boundary cannot be detected.
    """

    _neighbor_search = "auto"
    _use_bounds = True
    _full_axes = False

    def __init__(
        self,
        sampling_strategy="auto",
        *,
        k_neighbors=5,
        k_dim=None,
        max_dim=3,
        dim_estimator="gap",
        variance_threshold=0.9,
        projection="tangent",
        acceptance=("contract", "majority", "support"),
        majority_ratio=0.8,
        support_ratio="auto",
        clique_ratio=None,
        spread=1.0,
        max_attempts=20,
        segment_fallback=True,
        fallback="duplicate",
        store_metadata=True,
        batch_size=4096,
        n_jobs=None,
        random_state=None,
        **removed,
    ):
        for name in removed:
            if name in REMOVED_PARAMETERS:
                raise TypeError(
                    f"{name!r} was removed in ats-smote 0.2; use {REMOVED_PARAMETERS[name]}."
                )
            raise TypeError(f"__init__() got an unexpected keyword argument {name!r}")
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.k_dim = k_dim
        self.max_dim = max_dim
        self.dim_estimator = dim_estimator
        self.variance_threshold = variance_threshold
        self.projection = projection
        self.acceptance = acceptance
        self.majority_ratio = majority_ratio
        self.support_ratio = support_ratio
        self.clique_ratio = clique_ratio
        self.spread = spread
        self.max_attempts = max_attempts
        self.segment_fallback = segment_fallback
        self.fallback = fallback
        self.store_metadata = store_metadata
        self.batch_size = batch_size
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        """Validate input and initialize diagnostics without generating rows."""
        self._prepare(X, y)
        return self

    def _prepare(self, X, y):
        # Clear prior fitted state even if a repeated fit fails validation.
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        self._rules = validate_parameters(self)
        X, y, self.classes_, counts = validate_data(X, y)
        self.minority_class_, requested = generation_count(
            self.sampling_strategy, self.classes_, counts
        )
        self.n_features_in_ = X.shape[1]
        self.n_samples_in_ = len(X)
        self.sampling_strategy_ = {self.minority_class_: requested}
        self.sample_metadata_ = np.zeros(0, dtype=METADATA_DTYPE) if self.store_metadata else None
        self.diagnostics_ = dict(
            requested=requested,
            generated=0,
            simplex=0,
            segment=0,
            duplicate=0,
            skipped=0,
            attempts=0,
            rounds=0,
            rejections=dict.fromkeys(rules.REJECTION_KEYS, 0),
            dimension_counts={},
            geometry_reasons={},
            support_scale=None,
            support_ratio=None,
            neighbor_search=None,
            queries=dict(minority=0, majority=0),
            timing_seconds=dict(
                knn=0.0, majority=0.0, svd=0.0, generate=0.0, accept=0.0, total=0.0
            ),
        )
        return X, y, requested

    def fit_resample(self, X, y):
        """Return the original rows followed by the synthesized minority rows.

        Exactly the requested number of rows is appended unless
        ``fallback='skip'`` drops rows that could not be generated. All
        geometry is fitted on the supplied data only; put this sampler inside
        an imbalanced-learn Pipeline to avoid leakage.
        """
        started = perf_counter()
        X, y, requested = self._prepare(X, y)
        if not requested:
            self.local_dimensions_ = np.array([], dtype=int)
            return X, y
        main_seed, hook_seed = np.random.SeedSequence(self.random_state).spawn(2)
        rng, hook_rng = np.random.default_rng(main_seed), np.random.default_rng(hook_seed)
        minority_indices = np.flatnonzero(y == self.minority_class_)
        state = self._local_state(X[minority_indices], X[y != self.minority_class_], hook_rng)
        out, anchors, path, attempts = self._generate(state, requested, rng)
        keep = path != _SKIPPED
        diagnostics = self.diagnostics_
        diagnostics["generated"] = int(keep.sum())
        for code, name in ((_SIMPLEX, "simplex"), (_SEGMENT, "segment"), (_DUPLICATE, "duplicate")):
            diagnostics[name] = int((path == code).sum())
        diagnostics["skipped"] = int((~keep).sum())
        if self.store_metadata:
            metadata = np.zeros(int(keep.sum()), dtype=METADATA_DTYPE)
            used = anchors[keep]
            metadata["anchor_index"] = minority_indices[used]
            metadata["path"] = _PATH_NAMES[path[keep]]
            metadata["dimension"] = state.dimensions[used]
            metadata["radius"] = (
                self.majority_ratio * state.majority_distance[used]
                if "contract" in self._rules
                else np.inf
            )
            metadata["attempts"] = attempts[keep]
            self.sample_metadata_ = metadata
        diagnostics["timing_seconds"]["total"] = perf_counter() - started
        return (
            np.vstack([X, out[keep]]),
            np.concatenate([y, np.full(int(keep.sum()), self.minority_class_, dtype=y.dtype)]),
        )

    # ------------------------------------------------------------------ hooks

    def _select_dimension(self, dimensions, rank, rng):
        """Research hook: return the dimension to use for each anchor."""
        return dimensions

    def _select_basis(self, axes, dimensions, rank, rng):
        """Research hook: return (n, >= max(dimensions), d) orthonormal axes.

        ``axes`` holds each neighbourhood's leading principal axes, or all of
        them when the class sets ``_full_axes``; only the first ``rank[i]``
        rows of ``axes[i]`` span the neighbourhood.
        """
        return axes

    # --------------------------------------------------------------- geometry

    def _local_state(self, points, others, hook_rng):
        diagnostics = self.diagnostics_
        timing = diagnostics["timing_seconds"]
        n = len(points)
        k_sample = min(self.k_neighbors, n - 1)
        k_dim_requested = self.k_dim if self.k_dim is not None else max(2 * self.max_dim + 2, 8)
        k_dim = min(k_dim_requested, n - 1)
        wants_dimension = self.max_dim > 1 and k_sample > 0
        local_enough = k_dim_requested <= (n - 1) / 2

        tick = perf_counter()
        minority_index = NeighborIndex(points, self._neighbor_search, self.n_jobs)
        k_query = max(k_sample, k_dim if wants_dimension and local_enough else 0)
        distance, index = minority_index.self_excluded(k_query)
        timing["knn"] = perf_counter() - tick
        diagnostics["neighbor_search"] = minority_index.method

        tick = perf_counter()
        majority_index = majority_distance = None
        if "contract" in self._rules or "majority" in self._rules:
            majority_index = NeighborIndex(others, self._neighbor_search, self.n_jobs)
            majority_distance = majority_index.query(points, 1)[0][:, 0]
        timing["majority"] = perf_counter() - tick

        tick = perf_counter()
        dimension = np.ones(n, dtype=np.intp)
        reason = np.full(n, "segment_only", dtype="U24")
        basis = None
        if wants_dimension and not local_enough:
            reason[:] = "insufficient_local_data"
        elif wants_dimension:
            near, near_distance = index[:, :k_dim], distance[:, :k_dim]
            pca = local_pca(
                points,
                near,
                near_distance,
                n_axes=points.shape[1] if self._full_axes else self.max_dim,
                stability=self.dim_estimator == "variance",
                chunk=self.batch_size,
            )
            dimension, reason = estimate_dimensions(
                pca, near, near_distance, self.dim_estimator, self.max_dim, self.variance_threshold
            )
            dimension = np.asarray(self._select_dimension(dimension, pca.rank, hook_rng))
            limit = np.clip(np.minimum(pca.rank, min(self.max_dim, k_sample)), 1, None)
            dimension = np.clip(dimension, 1, limit).astype(np.intp)
            if self.projection == "tangent" and dimension.max() >= 2:
                axes = np.asarray(
                    self._select_basis(pca.axes, dimension, pca.rank, hook_rng), dtype=float
                )
                basis = axes[:, : dimension.max()].copy()
                basis[np.arange(basis.shape[1])[None, :] >= dimension[:, None]] = 0.0
        timing["svd"] = perf_counter() - tick

        neighbors, neighbor_distance = index[:, :k_sample], distance[:, :k_sample]
        movable = neighbor_distance.max(axis=1) > 0 if k_sample > 0 else np.zeros(n, dtype=bool)
        dimension[~movable] = 1
        reason[~movable] = "zero_rank"
        scale, auto_ratio = rules.support_scale(neighbor_distance[:, 0] if k_sample > 0 else [])
        ratio = auto_ratio if isinstance(self.support_ratio, str) else float(self.support_ratio)
        self.local_dimensions_ = dimension
        diagnostics["dimension_counts"] = {
            int(key): int(value) for key, value in sorted(Counter(dimension.tolist()).items())
        }
        diagnostics["geometry_reasons"] = {
            str(key): int(value) for key, value in sorted(Counter(reason.tolist()).items())
        }
        diagnostics["support_scale"] = scale
        diagnostics["support_ratio"] = ratio
        return _LocalState(
            points=points,
            neighbors=neighbors,
            neighbor_distance=neighbor_distance,
            dimensions=dimension,
            basis=basis,
            movable=movable,
            minority_index=minority_index,
            majority_index=majority_index,
            majority_distance=majority_distance,
            support_scale=scale,
            support_ratio=ratio,
            clique_scale=(
                np.median(neighbor_distance, axis=1)
                if self.clique_ratio is not None and k_sample > 0
                else None
            ),
        )

    # ------------------------------------------------------------- generation

    def _generate(self, state, requested, rng):
        diagnostics = self.diagnostics_
        points = state.points
        n_neighbors = state.neighbors.shape[1]
        minority_queries = state.minority_index.n_queries
        majority_queries = state.majority_index.n_queries if state.majority_index else 0
        anchors = rng.integers(len(points), size=requested)
        out = np.empty((requested, points.shape[1]))
        path = np.zeros(requested, dtype=np.uint8)
        stage = state.dimensions[anchors].copy()
        tries = np.zeros(requested, dtype=np.int64)
        attempts = np.zeros(requested, dtype=np.int64)
        stuck = ~state.movable[anchors]
        failed, pending = np.flatnonzero(stuck), np.flatnonzero(~stuck)
        while True:
            if failed.size:
                if self.fallback == "raise":
                    raise SamplingError(
                        "Unable to generate the requested count after bounded attempts; "
                        "fallback='raise'. Inspect diagnostics_ for partial progress."
                    )
                if self.fallback == "duplicate":
                    out[failed] = points[anchors[failed]]
                    path[failed] = _DUPLICATE
                else:
                    path[failed] = _SKIPPED
            if not pending.size:
                break
            diagnostics["rounds"] += 1
            anchor, dimension = anchors[pending], stage[pending]
            # One candidate per unfinished row; random draws do not depend on batch_size.
            keys = rng.random((pending.size, n_neighbors))
            gaps = rng.standard_exponential((pending.size, int(dimension.max()) + 1))
            accepted = np.empty(pending.size, dtype=bool)
            for low in range(0, pending.size, self.batch_size):
                part = slice(low, low + self.batch_size)
                candidate, verdict = self._propose(
                    state, anchor[part], dimension[part], keys[part], gaps[part]
                )
                accepted[part] = verdict
                out[pending[part][verdict]] = candidate[verdict]
            diagnostics["attempts"] += int(pending.size)
            attempts[pending] += 1
            done, rejected = pending[accepted], pending[~accepted]
            path[done] = np.where(stage[done] >= 2, _SIMPLEX, _SEGMENT)
            tries[rejected] += 1
            spent = tries[rejected] >= self.max_attempts
            exhausted = rejected[spent]
            to_segment = (stage[exhausted] >= 2) & self.segment_fallback
            stage[exhausted[to_segment]] = 1
            tries[exhausted[to_segment]] = 0
            failed = exhausted[~to_segment]
            pending = np.sort(np.concatenate([rejected[~spent], exhausted[to_segment]]))
        diagnostics["queries"] = dict(
            minority=int(state.minority_index.n_queries - minority_queries),
            majority=int(
                (state.majority_index.n_queries if state.majority_index else 0) - majority_queries
            ),
        )
        return out, anchors, path, attempts

    def _propose(self, state, anchor, dimension, keys, gaps):
        """Draw one candidate per row and test it. Returns (candidate, accepted)."""
        timing = self.diagnostics_["timing_seconds"]
        tick = perf_counter()
        points = state.points
        width = gaps.shape[1] - 1
        # The first r_i entries of a uniform random order are a uniform r_i-subset.
        order = np.argsort(keys, axis=1)[:, :width]
        vertex = state.neighbors[anchor[:, None], order]
        active = np.arange(width)[None, :] < dimension[:, None]
        # Normalised exponentials on the anchor and the r_i vertices are Dirichlet(1).
        weight = gaps.copy()
        weight[:, 1:][~active] = 0.0
        weight /= weight.sum(axis=1, keepdims=True)
        origin = points[anchor]
        edges = points[vertex] - origin[:, None, :]
        displacement = np.einsum("bj,bjd->bd", weight[:, 1:], edges)
        if self.spread != 1:
            displacement *= self.spread
        if state.basis is not None:
            curved = np.flatnonzero(dimension >= 2)
            if curved.size:
                basis = state.basis[anchor[curved]]
                coordinates = np.einsum("bjd,bd->bj", basis, displacement[curved])
                displacement[curved] = np.einsum("bj,bjd->bd", coordinates, basis)
        candidate = origin + displacement
        timing["generate"] += perf_counter() - tick
        tick = perf_counter()
        accepted = self._accept(
            state, anchor, candidate, displacement, edges, active, vertex, order
        )
        timing["accept"] += perf_counter() - tick
        return candidate, accepted

    def _accept(self, state, anchor, candidate, displacement, edges, active, vertex, order):
        """Apply Q, C, S and M in order; count each rejection under its first failed rule."""
        counts = self.diagnostics_["rejections"]
        active_rules = self._rules
        ok = np.ones(len(anchor), dtype=bool)
        if state.clique_scale is not None:
            longest = np.where(active, state.neighbor_distance[anchor[:, None], order], 0.0).max(
                axis=1
            )
            if active.shape[1] > 1:
                pair = np.linalg.norm(edges[:, :, None, :] - edges[:, None, :, :], axis=3)
                pair[~(active[:, :, None] & active[:, None, :])] = 0.0
                longest = np.maximum(longest, pair.max(axis=(1, 2)))
            passed = rules.clique_rule(longest, state.clique_scale[anchor], self.clique_ratio)
            counts["clique"] += int((ok & ~passed).sum())
            ok &= passed
        if not active_rules:
            return ok
        norm = np.linalg.norm(displacement, axis=1)
        ratio = self.majority_ratio
        if "contract" in active_rules:
            passed = rules.contract_rule(norm, state.majority_distance[anchor], ratio)
            counts["radius"] += int((ok & ~passed).sum())
            ok &= passed
        if "support" not in active_rules and "majority" not in active_rules:
            return ok

        exact = np.full(len(anchor), np.nan)

        def minority_distance(index):
            missing = index[np.isnan(exact[index])]
            if missing.size:
                exact[missing] = state.minority_index.query(candidate[missing], 1)[0][:, 0]
            return exact[index]

        upper = None
        if self._use_bounds:
            # The anchor and the selected vertices are minority rows, so the smallest
            # distance to them bounds the nearest-minority distance from above.
            to_vertex = np.linalg.norm(displacement[:, None, :] - edges, axis=2)
            to_vertex[~active] = np.inf
            upper = np.minimum(norm, to_vertex.min(axis=1))
            if "majority" in active_rules:
                # Triangle inequality around the anchor and each selected vertex v, whose
                # majority distances are already known:
                # d_maj(v) - ||x~ - v|| <= d_maj(x~) <= d_maj(v) + ||x~ - v||.
                at_anchor, at_vertex = (
                    state.majority_distance[anchor],
                    state.majority_distance[vertex],
                )
                majority_lower = np.maximum(at_anchor - norm, (at_vertex - to_vertex).max(axis=1))
                majority_upper = np.minimum(at_anchor + norm, (at_vertex + to_vertex).min(axis=1))

        if "support" in active_rules:
            live = np.flatnonzero(ok)
            if upper is not None:
                certain = rules.support_rule(upper[live], state.support_scale, state.support_ratio)
                live = live[~certain]
            if live.size:
                passed = rules.support_rule(
                    minority_distance(live), state.support_scale, state.support_ratio
                )
                counts["support"] += int((~passed).sum())
                ok[live[~passed]] = False

        if "majority" in active_rules:
            live = np.flatnonzero(ok)
            if upper is None:
                if live.size:
                    passed = rules.majority_rule(
                        minority_distance(live),
                        state.majority_index.query(candidate[live], 1)[0][:, 0],
                        ratio,
                    )
                    counts["majority"] += int((~passed).sum())
                    ok[live[~passed]] = False
                return ok
            certain = upper[live] < ratio * majority_lower[live] * (1 - _BOUND_SLACK)
            live = live[~certain]
            if live.size:
                nearest = minority_distance(live)
                accept = nearest < ratio * majority_lower[live] * (1 - _BOUND_SLACK)
                reject = nearest >= ratio * majority_upper[live] * (1 + _BOUND_SLACK)
                ask = ~(accept | reject)
                if ask.any():
                    # M fails exactly when a majority row lies within d_min / rho.
                    reject[ask] = state.majority_index.any_within(
                        candidate[live[ask]], nearest[ask] / ratio
                    )
                counts["majority"] += int(reject.sum())
                ok[live[reject]] = False
        return ok
