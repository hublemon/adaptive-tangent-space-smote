"""Exact Euclidean neighbour search behind one small interface.

Two interchangeable backends return the same neighbours: a kd-tree
(``scipy.spatial.cKDTree``) and blocked brute force (scikit-learn). Tree
pruning degrades as the dimension grows, so ``"auto"`` switches to brute force
at ``BRUTE_FORCE_DIMENSION`` features. The switch point comes from the timings
in ``results/v0.2/cost`` (kd-tree against brute force by dimension) and can be
overridden per sampler through the private ``_neighbor_search`` attribute.
"""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

METHODS = ("auto", "kd_tree", "brute")
BRUTE_FORCE_DIMENSION = 12


def choose_method(n_features, method="auto"):
    if method not in METHODS:
        raise ValueError(f"neighbor search must be one of {METHODS}.")
    if method != "auto":
        return method
    return "brute" if n_features >= BRUTE_FORCE_DIMENSION else "kd_tree"


class NeighborIndex:
    """Nearest rows of a fixed point set, with exact distances."""

    def __init__(self, points, method="auto", n_jobs=None):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self.method = choose_method(self.points.shape[1], method)
        self.n_jobs = 1 if n_jobs is None else int(n_jobs)
        self.n_queries = 0
        if self.method == "kd_tree":
            self._tree = cKDTree(self.points)
        else:
            self._brute = NearestNeighbors(algorithm="brute", n_jobs=self.n_jobs).fit(self.points)

    def __len__(self):
        return len(self.points)

    def query(self, queries, k=1):
        """Return ``(distance, index)`` arrays of shape ``(len(queries), k)``.

        Columns are sorted by increasing distance. ``k`` must not exceed the
        number of indexed rows.
        """
        queries = np.asarray(queries, dtype=np.float64)
        self.n_queries += len(queries)
        if not len(queries):
            return np.empty((0, k)), np.empty((0, k), dtype=np.intp)
        if self.method == "kd_tree":
            distance, index = self._tree.query(queries, k=k, workers=self.n_jobs)
            return (
                np.asarray(distance, dtype=np.float64).reshape(len(queries), k),
                np.asarray(index, dtype=np.intp).reshape(len(queries), k),
            )
        index = self._brute.kneighbors(queries, n_neighbors=k, return_distance=False)
        # The blocked search expands squared norms; recompute to full precision.
        distance = np.linalg.norm(self.points[index] - queries[:, None, :], axis=2)
        order = np.argsort(distance, axis=1, kind="stable")
        rows = np.arange(len(queries))[:, None]
        return distance[rows, order], index[rows, order].astype(np.intp)

    def any_within(self, queries, radius):
        """Whether each query has an indexed row at distance ``<= radius``.

        ``radius`` is one value per query. The kd-tree answers with a bounded
        range count, which stops early when the ball is empty.
        """
        queries = np.asarray(queries, dtype=np.float64)
        radius = np.asarray(radius, dtype=np.float64)
        self.n_queries += len(queries)
        if not len(queries):
            return np.zeros(0, dtype=bool)
        if self.method == "kd_tree":
            count = self._tree.query_ball_point(
                queries, r=radius, return_length=True, workers=self.n_jobs
            )
            return np.asarray(count) > 0
        index = self._brute.kneighbors(queries, n_neighbors=1, return_distance=False)[:, 0]
        return np.linalg.norm(self.points[index] - queries, axis=1) <= radius

    def self_excluded(self, k):
        """Each indexed row's ``k`` nearest other rows as ``(distance, index)``.

        A row is excluded by index, not by distance, so exact duplicates remain
        valid neighbours at distance zero.
        """
        n = len(self.points)
        k = min(k, n - 1)
        if k <= 0:
            return np.empty((n, 0)), np.empty((n, 0), dtype=np.intp)
        distance, index = self.query(self.points, k + 1)
        is_self = index == np.arange(n)[:, None]
        # With more than k duplicates the row itself may be missing; drop the last column.
        drop = np.where(is_self.any(axis=1), is_self.argmax(axis=1), k)
        keep = np.ones_like(is_self)
        keep[np.arange(n), drop] = False
        return distance[keep].reshape(n, k), index[keep].reshape(n, k)
