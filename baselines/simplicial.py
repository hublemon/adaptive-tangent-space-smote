"""Simplicial SMOTE (re-implementation).

Re-implemented from the description in Kachan, Savchenko and Gusev,
"Simplicial SMOTE: Oversampling Solution to the Imbalanced Learning Problem"
(KDD 2025, arXiv:2503.03418), Algorithm 1. The authors' repository was empty
when this was written, so no reference code was available and results from
this module must be reported as "Simplicial SMOTE (re-implementation)".

Algorithm 1 of the paper:

1. build a k-nearest-neighbour graph on the minority rows;
2. take the p-skeleton of its clique complex and list its maximal simplices;
3. draw the required number of maximal simplices uniformly with replacement;
4. draw barycentric coordinates from Dirichlet(1, ..., 1) for each and return
   the corresponding convex combination of the simplex vertices.

Choices made where the paper is silent or inconsistent:

- **Symmetrisation.** The paper says "(symmetrized) k-nearest neighbor
  relation" without naming the rule. Here two rows are adjacent when either is
  among the other's k nearest minority rows (union).
- **Meaning of p.** The paper calls p the maximal relation arity, the maximal
  simplex dimension and the maximum clique size in different places. Here
  ``max_simplex_dim`` is the simplex dimension: a p-simplex has p + 1 vertices.
- **Defaults.** The paper gives none and tunes k and p per dataset. Here
  ``k_neighbors=5`` (the SMOTE default used by every other comparator) and
  ``max_simplex_dim=3`` (the smallest value of the paper's search grid and the
  value of its timing experiment). No tuning is done.
- **Clique enumeration.** The paper does not say which algorithm it uses. Here
  maximal cliques come from Bron-Kerbosch with pivoting; a maximal clique
  with more than p + 1 vertices contributes all its (p + 1)-subsets, with
  duplicates across cliques removed, which is exactly the set of maximal
  simplices of the p-skeleton.
- **Amount.** The paper balances the classes. Here ``sampling_strategy``
  follows the same contract as the other samplers in this repository.
- **Scope.** Dense binary input only. The Borderline, Safe-level and ADASYN
  variants of the paper are not implemented.
"""

from itertools import combinations
from math import comb

import numpy as np
from sklearn.base import BaseEstimator

from ats_smote.neighbors import NeighborIndex
from ats_smote.validation import generation_count, validate_data

MAX_ENUMERATED = 2_000_000


def knn_graph(points, k):
    """Union-symmetrised k-nearest-neighbour adjacency sets."""
    _, index = NeighborIndex(points).self_excluded(k)
    adjacency = [set() for _ in range(len(points))]
    for i, row in enumerate(index):
        for j in row:
            adjacency[i].add(int(j))
            adjacency[int(j)].add(i)
    return adjacency


def maximal_cliques(adjacency):
    """All maximal cliques of an undirected graph (Bron-Kerbosch with pivoting)."""
    cliques = []

    def expand(clique, candidates, excluded):
        if not candidates and not excluded:
            cliques.append(tuple(sorted(clique)))
            return
        pivot = max(candidates | excluded, key=lambda v: len(adjacency[v] & candidates))
        for vertex in list(candidates - adjacency[pivot]):
            expand(clique + [vertex], candidates & adjacency[vertex], excluded & adjacency[vertex])
            candidates.remove(vertex)
            excluded.add(vertex)

    seen = set()
    for vertex in range(len(adjacency)):
        expand([vertex], adjacency[vertex] - seen, adjacency[vertex] & seen)
        seen.add(vertex)
    return cliques


def skeleton_maximal_simplices(cliques, max_simplex_dim):
    """Maximal simplices of the p-skeleton of the clique complex.

    Returns ``(simplices, exact)``. ``exact`` is False when a clique was too
    large to expand, in which case its simplices are drawn lazily and duplicates
    shared with other cliques are not removed.
    """
    size = max_simplex_dim + 1
    small = {c for c in cliques if len(c) <= size}
    large = [c for c in cliques if len(c) > size]
    if sum(comb(len(c), size) for c in large) > MAX_ENUMERATED:
        return sorted(small), large, False
    for clique in large:
        small.update(combinations(clique, size))
    return sorted(small), [], True


class SimplicialSMOTE(BaseEstimator):
    """Simplicial SMOTE (re-implementation); see the module docstring.

    Parameters
    ----------
    sampling_strategy : 'auto', float, or dict, default='auto'
        Balance classes, a final minority/majority ratio, or the final minority
        count keyed by the minority label.
    k_neighbors : int, default=5
        Neighbours per minority row in the neighbourhood graph.
    max_simplex_dim : int, default=3
        Largest simplex dimension p. One reduces to interpolation along the
        edges of the symmetrised neighbourhood graph.
    random_state : nonnegative int or None, default=None

    Attributes
    ----------
    diagnostics_ : dict
        Number of maximal cliques, maximal simplices by dimension, whether the
        simplex list is exact, and the generated count.
    """

    def __init__(
        self, sampling_strategy="auto", *, k_neighbors=5, max_simplex_dim=3, random_state=None
    ):
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.max_simplex_dim = max_simplex_dim
        self.random_state = random_state

    def fit_resample(self, X, y):
        for name in ("k_neighbors", "max_simplex_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        X, y, classes, counts = validate_data(X, y)
        minority, requested = generation_count(self.sampling_strategy, classes, counts)
        self.diagnostics_ = dict(requested=requested, generated=0)
        if not requested:
            return X, y
        rng = np.random.default_rng(self.random_state)
        points = X[y == minority]
        cliques = maximal_cliques(knn_graph(points, self.k_neighbors))
        simplices, lazy, exact = skeleton_maximal_simplices(cliques, self.max_simplex_dim)
        size = self.max_simplex_dim + 1
        weights = np.r_[np.ones(len(simplices)), [comb(len(c), size) for c in lazy]]
        choice = rng.choice(len(weights), size=requested, p=weights / weights.sum())
        new = np.empty((requested, X.shape[1]))
        dimensions = np.empty(requested, dtype=int)
        for row, pick in enumerate(choice):
            if pick < len(simplices):
                vertices = simplices[pick]
            else:
                clique = lazy[pick - len(simplices)]
                vertices = rng.choice(clique, size=size, replace=False)
            barycentric = rng.dirichlet(np.ones(len(vertices)))
            new[row] = barycentric @ points[list(vertices)]
            dimensions[row] = len(vertices) - 1
        by_dimension = np.bincount([len(s) - 1 for s in simplices], minlength=size)
        self.diagnostics_.update(
            generated=requested,
            maximal_cliques=len(cliques),
            maximal_simplices={int(d): int(n) for d, n in enumerate(by_dimension) if n},
            exact=bool(exact),
            sampled_dimensions={int(d): int(n) for d, n in enumerate(np.bincount(dimensions)) if n},
        )
        return (
            np.vstack([X, new]),
            np.concatenate([y, np.full(requested, minority, dtype=y.dtype)]),
        )
