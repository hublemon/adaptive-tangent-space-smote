from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from baselines import SimplicialSMOTE
from baselines.simplicial import knn_graph, maximal_cliques, skeleton_maximal_simplices


def brute_force_maximal_cliques(adjacency):
    n = len(adjacency)
    cliques = [
        subset
        for size in range(1, n + 1)
        for subset in combinations(range(n), size)
        if all(b in adjacency[a] for a, b in combinations(subset, 2))
    ]
    return sorted(c for c in cliques if not any(set(c) < set(other) for other in cliques))


@pytest.mark.parametrize("seed", range(5))
def test_maximal_cliques_match_exhaustive_search(seed):
    rng = np.random.default_rng(seed)
    n = 11
    adjacency = [set() for _ in range(n)]
    for a, b in combinations(range(n), 2):
        if rng.random() < 0.4:
            adjacency[a].add(b)
            adjacency[b].add(a)
    assert sorted(maximal_cliques(adjacency)) == brute_force_maximal_cliques(adjacency)


def test_skeleton_of_a_complete_graph():
    complete = [set(range(5)) - {i} for i in range(5)]
    cliques = maximal_cliques(complete)
    assert cliques == [(0, 1, 2, 3, 4)]
    triangles, lazy, exact = skeleton_maximal_simplices(cliques, 2)
    assert exact and not lazy and triangles == sorted(combinations(range(5), 3))
    whole, _, _ = skeleton_maximal_simplices(cliques, 4)
    assert whole == [(0, 1, 2, 3, 4)]
    # Smaller maximal cliques stay maximal simplices of the skeleton.
    path = [{1}, {0, 2}, {1}]
    assert skeleton_maximal_simplices(maximal_cliques(path), 3)[0] == [(0, 1), (1, 2)]
    assert skeleton_maximal_simplices(maximal_cliques([set()]), 3)[0] == [(0,)]


def test_knn_graph_is_the_union_symmetrisation():
    points = np.array([[0.0], [1.0], [2.1], [10.0]])
    assert knn_graph(points, 1) == [{1}, {0, 2}, {1, 3}, {2}]


@pytest.fixture
def data():
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(size=(40, 3)), rng.normal(4, 1, size=(160, 3))])
    return X, np.r_[np.ones(40, dtype=int), np.zeros(160, dtype=int)]


def test_rows_are_convex_combinations_of_graph_cliques(data):
    X, y = data
    sampler = SimplicialSMOTE(random_state=0)
    new, labels = sampler.fit_resample(X, y)
    assert len(new) == 320 and labels.sum() == 160
    assert_array_equal(new[:200], X)
    assert sampler.diagnostics_["exact"] and sampler.diagnostics_["generated"] == 120
    assert max(sampler.diagnostics_["maximal_simplices"]) <= 3
    minority = X[y == 1]
    adjacency = knn_graph(minority, 5)
    simplices, _, _ = skeleton_maximal_simplices(maximal_cliques(adjacency), 3)
    for row in new[200:]:
        inside = False
        for simplex in simplices:
            vertices = minority[list(simplex)]
            edges = (vertices[1:] - vertices[0]).T
            if edges.size:
                weights, *_ = np.linalg.lstsq(edges, row - vertices[0], rcond=None)
                residual = np.linalg.norm(edges @ weights - (row - vertices[0]))
            else:
                weights, residual = np.zeros(0), np.linalg.norm(row - vertices[0])
            if residual < 1e-10 and weights.min(initial=0) >= -1e-10 and weights.sum() <= 1 + 1e-10:
                inside = True
                break
        assert inside
    again = SimplicialSMOTE(random_state=0).fit_resample(X, y)[0]
    assert_array_equal(new, again)
    assert not np.array_equal(new, SimplicialSMOTE(random_state=1).fit_resample(X, y)[0])


def test_dimension_one_interpolates_along_graph_edges(data):
    X, y = data
    sampler = SimplicialSMOTE(max_simplex_dim=1, random_state=0)
    new = sampler.fit_resample(X, y)[0][200:]
    assert set(sampler.diagnostics_["sampled_dimensions"]) == {1}
    minority = X[y == 1]
    adjacency = knn_graph(minority, 5)
    for row in new[:40]:
        on_edge = False
        for a in range(len(minority)):
            for b in adjacency[a]:
                edge = minority[b] - minority[a]
                t = (row - minority[a]) @ edge / (edge @ edge)
                if 0 <= t <= 1 and np.linalg.norm(minority[a] + t * edge - row) < 1e-10:
                    on_edge = True
        assert on_edge


def test_edge_cases_and_validation(data):
    X, y = data
    balanced = SimplicialSMOTE().fit_resample(X[:80], np.r_[np.ones(40), np.zeros(40)])
    assert len(balanced[0]) == 80
    single = np.vstack([[[0.0, 0.0]], np.ones((5, 2))])
    new, labels = SimplicialSMOTE(random_state=0).fit_resample(single, np.r_[1, np.zeros(5)])
    assert_array_equal(new[6:], np.zeros((4, 2)))
    for params in ({"k_neighbors": 0}, {"max_simplex_dim": 0}, {"k_neighbors": 2.5}):
        with pytest.raises(ValueError):
            SimplicialSMOTE(**params).fit_resample(X, y)
    assert len(SimplicialSMOTE(sampling_strategy=0.5, random_state=0).fit_resample(X, y)[0]) == 240
