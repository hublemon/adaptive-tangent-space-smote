import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from ats_smote import acceptance as rules
from ats_smote.geometry import (
    ESTIMATORS,
    _positive_median,
    estimate_dimensions,
    gap_dimension,
    local_pca,
    mle_estimate,
    variance_dimension,
)
from ats_smote.neighbors import NeighborIndex, choose_method


def dimensions(points, k, estimator, max_dim=3, threshold=0.9, search="kd_tree"):
    distance, index = NeighborIndex(points, search).self_excluded(k)
    pca = local_pca(points, index, distance, n_axes=max_dim, stability=estimator == "variance")
    return estimate_dimensions(pca, index, distance, estimator, max_dim, threshold)


def test_line_plane_and_uncertainty():
    line = np.c_[np.arange(9.0), np.zeros(9), np.zeros(9)]
    plane = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
        + [[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]],
        dtype=float,
    )
    for estimator in ESTIMATORS:
        assert_array_equal(dimensions(line, 8, estimator)[0], 1)
        found, reason = dimensions(plane, 8, estimator)
        assert found[0] == 2, estimator
        assert reason[0] == ("fixed" if estimator == "fixed" else "selected")
    # Two neighbours cannot support a two-dimensional estimate.
    found, reason = dimensions(plane[:3], 2, "variance", threshold=1)
    assert_array_equal(found, 1)
    triangle = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    found, reason = dimensions(triangle, 2, "gap")
    assert_array_equal(found, 1)
    assert set(reason) == {"uncertain"}
    # The end of the spectrum is not a gap: m features give at most m - 1.
    rng = np.random.default_rng(0)
    for features in (1, 2, 3):
        found, reason = dimensions(rng.normal(size=(60, features)), 8, "gap")
        assert found.max() <= max(1, features - 1)
        assert set(reason) == {"selected"}


def test_duplicates_and_zero_rank():
    points = np.zeros((6, 3))
    for estimator in ESTIMATORS:
        found, reason = dimensions(points, 4, estimator)
        assert_array_equal(found, 1)
        assert set(reason) == {"zero_rank"}
    repeated = np.repeat(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), 3, axis=0)
    found, reason = dimensions(repeated, 8, "variance")
    assert_array_equal(found, 1)
    assert set(reason) == {"uncertain"}


@pytest.mark.parametrize("true_dim", [1, 2, 3])
@pytest.mark.parametrize("estimator", ["variance", "gap", "mle"])
def test_estimators_recover_a_noiseless_embedded_flat(true_dim, estimator):
    rng = np.random.default_rng(true_dim)
    rotation = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    flat = np.zeros((400, 8))
    flat[:, :true_dim] = rng.uniform(-1, 1, (400, true_dim))
    found, _ = dimensions(flat @ rotation.T, 12, estimator)
    # Lower bounds on the hit rate. Thirteen rows estimate three dimensions noisily:
    # "variance" resets unstable estimates to one and the MLE rounds down.
    required = {"variance": [0.95, 0.95, 0.75], "gap": [0.95] * 3, "mle": [0.95, 0.9, 0.45]}
    assert np.mean(found == true_dim) > required[estimator][true_dim - 1]
    assert found.max() <= true_dim


def test_fixed_dimension_is_the_capped_rank():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(50, 5))
    for max_dim in (1, 2, 4):
        found, reason = dimensions(points, 10, "fixed", max_dim=max_dim)
        assert_array_equal(found, max_dim)
        assert set(reason) == {"fixed"}


def test_local_pca_matches_a_direct_computation():
    rng = np.random.default_rng(1)
    points = rng.normal(size=(30, 4))
    distance, index = NeighborIndex(points, "kd_tree").self_excluded(7)
    pca = local_pca(points, index, distance, n_axes=4, stability=True, chunk=11)
    for i in (0, 13, 29):
        offsets = np.vstack([np.zeros(4), points[index[i]] - points[i]])
        norms = np.linalg.norm(offsets, axis=1)
        weights = np.exp(-0.5 * (norms / np.median(norms[norms > 0])) ** 2)
        weights /= weights.sum()
        centred = (offsets - weights @ offsets) * np.sqrt(weights[:, None])
        _, singular, axes = np.linalg.svd(centred, full_matrices=False)
        assert_allclose(pca.variance[i], singular**2, atol=1e-12)
        assert_allclose(np.abs(pca.axes[i] @ axes.T), np.eye(4), atol=1e-8)
        assert pca.rank[i] == 4 and pca.distinct[i] == 8
        reduced = offsets[:-1]
        norms = norms[:-1]
        weights = np.exp(-0.5 * (norms / np.median(norms[norms > 0])) ** 2)
        weights /= weights.sum()
        centred = (reduced - weights @ reduced) * np.sqrt(weights[:, None])
        assert_allclose(pca.reduced[i], np.linalg.svd(centred, compute_uv=False) ** 2, atol=1e-12)


def test_dimension_rules_on_explicit_spectra():
    variance = np.array([[10.0, 9.0, 0.1, 0.1], [10.0, 1.0, 0.9, 0.8], [5.0, 4.0, 3.0, 0.0]])
    rank = np.array([4, 4, 3])
    assert_array_equal(gap_dimension(variance, rank, 3), [2, 1, 3])
    assert_array_equal(gap_dimension(variance, rank, 2), [2, 1, 2])
    assert_array_equal(gap_dimension(variance[:, :3], np.array([3, 3, 3]), 3), [2, 1, 2])
    assert_array_equal(variance_dimension(variance, rank, 3, 0.9), [2, 3, 3])
    assert_array_equal(variance_dimension(variance, rank, 2, 0.9), [2, 2, 2])
    assert_array_equal(variance_dimension(variance, rank, 3, 0.5), [1, 1, 2])
    assert_array_equal(
        _positive_median(np.array([[0.0, 0, 1, 3], [0, 2, 4, 9], [0, 0, 0, 0]])), [2, 4, 1]
    )


def test_mle_estimate_tracks_the_sampling_dimension():
    rng = np.random.default_rng(3)
    for true_dim in (1, 2, 4):
        points = rng.uniform(size=(1500, true_dim))
        distance, index = NeighborIndex(points, "kd_tree").self_excluded(12)
        assert abs(np.median(mle_estimate(distance, index)) - true_dim) < 0.35 * true_dim
    assert_array_equal(mle_estimate(np.ones((4, 2)), np.zeros((4, 2), dtype=int)), 1)


def test_neighbor_backends_agree_and_exclude_by_index():
    rng = np.random.default_rng(5)
    points = rng.normal(size=(200, 20))
    queries = rng.normal(size=(50, 20))
    assert choose_method(20) == "brute" and choose_method(3) == "kd_tree"
    tree, brute = NeighborIndex(points, "kd_tree"), NeighborIndex(points, "brute")
    assert NeighborIndex(points).method == "brute"
    for k in (1, 6):
        d_tree, i_tree = tree.query(queries, k)
        d_brute, i_brute = brute.query(queries, k)
        assert_array_equal(i_tree, i_brute)
        assert_allclose(d_tree, d_brute, rtol=1e-12)
        assert d_tree.shape == (50, k)
    exact = np.linalg.norm(points[None] - queries[:, None], axis=2).min(axis=1)
    for factor in (0.5, 1 - 1e-9, 1 + 1e-9, 1.5):
        radius = factor * exact
        expected = np.full(50, factor > 1)
        assert_array_equal(tree.any_within(queries, radius), expected)
        assert_array_equal(brute.any_within(queries, radius), expected)
    d_self, i_self = tree.self_excluded(5)
    assert not np.any(i_self == np.arange(200)[:, None])
    assert np.all(np.diff(d_self, axis=1) >= 0)
    assert_array_equal(i_self, brute.self_excluded(5)[1])
    duplicates = NeighborIndex(np.zeros((4, 2)), "kd_tree").self_excluded(2)
    assert duplicates[0].shape == (4, 2) and not np.any(duplicates[0])
    assert not np.any(duplicates[1] == np.arange(4)[:, None])
    assert NeighborIndex(np.zeros((1, 2)), "kd_tree").self_excluded(3)[1].shape == (1, 0)
    with pytest.raises(ValueError):
        choose_method(3, "ball")


def test_acceptance_rules_and_scales():
    assert rules.parse_acceptance("none") == ()
    assert rules.parse_acceptance(("support", "contract")) == ("contract", "support")
    assert rules.parse_acceptance(["majority"]) == ("majority",)
    for bad in ("clique", ("contract", "contract"), 3, ("none",), (1,)):
        with pytest.raises(ValueError):
            rules.parse_acceptance(bad)
    nearest = np.arange(1.0, 101.0)
    scale, ratio = rules.support_scale(nearest)
    assert scale == np.median(nearest)
    assert_allclose(ratio * scale, np.quantile(nearest, 0.95))
    # About 95% of the training rows pass the rule against the remaining rows.
    assert_allclose(rules.support_rule(nearest, scale, ratio).mean(), 0.95)
    assert rules.support_scale(np.r_[np.zeros(60), np.full(40, 2.0)]) == (2.0, 1.0)
    assert rules.support_scale(np.zeros(5)) == (0.0, 1.0)
    assert rules.support_scale([]) == (0.0, 1.0)
    assert_array_equal(rules.contract_rule([0.8, 0.81], [1.0, 1.0], 0.8), [True, False])
    assert_array_equal(
        rules.majority_rule([0.79, 0.8, 0.0], [1.0, 1.0, 0.0], 0.8), [True, False, False]
    )
    assert_array_equal(rules.support_rule([1.0, 1.01], 0.5, 2.0), [True, False])
    assert_array_equal(rules.clique_rule([2.0, 2.01], [1.0, 1.0], 2.0), [True, False])
    assert rules.REJECTION_KEYS == ("clique", "radius", "support", "majority")
