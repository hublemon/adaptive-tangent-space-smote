"""Distributional and geometric properties the v0.2 generator must satisfy."""

from itertools import combinations

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

from ats_smote import AdaptiveTangentSpaceSMOTE as ATS

CONFIGURATIONS = {
    "default": {},
    "ambient": {"projection": "ambient"},
    "segments": {"max_dim": 1},
    "unfiltered": {"acceptance": "none"},
    "v01_rules": {"acceptance": ("contract", "majority")},
    "clique": {"clique_ratio": 2.0},
    "fixed_plane": {"projection": "ambient", "dim_estimator": "fixed", "max_dim": 2},
    "variance": {"dim_estimator": "variance"},
    "mle": {"dim_estimator": "mle"},
    "half_spread": {"spread": 0.5, "acceptance": "none", "max_dim": 1},
}


def embedded_data(seed=7, n_minority=60, n_majority=240, ambient=6):
    """A noisy curved two-dimensional minority patch next to a majority cloud."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (n_minority, 2))
    minority = np.zeros((n_minority, ambient))
    minority[:, :2] = u
    minority[:, 2] = 0.4 * (u[:, 0] ** 2 - u[:, 1] ** 2)
    minority += rng.normal(0, 0.03, minority.shape)
    majority = rng.normal(0, 1, (n_majority, ambient))
    majority[:, 3] += 1.2
    X = np.vstack([minority, majority])
    return X, np.r_[np.ones(n_minority, dtype=int), np.zeros(n_majority, dtype=int)]


def random_rotation(dimension, seed):
    matrix, upper = np.linalg.qr(np.random.default_rng(seed).normal(size=(dimension, dimension)))
    return matrix * np.sign(np.diag(upper))


@pytest.mark.parametrize("name", CONFIGURATIONS)
@pytest.mark.parametrize("search", ["kd_tree", "brute"])
def test_rigid_motion_equivariance(name, search):
    X, y = embedded_data()
    rotation = random_rotation(X.shape[1], 3)
    shift = np.random.default_rng(4).normal(0, 5, X.shape[1])

    def run(data):
        sampler = ATS(random_state=5, **CONFIGURATIONS[name])
        sampler._neighbor_search = search
        return sampler.fit_resample(data, y)[0], sampler

    original, a = run(X)
    moved, b = run(X @ rotation.T + shift)
    assert_allclose(moved, original @ rotation.T + shift, rtol=0, atol=1e-9)
    assert_array_equal(a.local_dimensions_, b.local_dimensions_)
    assert a.diagnostics_["rejections"] == b.diagnostics_["rejections"]
    assert a.diagnostics_["generated"] == len(X) - 2 * 60


@pytest.mark.parametrize("name", CONFIGURATIONS)
@pytest.mark.parametrize("factor", [7.0, 1e-3])
def test_scale_equivariance(name, factor):
    X, y = embedded_data()
    original = ATS(random_state=5, **CONFIGURATIONS[name]).fit_resample(X, y)[0]
    scaled = ATS(random_state=5, **CONFIGURATIONS[name]).fit_resample(factor * X, y)[0]
    assert_allclose(scaled, factor * original, rtol=1e-9, atol=1e-12 * factor)


# --------------------------------------------------------------------------- SMOTE


def decompose_segments(synthetic, minority, neighbors, anchor=None):
    """Recover (anchor, neighbour slot, coefficient) of rows on anchor-neighbour segments.

    With ``anchor`` given, only that anchor's segments are tried. Without it the
    best of all segments is returned; a segment between mutual neighbours can be
    read from either end, so only ``unordered_pair`` and ``folded`` are then
    well defined.
    """
    edges = minority[neighbors] - minority[:, None, :]
    rows = np.arange(len(synthetic))
    if anchor is not None:
        edge, delta = edges[anchor], synthetic - minority[anchor]
        coefficient = np.einsum("sd,sjd->sj", delta, edge) / np.einsum("sjd,sjd->sj", edge, edge)
        residual = np.linalg.norm(delta[:, None, :] - coefficient[..., None] * edge, axis=2)
        slot = residual.argmin(axis=1)
        assert residual[rows, slot].max() < 1e-9
        return anchor, slot, coefficient[rows, slot]
    delta = synthetic[:, None, None, :] - minority[None, :, None, :]
    coefficient = np.einsum("sijd,ijd->sij", delta, edges) / np.einsum("ijd,ijd->ij", edges, edges)
    residual = np.linalg.norm(delta - coefficient[..., None] * edges[None], axis=3)
    anchor, slot = np.unravel_index(
        residual.reshape(len(synthetic), -1).argmin(axis=1), residual.shape[1:]
    )
    assert residual[rows, anchor, slot].max() < 1e-9
    return anchor, slot, coefficient[rows, anchor, slot]


def unordered_pair(anchor, slot, neighbors):
    other = neighbors[anchor, slot]
    return np.minimum(anchor, other) * len(neighbors) + np.maximum(anchor, other)


def folded(coefficient):
    return np.abs(2 * coefficient - 1)


@pytest.fixture(scope="module")
def smote_reference():
    """imbalanced-learn SMOTE output with 2,000 rows per anchor, and its neighbour sets."""
    rng = np.random.default_rng(20)
    minority = rng.normal(size=(12, 2))
    X = np.vstack([minority, rng.normal(4, 1, size=(30, 2))])
    y = np.r_[np.ones(12, dtype=int), np.zeros(30, dtype=int)]
    strategy = {1: 12 + 12 * 2000}
    smote = SMOTE(sampling_strategy=strategy, k_neighbors=5, random_state=0)
    rows = smote.fit_resample(X, y)[0][len(X) :]
    neighbors = smote.nn_k_.kneighbors(minority, return_distance=False)[:, 1:]
    return X, y, strategy, minority, neighbors, rows


def test_segments_without_filters_reproduce_the_smote_distribution(smote_reference):
    X, y, strategy, minority, neighbors, smote_rows = smote_reference
    sampler = ATS(
        sampling_strategy=strategy, max_dim=1, acceptance="none", spread=1.0, random_state=0
    )
    rows = sampler.fit_resample(X, y)[0][len(X) :]
    assert sampler.diagnostics_["segment"] == len(rows) == 24000
    assert sampler.diagnostics_["attempts"] == 24000

    # Every row lies on a segment from its recorded anchor to one of the five
    # neighbours imbalanced-learn's SMOTE interpolates towards.
    anchor = sampler.sample_metadata_["anchor_index"]
    _, slot, coefficient = decompose_segments(rows, minority, neighbors, anchor)
    assert coefficient.min() >= 0 and coefficient.max() <= 1

    # Each conditional component against its exact SMOTE law.
    assert stats.chisquare(np.bincount(anchor, minlength=12)).pvalue > 0.001
    table = np.zeros((12, 5))
    np.add.at(table, (anchor, slot), 1)
    statistic = sum(stats.chisquare(row).statistic for row in table)
    assert stats.chi2.sf(statistic, df=12 * 4) > 0.001
    assert stats.kstest(coefficient, "uniform").pvalue > 0.001
    for index in range(12):
        assert stats.kstest(coefficient[anchor == index], "uniform").pvalue > 1e-4

    # imbalanced-learn does not report anchors, so its rows are compared through
    # quantities that do not depend on which end of a segment is the anchor.
    ours = decompose_segments(rows, minority, neighbors)
    theirs = decompose_segments(smote_rows, minority, neighbors)
    pairs = [unordered_pair(a, s, neighbors) for a, s, _ in (ours, theirs)]
    labels = np.unique(np.concatenate(pairs))
    contingency = np.vstack([(pair[:, None] == labels).sum(axis=0) for pair in pairs])
    assert stats.chi2_contingency(contingency).pvalue > 0.001
    assert stats.ks_2samp(folded(ours[2]), folded(theirs[2])).pvalue > 0.001
    assert stats.kstest(folded(theirs[2]), "uniform").pvalue > 0.001


@pytest.mark.parametrize(
    "params",
    [{"spread": 0.9}, {"k_neighbors": 4}, {"acceptance": "contract", "majority_ratio": 0.2}],
)
def test_the_smote_comparison_detects_a_different_generator(smote_reference, params):
    """Power check: small departures from SMOTE fail the same component tests."""
    X, y, strategy, minority, neighbors, smote_rows = smote_reference
    options = dict(max_dim=1, acceptance="none", random_state=0, sampling_strategy=strategy)
    options.update(params)
    sampler = ATS(**options)
    rows = sampler.fit_resample(X, y)[0][len(X) :]
    anchor = sampler.sample_metadata_["anchor_index"]
    _, slot, coefficient = decompose_segments(rows, minority, neighbors, anchor)
    table = np.zeros((12, 5))
    np.add.at(table, (anchor, slot), 1)
    statistic = sum(stats.chisquare(row).statistic for row in table)
    one_sample = [stats.chi2.sf(statistic, df=48), stats.kstest(coefficient, "uniform").pvalue]
    assert min(one_sample) < 1e-6
    ours = decompose_segments(rows, minority, neighbors)
    theirs = decompose_segments(smote_rows, minority, neighbors)
    pairs = [unordered_pair(a, s, neighbors) for a, s, _ in (ours, theirs)]
    labels = np.unique(np.concatenate(pairs))
    contingency = np.vstack([(pair[:, None] == labels).sum(axis=0) for pair in pairs])
    two_sample = [
        stats.chi2_contingency(contingency).pvalue,
        stats.ks_2samp(folded(ours[2]), folded(theirs[2])).pvalue,
    ]
    assert min(two_sample) < 1e-6


# ------------------------------------------------------------------------- simplex


def test_ambient_simplex_rows_stay_inside_a_selected_simplex():
    rng = np.random.default_rng(8)
    X = np.vstack([rng.normal(size=(40, 4)), rng.normal(5, 1, size=(160, 4))])
    y = np.r_[np.ones(40, dtype=int), np.zeros(160, dtype=int)]
    for max_dim in (2, 3):
        sampler = ATS(
            projection="ambient",
            dim_estimator="fixed",
            max_dim=max_dim,
            acceptance="none",
            random_state=1,
        )
        rows = sampler.fit_resample(X, y)[0][len(X) :]
        assert sampler.diagnostics_["simplex"] == len(rows) == 120
        minority = X[y == 1]
        distance = np.linalg.norm(minority[:, None] - minority[None], axis=2)
        nearest = np.argsort(distance, axis=1)[:, 1:6]
        anchor_weights = []
        for row, anchor in zip(rows, sampler.sample_metadata_["anchor_index"]):
            best = None
            for subset in combinations(nearest[anchor], max_dim):
                edges = (minority[list(subset)] - minority[anchor]).T
                weights, *_ = np.linalg.lstsq(edges, row - minority[anchor], rcond=None)
                residual = np.linalg.norm(edges @ weights - (row - minority[anchor]))
                if residual < 1e-10 and weights.min() >= -1e-10 and weights.sum() <= 1 + 1e-10:
                    best = weights
            assert best is not None
            anchor_weights.append(1 - best.sum())
            vertices = np.vstack([minority[anchor], minority[nearest[anchor]]])
            assert np.all(row >= vertices.min(axis=0) - 1e-12)
            assert np.all(row <= vertices.max(axis=0) + 1e-12)
        # Uniform on an r-simplex: the anchor's weight has mean 1 / (r + 1), not 1 / (k + 1).
        assert abs(np.mean(anchor_weights) - 1 / (max_dim + 1)) < 0.06


def test_tangent_projection_is_a_contraction_onto_the_local_plane():
    X, y = embedded_data(n_minority=80, n_majority=320)
    options = dict(dim_estimator="fixed", max_dim=2, acceptance="none", random_state=2)
    ambient = ATS(projection="ambient", **options)
    tangent = ATS(projection="tangent", **options)
    a = ambient.fit_resample(X, y)[0][len(X) :]
    t = tangent.fit_resample(X, y)[0][len(X) :]
    anchors = X[tangent.sample_metadata_["anchor_index"]]
    assert_array_equal(
        ambient.sample_metadata_["anchor_index"], tangent.sample_metadata_["anchor_index"]
    )
    ambient_step, tangent_step = a - anchors, t - anchors
    assert np.all(
        np.linalg.norm(tangent_step, axis=1) <= np.linalg.norm(ambient_step, axis=1) + 1e-12
    )
    assert not np.allclose(a, t)
    # The projected step is the orthogonal projection of the ambient step.
    assert_allclose(np.einsum("nd,nd->n", ambient_step - tangent_step, tangent_step), 0, atol=1e-12)
    # Minority rows sit on a surface in the first three axes; the rest is noise.
    off_surface = slice(3, None)
    assert (
        np.abs(tangent_step[:, off_surface]).mean()
        < 0.5 * np.abs(ambient_step[:, off_surface]).mean()
    )


def test_rows_stay_on_an_exactly_flat_embedded_plane():
    rng = np.random.default_rng(6)
    rotation = random_rotation(5, 9)
    plane = np.zeros((70, 5))
    plane[:, :2] = rng.uniform(-1, 1, (70, 2))
    others = rng.normal(0, 1, (210, 5))
    others[:, 2] += 3
    X = np.vstack([plane, others]) @ rotation.T
    y = np.r_[np.ones(70, dtype=int), np.zeros(210, dtype=int)]
    normal_axes = rotation[:, 2:]
    for projection in ("tangent", "ambient"):
        for estimator in ("variance", "gap", "mle", "fixed"):
            sampler = ATS(projection=projection, dim_estimator=estimator, random_state=3)
            rows = sampler.fit_resample(X, y)[0][len(X) :]
            assert np.abs(rows @ normal_axes).max() < 1e-10
            assert sampler.local_dimensions_.max() <= 2
            assert np.mean(sampler.local_dimensions_ == 2) > 0.7


def test_hooks_let_experiments_replace_dimensions_and_axes():
    X, y = embedded_data()

    class Segments(ATS):
        def _select_dimension(self, dimensions, rank, rng):
            return np.ones_like(dimensions)

    class TooLarge(ATS):
        def _select_dimension(self, dimensions, rank, rng):
            return dimensions + 10

    class RandomAxes(ATS):
        _full_axes = True

        def _select_basis(self, axes, dimensions, rank, rng):
            mixing = np.linalg.qr(rng.normal(size=(len(axes), axes.shape[1], axes.shape[1])))[0]
            return np.einsum("nij,njd->nid", mixing, axes)

    base = ATS(random_state=0)
    reference = base.fit_resample(X, y)[0]
    assert_array_equal(base.local_dimensions_, 2)
    segments = Segments(random_state=0)
    assert not np.array_equal(segments.fit_resample(X, y)[0], reference)
    assert_array_equal(segments.local_dimensions_, 1)
    assert segments.diagnostics_["simplex"] == 0
    # A hook cannot exceed max_dim, the neighbourhood rank or the sampling neighbours.
    clipped = TooLarge(random_state=0, k_neighbors=2)
    clipped.fit_resample(X, y)
    assert_array_equal(clipped.local_dimensions_, 2)
    capped = TooLarge(random_state=0)
    capped.fit_resample(X, y)
    assert_array_equal(capped.local_dimensions_, 3)
    random_axes = RandomAxes(random_state=0, acceptance="none")
    plain = ATS(random_state=0, acceptance="none")
    assert not np.array_equal(random_axes.fit_resample(X, y)[0], plain.fit_resample(X, y)[0])
    assert_array_equal(random_axes.local_dimensions_, plain.local_dimensions_)
    # Hooks draw from their own stream, so the anchors are unchanged.
    assert_array_equal(
        random_axes.sample_metadata_["anchor_index"], plain.sample_metadata_["anchor_index"]
    )
