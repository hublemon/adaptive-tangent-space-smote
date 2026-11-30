import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from sklearn.base import clone

from ats_smote import AdaptiveTangentSpaceSMOTE as ATS
from ats_smote import SamplingError
from ats_smote.sampler import METADATA_DTYPE


@pytest.fixture
def data():
    rng = np.random.default_rng(51)
    return (
        np.vstack([rng.normal(size=(25, 3)), rng.normal(6, 1, size=(65, 3))]),
        np.array(["rare"] * 25 + ["common"] * 65),
    )


@pytest.fixture
def crowded():
    """Minority rows inside a dense majority grid, so every rule rejects candidates."""
    rng = np.random.default_rng(2)
    points = rng.normal(size=(40, 2))
    grid = np.linspace(-3, 3, 30)
    majority = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    return np.vstack([points, majority]), np.r_[np.ones(40), np.zeros(900)]


def test_count_preservation_seed_and_global_rng(data):
    X, y = data
    before_x, before_y = X.copy(), y.copy()
    state = np.random.get_state()
    a, b = ATS(random_state=10), ATS(random_state=10)
    Xa, ya = a.fit_resample(X, y)
    Xb, yb = b.fit_resample(X, y)
    assert_array_equal(Xa, Xb)
    assert_array_equal(ya, yb)
    assert_array_equal(X, before_x)
    assert_array_equal(y, before_y)
    assert_array_equal(Xa[: len(X)], X)
    assert_array_equal(ya[: len(y)], y)
    assert_array_equal(np.unique(ya, return_counts=True)[1], [65, 65])
    assert not np.array_equal(Xa, ATS(random_state=11).fit_resample(X, y)[0])
    assert_array_equal(state[1], np.random.get_state()[1])
    assert state[2:] == np.random.get_state()[2:]
    d = a.diagnostics_
    assert d["generated"] == d["simplex"] + d["segment"] + d["duplicate"] == 40
    assert d["simplex"] > 0
    assert sum(d["dimension_counts"].values()) == 25
    assert_array_equal(a.local_dimensions_.shape, (25,))


@pytest.mark.parametrize("bounds", [True, False])
@pytest.mark.parametrize("search", ["kd_tree", "brute"])
def test_every_accepted_row_satisfies_the_active_rules(crowded, bounds, search):
    X, y = crowded
    sampler = ATS(random_state=41, sampling_strategy={1: 240})
    sampler._use_bounds, sampler._neighbor_search = bounds, search
    new, _ = sampler.fit_resample(X, y)
    d = sampler.diagnostics_
    assert d["rejections"]["radius"] > 0 and d["rejections"]["majority"] > 0
    minority, majority = X[y == 1], X[y == 0]
    threshold = d["support_ratio"] * d["support_scale"]
    checked = 0
    for candidate, meta in zip(new[len(X) :], sampler.sample_metadata_):
        if meta["path"] == "duplicate":
            continue
        d_min = np.linalg.norm(minority - candidate, axis=1).min()
        d_maj = np.linalg.norm(majority - candidate, axis=1).min()
        anchor = X[meta["anchor_index"]]
        assert np.linalg.norm(candidate - anchor) <= meta["radius"] * (1 + 1e-12)
        assert_allclose(
            meta["radius"], sampler.majority_ratio * np.linalg.norm(majority - anchor, axis=1).min()
        )
        assert d_min < sampler.majority_ratio * d_maj
        assert d_min <= threshold * (1 + 1e-12)
        checked += 1
    assert checked > 100


def test_distance_bounds_and_search_backend_do_not_change_the_output(crowded):
    X, y = crowded
    reference = ATS(random_state=3, sampling_strategy={1: 240})
    expected, _ = reference.fit_resample(X, y)
    for bounds, search in [(False, "kd_tree"), (True, "brute"), (False, "brute")]:
        sampler = ATS(random_state=3, sampling_strategy={1: 240})
        sampler._use_bounds, sampler._neighbor_search = bounds, search
        assert_allclose(sampler.fit_resample(X, y)[0], expected, rtol=0, atol=1e-12)
        assert sampler.diagnostics_["rejections"] == reference.diagnostics_["rejections"]
        assert sampler.diagnostics_["neighbor_search"] == search
    # The bounds exist to avoid tree queries.
    exhaustive = ATS(random_state=3, sampling_strategy={1: 240})
    exhaustive._use_bounds = False
    exhaustive.fit_resample(X, y)
    for kind in ("minority", "majority"):
        assert reference.diagnostics_["queries"][kind] < exhaustive.diagnostics_["queries"][kind]


@pytest.mark.parametrize("batch_size,n_jobs", [(1, None), (7, 2), (100000, -1)])
def test_batch_size_and_n_jobs_do_not_change_the_output(crowded, batch_size, n_jobs):
    X, y = crowded
    expected = ATS(random_state=3, sampling_strategy={1: 150}).fit_resample(X, y)[0]
    sampler = ATS(random_state=3, sampling_strategy={1: 150}, batch_size=batch_size, n_jobs=n_jobs)
    assert_allclose(sampler.fit_resample(X, y)[0], expected, rtol=0, atol=1e-12)


def test_dimension_one_really_interpolates(data):
    X, y = data
    sampler = ATS(max_dim=1, random_state=9)
    new, _ = sampler.fit_resample(X, y)
    assert sampler.diagnostics_["simplex"] == 0
    assert sampler.diagnostics_["segment"] == 40
    assert sampler.diagnostics_["geometry_reasons"] == {"segment_only": 25}
    assert sampler.diagnostics_["timing_seconds"]["svd"] < 0.01
    for candidate, meta in zip(new[len(X) :], sampler.sample_metadata_):
        anchor = X[meta["anchor_index"]]
        deltas = X[y == "rare"] - anchor
        delta = candidate - anchor
        denominators = np.sum(deltas**2, axis=1)
        nz = denominators > 0
        coefficients = (deltas[nz] @ delta) / denominators[nz]
        residuals = np.linalg.norm(delta - coefficients[:, None] * deltas[nz], axis=1)
        assert np.any((residuals < 1e-10) & (coefficients >= 0) & (coefficients <= 1))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_few_minority_rows(n):
    X = np.vstack([np.arange(n)[:, None], np.arange(20, 27)[:, None]])
    y = np.r_[np.ones(n), np.zeros(7)]
    sampler = ATS(random_state=0)
    new, labels = sampler.fit_resample(X, y)
    assert len(new) == len(labels) == 14
    assert sampler.diagnostics_["simplex"] == 0
    assert sampler.diagnostics_["duplicate" if n == 1 else "segment"] == 7 - n


def test_small_classes_do_not_estimate_a_dimension(data):
    X, y = data
    X, y = X[9:], y[9:]  # 16 minority rows: default k_dim=8 exceeds (16 - 1) / 2
    sampler = ATS(random_state=0)
    sampler.fit_resample(X, y)
    assert sampler.diagnostics_["geometry_reasons"] == {"insufficient_local_data": 16}
    assert sampler.diagnostics_["dimension_counts"] == {1: 16}
    assert sampler.diagnostics_["simplex"] == 0
    local = ATS(random_state=0, k_dim=7)
    local.fit_resample(X, y)
    assert "insufficient_local_data" not in local.diagnostics_["geometry_reasons"]
    assert local.diagnostics_["simplex"] > 0


def test_coincident_classes_and_zero_rank():
    X, y = np.zeros((10, 2)), np.array([1] * 3 + [0] * 7)
    sampler = ATS(max_attempts=2, random_state=0)
    new, _ = sampler.fit_resample(X, y)
    assert len(new) == 14
    assert sampler.diagnostics_["duplicate"] == 4
    assert sampler.diagnostics_["attempts"] == 0
    assert sampler.diagnostics_["geometry_reasons"] == {"zero_rank": 3}
    with pytest.raises(SamplingError, match="bounded attempts"):
        ATS(fallback="raise").fit_resample(X, y)
    skipping = ATS(fallback="skip")
    new, labels = skipping.fit_resample(X, y)
    assert len(new) == len(labels) == 10
    assert skipping.diagnostics_["skipped"] == 4
    assert skipping.diagnostics_["generated"] == 0
    assert len(skipping.sample_metadata_) == 0


def test_rejections_are_bounded_and_fallbacks_account_for_every_row(crowded):
    X, y = crowded
    requested = 200
    for params in (
        {},
        {"segment_fallback": False},
        {"fallback": "skip"},
        {"segment_fallback": False, "fallback": "skip"},
    ):
        sampler = ATS(random_state=12, max_attempts=1, sampling_strategy={1: 240}, **params)
        new, labels = sampler.fit_resample(X, y)
        d = sampler.diagnostics_
        assert sum(d["rejections"].values()) > 0
        assert d["attempts"] <= 2 * requested
        assert d["generated"] == d["simplex"] + d["segment"] + d["duplicate"]
        assert d["generated"] + d["skipped"] == d["requested"] == requested
        assert len(new) == len(labels) == len(X) + d["generated"]
        assert len(sampler.sample_metadata_) == d["generated"]
        if params.get("fallback") == "skip":
            assert d["duplicate"] == 0 and d["skipped"] > 0
        else:
            assert d["skipped"] == 0 and d["duplicate"] > 0
        if not sampler.segment_fallback:
            assert d["attempts"] <= requested
    with pytest.raises(SamplingError, match="bounded attempts"):
        ATS(
            random_state=12, max_attempts=1, sampling_strategy={1: 240}, fallback="raise"
        ).fit_resample(X, y)


def test_each_rule_can_be_switched_independently(crowded):
    X, y = crowded
    counts = {}
    for acceptance in ["none", "contract", "majority", "support", ("contract", "majority")]:
        sampler = ATS(random_state=0, sampling_strategy={1: 240}, acceptance=acceptance)
        sampler.fit_resample(X, y)
        counts[acceptance] = sampler.diagnostics_["rejections"]
    assert counts["none"] == {"clique": 0, "radius": 0, "support": 0, "majority": 0}
    assert counts["contract"]["radius"] > 0 and counts["contract"]["majority"] == 0
    assert counts["majority"]["majority"] > 0 and counts["majority"]["radius"] == 0
    assert counts["support"]["radius"] == counts["support"]["majority"] == 0
    both = counts[("contract", "majority")]
    assert both["radius"] > 0 and both["majority"] > 0 and both["support"] == 0
    tight = ATS(random_state=0, sampling_strategy={1: 240}, acceptance="support", support_ratio=0.3)
    tight.fit_resample(X, y)
    assert tight.diagnostics_["rejections"]["support"] > 0
    assert tight.diagnostics_["support_ratio"] == 0.3
    clique = ATS(random_state=0, sampling_strategy={1: 240}, acceptance="none", clique_ratio=1.0)
    clique.fit_resample(X, y)
    assert clique.diagnostics_["rejections"]["clique"] > 0


def test_configurations_change_the_output(data):
    X, y = data
    reference = ATS(random_state=1).fit_resample(X, y)[0]
    for params in (
        {"max_dim": 1},
        {"dim_estimator": "fixed"},
        {"projection": "ambient", "dim_estimator": "fixed", "max_dim": 2},
        {"k_neighbors": 3},
        {"spread": 0.5},
    ):
        actual = ATS(random_state=1, **params).fit_resample(X, y)[0]
        assert not np.array_equal(actual, reference)
    near = X.copy()
    near[y == "common"] -= 5
    safe = ATS(random_state=1).fit_resample(near, y)[0]
    unchecked = ATS(random_state=1, acceptance="none").fit_resample(near, y)[0]
    assert not np.array_equal(safe, unchecked)


def test_spread_scales_the_displacement_from_the_anchor(data):
    X, y = data
    full = ATS(random_state=4, acceptance="none")
    half = ATS(random_state=4, acceptance="none", spread=0.5)
    a, b = full.fit_resample(X, y)[0][len(X) :], half.fit_resample(X, y)[0][len(X) :]
    anchors = X[full.sample_metadata_["anchor_index"]]
    assert_array_equal(full.sample_metadata_["anchor_index"], half.sample_metadata_["anchor_index"])
    assert_allclose(b - anchors, 0.5 * (a - anchors), atol=1e-12)


@pytest.mark.parametrize(
    "old,new",
    [
        ("adapt_dimension", "dim_estimator"),
        ("check_boundary", "acceptance"),
        ("safety_ratio", "majority_ratio"),
        ("allow_fallback", "segment_fallback"),
    ],
)
def test_removed_parameters_name_their_replacement(old, new):
    with pytest.raises(TypeError, match=new):
        ATS(**{old: True})
    with pytest.raises(TypeError, match="unexpected keyword"):
        ATS(not_a_parameter=1)


@pytest.mark.parametrize("strategy,expected", [("auto", 130), (0.6, 104), ({"rare": 30}, 95)])
def test_strategy_and_estimator_protocol(data, strategy, expected):
    estimator = ATS(sampling_strategy=strategy, random_state=8)
    copied = clone(estimator)
    assert copied.get_params() == estimator.get_params()
    assert copied.get_params()["acceptance"] == ("contract", "majority", "support")
    assert "removed" not in copied.get_params()
    copied.set_params(k_neighbors=4)
    X, y = data
    assert len(copied.fit_resample(X, y)[0]) == expected
    assert copied.fit(X, y) is copied
    assert copied.n_features_in_ == 3


def test_metadata_and_diagnostics_contract(data):
    X, y = data
    sampler = ATS(random_state=5)
    sampler.fit_resample(X, y)
    meta, d = sampler.sample_metadata_, sampler.diagnostics_
    assert meta.dtype == METADATA_DTYPE and len(meta) == 40
    assert set(meta["path"]) <= {"simplex", "segment", "duplicate"}
    assert np.all(y[meta["anchor_index"]] == "rare")
    assert np.all(meta["attempts"] >= 1) and meta["attempts"].sum() == d["attempts"]
    assert set(d["rejections"]) == {"clique", "radius", "support", "majority"}
    assert set(d["timing_seconds"]) == {"knn", "majority", "svd", "generate", "accept", "total"}
    assert all(value >= 0 for value in d["timing_seconds"].values())
    assert d["attempts"] == d["generated"] + sum(d["rejections"].values())
    assert d["neighbor_search"] == "kd_tree"
    unchecked = ATS(random_state=5, acceptance="none")
    unchecked.fit_resample(X, y)
    assert np.all(np.isinf(unchecked.sample_metadata_["radius"]))
    assert unchecked.diagnostics_["timing_seconds"]["majority"] < 0.01
    quiet = ATS(random_state=5, store_metadata=False)
    assert_array_equal(quiet.fit_resample(X, y)[0], ATS(random_state=5).fit_resample(X, y)[0])
    assert quiet.sample_metadata_ is None


def test_balanced_data_is_copy():
    X, y = np.arange(12).reshape(6, 2), [0, 0, 0, 1, 1, 1]
    sampler = ATS()
    result, labels = sampler.fit_resample(X, y)
    assert_array_equal(result, X)
    assert_array_equal(labels, y)
    assert not np.shares_memory(result, X)
    assert sampler.diagnostics_["generated"] == 0
    assert len(sampler.sample_metadata_) == 0


@pytest.mark.parametrize(
    "X,y,match",
    [
        ([["a"], ["b"]], [0, 1], "real numeric"),
        ([[1j], [2j]], [0, 1], "real numeric"),
        ([[np.nan], [1]], [0, 1], "finite"),
        ([[np.inf], [1]], [0, 1], "finite"),
        ([1, 2], [0, 1], "2-dimensional"),
        (np.empty((0, 2)), [], "nonempty"),
        ([[1], [2]], [0], "same number"),
        ([[1], [2]], [[0], [1]], "1-dimensional"),
        ([[1], [2]], [0, 0], "two classes"),
        ([[1], [2], [3]], [0, 1, 2], "two classes"),
        (csr_matrix(np.eye(2)), [0, 1], "dense"),
        ([[1], [2]], [np.nan, 1], "finite labels"),
        ([[1], [2]], [None, 1], "labels"),
    ],
)
def test_invalid_data(X, y, match):
    with pytest.raises(ValueError, match=match):
        ATS().fit_resample(X, y)


@pytest.mark.parametrize(
    "params",
    [
        {"k_neighbors": 0},
        {"k_neighbors": True},
        {"k_neighbors": 1.5},
        {"k_dim": 0},
        {"k_dim": 2.5},
        {"max_dim": 0},
        {"max_attempts": 0},
        {"batch_size": 0},
        {"variance_threshold": 0},
        {"variance_threshold": 1.1},
        {"majority_ratio": np.nan},
        {"majority_ratio": True},
        {"majority_ratio": 1.5},
        {"support_ratio": 0},
        {"support_ratio": "automatic"},
        {"support_ratio": np.inf},
        {"clique_ratio": 0},
        {"clique_ratio": "auto"},
        {"spread": 0},
        {"spread": 1.5},
        {"dim_estimator": "pca"},
        {"projection": "normal"},
        {"acceptance": "safe"},
        {"acceptance": ("contract", "contract")},
        {"acceptance": ("contract", "clique")},
        {"acceptance": None},
        {"acceptance": ("none",)},
        {"fallback": "ignore"},
        {"segment_fallback": 1},
        {"store_metadata": "yes"},
        {"n_jobs": 0},
        {"n_jobs": 1.5},
        {"random_state": -1},
        {"random_state": np.random.default_rng()},
        {"sampling_strategy": "bad"},
        {"sampling_strategy": 0.1},
        {"sampling_strategy": 1.1},
        {"sampling_strategy": True},
        {"sampling_strategy": {"common": 90}},
        {"sampling_strategy": {"rare": 30.5}},
    ],
)
def test_invalid_parameters(data, params):
    with pytest.raises(ValueError):
        ATS(**params).fit_resample(*data)


@pytest.mark.parametrize(
    "acceptance", ["none", "majority", ("support",), ["contract", "majority"], ()]
)
def test_valid_acceptance_forms(data, acceptance):
    sampler = ATS(acceptance=acceptance, random_state=0)
    assert len(sampler.fit_resample(*data)[0]) == 130
    assert clone(sampler).get_params()["acceptance"] == acceptance


def test_repeated_fit_resets_diagnostics(data):
    sampler = ATS(random_state=3)
    sampler.fit_resample(*data)
    sampler.fit_resample(np.arange(8).reshape(4, 2), [0, 0, 1, 1])
    assert sampler.diagnostics_["generated"] == 0
    assert len(sampler.sample_metadata_) == 0
    with pytest.raises(ValueError):
        sampler.fit_resample([[0], [1]], [0, 0])
    assert not hasattr(sampler, "diagnostics_")
