import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.metrics import average_precision_score

from ats_smote.bench import FAMILIES, make_dgp
from ats_smote.bench import metrics as bench
from ats_smote.bench.dgp import Ball, Box, Cap, Sphere, random_rotation


@pytest.mark.parametrize("family", FAMILIES)
def test_sampling_contract_and_noise_level(family):
    dgp = make_dgp(family, r=2, D=7, sigma=0.05, seed=3)
    X, y = dgp.sample(300, 900, np.random.default_rng(0))
    assert X.shape == (1200, 7) and y.sum() == 300
    assert_allclose(dgp.rotation @ dgp.rotation.T, np.eye(7), atol=1e-12)
    # Minority rows sit sigma * sqrt(D - r) from the clean manifold, up to curvature.
    distance = dgp.manifold_distance(X[y == 1])
    assert abs(np.sqrt(np.mean(distance**2)) - 0.05 * np.sqrt(5)) < 0.02
    again, labels = make_dgp(family, r=2, D=7, sigma=0.05, seed=3).sample(
        300, 900, np.random.default_rng(0)
    )
    assert np.array_equal(X, again) and np.array_equal(y, labels)
    other = make_dgp(family, r=2, D=7, sigma=0.05, seed=4)
    assert not np.allclose(other.rotation, dgp.rotation)
    assert dgp.describe()["family"] == family


@pytest.mark.parametrize("family", FAMILIES)
def test_clean_rows_lie_on_their_supports(family):
    dgp = make_dgp(family, r=2, D=5, sigma=0.0, seed=1)
    X, y = dgp.sample(200, 600, np.random.default_rng(1), split="test")
    assert dgp.manifold_distance(X[y == 1]).max() < 1e-9
    assert not dgp.is_intrusion(X[y == 1]).any()
    structured = dgp.majority_distance(X[y == 0]) < 1e-9
    assert dgp.is_intrusion(X[y == 0][structured]).all()
    # With no noise the supports are disjoint and the Bayes score is exact.
    score = dgp.bayes_score(X, 0.25)
    assert average_precision_score(y, score) == 1.0


@pytest.mark.parametrize("family", ["S1", "S2", "S3", "S4"])
@pytest.mark.parametrize("r", [1, 3])
def test_bayes_score_orders_the_classes_and_grows_with_separation(family, r):
    values = []
    for delta in (0.08, 0.3):
        dgp = make_dgp(family, r=r, D=r + 1, sigma=0.05, delta=delta, seed=0)
        X, y = dgp.sample(1500, 15000, np.random.default_rng(5), split="test")
        score = dgp.bayes_score(X, 1 / 11)
        assert np.all((score >= 0) & (score <= 1))
        values.append(average_precision_score(y, score))
    assert values[0] < values[1] and values[1] > 0.8


def test_bayes_score_does_not_depend_on_the_embedding_dimension():
    rng = np.random.default_rng(2)
    low = make_dgp("S1", r=2, D=3, sigma=0.05, seed=0)
    X, y = low.sample(500, 5000, rng, split="test")
    high = make_dgp("S1", r=2, D=9, sigma=0.05, seed=0)
    latent = np.zeros((len(X), 9))
    latent[:, :3] = X @ low.rotation
    latent[:, 3:] = rng.normal(0, 0.05, (len(X), 6))
    assert_allclose(high.bayes_score(latent @ high.rotation.T, 0.1), low.bayes_score(X, 0.1))


def test_bayes_score_beats_a_likelihood_free_ranking():
    dgp = make_dgp("S2", r=2, D=4, sigma=0.05, seed=0)
    X, y = dgp.sample(2000, 20000, np.random.default_rng(3), split="test")
    bayes = average_precision_score(y, dgp.bayes_score(X, 1 / 11))
    heuristic = average_precision_score(y, -dgp.manifold_distance(X))
    assert bayes >= heuristic - 0.005


@pytest.mark.parametrize(
    "component",
    [
        Box([-0.5, -0.5, 0.2], [0.5, 0.5, 0.2]),
        Box([-1, -1, -1], [1, 1, 1]),
        Sphere(1.0, 3),
        Ball(0.8, 3),
        Cap(1.0, 1 - 1 / (2 * np.pi)),
    ],
)
def test_blurred_densities_match_monte_carlo(component):
    rng = np.random.default_rng(0)
    sigma = 0.1
    clean = component.sample(60000, rng)
    probe = clean[:150] + rng.normal(0, sigma, (150, 3))
    kernel = np.exp(-0.5 * ((probe[:, None, :] - clean[None, :, :]) ** 2).sum(axis=2) / sigma**2)
    monte_carlo = kernel.mean(axis=1) / (2 * np.pi * sigma**2) ** 1.5
    assert np.median(np.abs(np.exp(component.log_density(probe, sigma)) / monte_carlo - 1)) < 0.08
    assert component.distance(clean).max() < 1e-9


def test_cap_geometry_and_curvature_levels():
    for radius in (0.5, 1.0, 2.0):
        dgp = make_dgp("S2cap", radius=radius, sigma=0.0, D=3, seed=0)
        cap = dgp.minority[0][1]
        assert_allclose(cap.area, 1.0)
        assert dgp.params["curvature"] == 1 / radius
    cap = Cap(1.0, 0.0)  # the upper hemisphere
    points = np.array([[0, 0, 1.0], [0, 0, 2.0], [1, 0, 0.0], [0, 0, -1.0], [2, 0, 0.0]])
    assert_allclose(cap.distance(points), [0, 1, 0, np.sqrt(2), 1], atol=1e-12)
    with pytest.raises(ValueError):
        make_dgp("S2cap", r=3)


def test_s4_training_observes_the_interior_at_the_requested_rate():
    rng = np.random.default_rng(0)
    for rho_obs, expected in [(0.0, 0.0), (0.3, 0.3 / 1.3), (1.0, 0.5)]:
        dgp = make_dgp("S4", r=2, D=4, sigma=0.0, rho_obs=rho_obs, seed=0)
        train = dgp.sample_majority(20000, rng, split="train")
        test = dgp.sample_majority(20000, rng, split="test")
        inside = lambda rows: np.mean(np.linalg.norm(rows, axis=1) < 1)  # noqa: E731
        assert abs(inside(train) - expected) < 0.02
        assert abs(inside(test) - 0.5) < 0.02
    with pytest.raises(ValueError):
        make_dgp("S4", rho_obs=1.5)


def test_s3_patches_are_separated_by_majority_gaps():
    dgp = make_dgp("S3", r=2, D=3, sigma=0.0, n_patches=4, seed=0)
    assert len(dgp.minority) == 4
    X, y = dgp.sample(2000, 6000, np.random.default_rng(0), split="test")
    first = (X @ dgp.rotation)[:, 0]
    edges = np.sort(np.unique(np.round(np.sort(first[y == 1])[[0, -1]], 2)))
    assert_allclose(edges, [-0.95, 0.95], atol=0.02)
    midpoints = 0.5 * (X[y == 1][:1000] + X[y == 1][1000:])
    assert 0.2 < dgp.is_intrusion(midpoints).mean() < 0.9


def test_invalid_generator_arguments():
    for kwargs in (dict(family="S9"), dict(family="S1", r=3, D=3), dict(family="S1", sigma=-1)):
        with pytest.raises(ValueError):
            make_dgp(**kwargs)
    with pytest.raises(ValueError):
        make_dgp("S1").sample(5, 5, np.random.default_rng(0), split="validation")
    rotation = random_rotation(6, np.random.default_rng(0))
    assert_allclose(rotation.T @ rotation, np.eye(6), atol=1e-12)


def test_geometry_metrics_on_known_configurations():
    dgp = make_dgp("S1", r=2, D=3, sigma=0.05, delta=0.2, seed=0)
    rng = np.random.default_rng(0)
    on_minority = dgp.sample_minority(400, rng)
    on_majority = dgp.sample_majority(400, rng)
    assert bench.intrusion_rate(dgp, on_minority) < 0.1
    assert bench.intrusion_rate(dgp, on_majority) > 0.7
    mean, ratio = bench.manifold_distance(dgp, on_minority)
    assert_allclose(ratio, mean / 0.05)
    assert 0.5 < ratio < 1.2
    assert np.isnan(bench.intrusion_rate(dgp, np.empty((0, 3))))

    train = on_minority[:40]
    copies = train[rng.integers(40, size=200)]
    fresh = dgp.sample_minority(200, rng)
    reference = dgp.sample_minority(500, rng)
    assert bench.coverage_gain(reference, train, copies)[0] == 0
    gain, before = bench.coverage_gain(reference, train, fresh)
    assert gain > 0.1 and 0 < before < 1
    assert bench.spread(copies, train) == 0
    assert bench.spread(fresh, train) > 0.2
    anchors = rng.integers(40, size=200)
    assert_allclose(
        bench.spread(train[anchors] + 0.3, train, anchors) * bench.neighbor_scale(train),
        0.3 * np.sqrt(3),
    )

    precision, recall = bench.improved_precision_recall(reference, fresh)
    assert precision > 0.8 and recall > 0.5
    precision_far, recall_far = bench.improved_precision_recall(reference, fresh + 5)
    assert precision_far == 0 and recall_far == 0
    _, narrow = bench.improved_precision_recall(reference, np.repeat(train[:4], 50, axis=0))
    assert narrow < recall
    assert bench.dimension_accuracy(np.array([2, 2, 1, 3]), 2) == 0.5
    assert np.isnan(bench.dimension_accuracy(None, 2))
    wide = rng.normal(size=(50, 20))
    assert_allclose(
        bench.nearest_distance(wide, wide[:10] + 1e-3), np.full(10, 1e-3 * np.sqrt(20)), rtol=1e-3
    )


def test_operating_point_metrics():
    y = np.r_[np.ones(10), np.zeros(100)].astype(int)
    score = np.r_[np.linspace(1.0, 0.91, 10), np.linspace(0.9, 0.0, 100)]
    assert bench.recall_at_fpr(y, score, 0.01) == 1.0
    mixed = score.copy()
    mixed[:5] = 0.0  # five positives ranked below every negative
    assert bench.recall_at_fpr(y, mixed, 0.05) == 0.5
    assert bench.recall_at_fpr(y, -score, 0.05) == 0.0
    probability = np.r_[np.full(50, 0.8), np.full(50, 0.2)]
    outcome = np.r_[np.ones(40), np.zeros(10), np.ones(10), np.zeros(40)]
    assert_allclose(bench.expected_calibration_error(outcome, probability), 0.0, atol=1e-12)
    assert_allclose(bench.expected_calibration_error(1 - outcome, probability), 0.6)
