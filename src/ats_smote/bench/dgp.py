"""Imbalanced benchmark generators with a known minority manifold (S1-S4).

Every generator draws clean latent points from low-dimensional supports that
live in the first ``m = r + 1`` latent coordinates, rotates them into ``D``
ambient dimensions with a random orthogonal matrix and adds isotropic Gaussian
noise of standard deviation ``sigma`` to every ambient axis. Because the truth
is known, each generator can report the distance of any point to the clean
minority manifold, whether a point intrudes into the majority support, and the
Bayes-optimal posterior.

========  ===========================  ==========================================
Family    Minority (intrinsic dim r)   Majority
========  ===========================  ==========================================
``S1``    flat unit patch              parallel patch at normal offset ``delta``
                                       (80%) and a uniform background box (20%)
``S2``    unit hypersphere S^r         concentric spheres of radius 1 +/- delta
``S2cap`` unit-area cap of a sphere    concentric caps at radius R +/- delta
          of radius R (r = 2)          (curvature 1 / R at fixed patch size)
``S3``    c flat patches in one plane  offset patch (60%), the gaps between the
                                       patches (20%), background box (20%)
``S4``    unit hypersphere S^r         interior ball of radius 1 - delta (50%)
                                       and outer sphere 1 + delta (50%); training
                                       sees the interior at rate ``rho_obs``
========  ===========================  ==========================================

Lengths are in units of the patch side (S1, S3) or the sphere radius (S2, S4).
The uniform background is space filling, so it is excluded from the majority
support used by :meth:`ManifoldDGP.is_intrusion`.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln, ive, log_ndtr, logsumexp

FAMILIES = ("S1", "S2", "S2cap", "S3", "S4")

# Offsets that give a Bayes-optimal average precision of about 0.8 at the centre
# point (r = 2, sigma = 0.05, imbalance ratio 20). Set by
# ``python -m experiments.calibrate`` and recorded in results/v0.2/calibration.json.
DEFAULT_DELTA = {"S1": 0.157, "S2": 0.169, "S2cap": 0.169, "S3": 0.167, "S4": 0.146}

_EXACT = 1e-9


def _log_interval_mass(low, high):
    """log(Phi(high) - Phi(low)) for low < high, stable in both tails."""
    flip = low > 0
    low, high = np.where(flip, -high, low), np.where(flip, -low, high)
    upper = log_ndtr(high)
    return upper + np.log1p(-np.exp(np.minimum(log_ndtr(low) - upper, -1e-300)))


class Box:
    """Uniform on an axis-aligned box; an axis with ``low == high`` is fixed."""

    def __init__(self, low, high):
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        self.free = self.high > self.low

    def sample(self, n, rng):
        return rng.uniform(self.low, self.high, size=(n, len(self.low)))

    def distance(self, S):
        return np.linalg.norm(np.maximum(np.maximum(self.low - S, S - self.high), 0.0), axis=1)

    def log_density(self, S, sigma):
        total = np.zeros(len(S))
        for axis in range(len(self.low)):
            z = S[:, axis]
            if self.free[axis]:
                total += _log_interval_mass(
                    (self.low[axis] - z) / sigma, (self.high[axis] - z) / sigma
                ) - np.log(self.high[axis] - self.low[axis])
            else:
                total += -0.5 * ((z - self.low[axis]) / sigma) ** 2 - np.log(
                    sigma * np.sqrt(2 * np.pi)
                )
        return total


def _sphere_log_density(rho, radius, sigma, dim):
    """Log density at norm ``rho`` of a uniform sphere blurred by N(0, sigma^2 I)."""
    order = dim / 2 - 1
    kappa = rho * radius / sigma**2
    safe = np.maximum(kappa, 1e-300)
    bessel = np.where(
        kappa > 1e-8,
        gammaln(order + 1) + order * np.log(2 / safe) + np.log(ive(order, safe)),
        0.0,
    )
    return -0.5 * dim * np.log(2 * np.pi * sigma**2) - 0.5 * ((rho - radius) / sigma) ** 2 + bessel


class Sphere:
    """Uniform on the sphere of a given radius in ``dim`` dimensions."""

    def __init__(self, radius, dim):
        self.radius, self.dim = float(radius), int(dim)

    def sample(self, n, rng):
        direction = rng.normal(size=(n, self.dim))
        return self.radius * direction / np.linalg.norm(direction, axis=1, keepdims=True)

    def distance(self, S):
        return np.abs(np.linalg.norm(S, axis=1) - self.radius)

    def log_density(self, S, sigma):
        return _sphere_log_density(np.linalg.norm(S, axis=1), self.radius, sigma, self.dim)


class Ball:
    """Uniform in the solid ball of a given radius in ``dim`` dimensions."""

    def __init__(self, radius, dim, nodes=400):
        self.radius, self.dim = float(radius), int(dim)
        points, weights = np.polynomial.legendre.leggauss(nodes)
        self._shell = 0.5 * self.radius * (points + 1)
        # Radial law of the uniform ball: dim * s^(dim - 1) / radius^dim.
        self._log_weight = (
            np.log(0.5 * self.radius * weights)
            + np.log(self.dim)
            + (self.dim - 1) * np.log(self._shell)
            - self.dim * np.log(self.radius)
        )

    def sample(self, n, rng):
        direction = rng.normal(size=(n, self.dim))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return direction * (self.radius * rng.uniform(size=(n, 1)) ** (1 / self.dim))

    def distance(self, S):
        return np.maximum(np.linalg.norm(S, axis=1) - self.radius, 0.0)

    def log_density(self, S, sigma, chunk=20000):
        rho = np.linalg.norm(S, axis=1)
        out = np.empty(len(rho))
        for low in range(0, len(rho), chunk):
            part = rho[low : low + chunk, None]
            out[low : low + chunk] = logsumexp(
                self._log_weight + _sphere_log_density(part, self._shell, sigma, self.dim), axis=1
            )
        return out


class Cap:
    """Uniform on the polar cap of a 2-sphere (in three latent dimensions).

    The blurred density has no closed form; it is a kernel sum over a fixed
    dense sample of the cap, whose spacing is kept below ``sigma / 2``.
    """

    def __init__(self, radius, cos_angle):
        self.radius, self.cos_angle = float(radius), float(cos_angle)
        self.angle = float(np.arccos(self.cos_angle))
        self.area = 2 * np.pi * self.radius**2 * (1 - self.cos_angle)

    def sample(self, n, rng):
        height = rng.uniform(self.cos_angle, 1.0, n)
        azimuth = rng.uniform(0, 2 * np.pi, n)
        ring = np.sqrt(np.maximum(1 - height**2, 0.0))
        return self.radius * np.c_[ring * np.cos(azimuth), ring * np.sin(azimuth), height]

    def distance(self, S):
        rho = np.linalg.norm(S, axis=1)
        polar = np.arccos(np.clip(S[:, 2] / np.maximum(rho, 1e-300), -1, 1))
        past = np.maximum(polar - self.angle, 0.0)
        return np.sqrt(
            np.maximum(rho**2 + self.radius**2 - 2 * rho * self.radius * np.cos(past), 0.0)
        )

    def log_density(self, S, sigma, chunk=512):
        count = int(np.clip(np.ceil(4 * self.area / sigma**2), 4000, 40000))
        centres = self.sample(count, np.random.default_rng(20261130))
        out = np.empty(len(S))
        squared = (centres**2).sum(axis=1)
        for low in range(0, len(S), chunk):
            part = S[low : low + chunk]
            distance = (part**2).sum(axis=1)[:, None] + squared[None, :] - 2 * part @ centres.T
            out[low : low + chunk] = logsumexp(-0.5 * np.maximum(distance, 0.0) / sigma**2, axis=1)
        return out - np.log(count) - 1.5 * np.log(2 * np.pi * sigma**2)


@dataclass
class ManifoldDGP:
    """A benchmark generator. Build one with :func:`make_dgp`."""

    family: str
    r: int
    D: int
    sigma: float
    delta: float
    minority: list
    majority: list
    train_majority_weights: np.ndarray
    rotation: np.ndarray
    params: dict = field(default_factory=dict)

    @property
    def structure_dim(self):
        return self.r + 1

    # ------------------------------------------------------------ sampling

    def _draw(self, components, weights, n, rng):
        counts = rng.multinomial(n, weights)
        clean = np.zeros((n, self.D))
        start = 0
        for (_, component, *_), count in zip(components, counts):
            clean[start : start + count, : self.structure_dim] = component.sample(count, rng)
            start += count
        rng.shuffle(clean)
        return clean @ self.rotation.T + rng.normal(0, self.sigma, clean.shape)

    def sample_minority(self, n, rng):
        """Fresh noisy minority rows."""
        return self._draw(self.minority, [w for w, _ in self.minority], n, rng)

    def sample_majority(self, n, rng, split="test"):
        weights = (
            self.train_majority_weights if split == "train" else [w for w, *_ in self.majority]
        )
        return self._draw(self.majority, weights, n, rng)

    def sample(self, n_minority, n_majority, rng, split="train"):
        """Return ``(X, y)`` with minority label 1.

        ``split="train"`` applies the family's observation model (only S4
        differs from the true distribution); ``split="test"`` draws from the
        true distribution.
        """
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'.")
        X = np.vstack(
            [self.sample_minority(n_minority, rng), self.sample_majority(n_majority, rng, split)]
        )
        y = np.r_[np.ones(n_minority, dtype=int), np.zeros(n_majority, dtype=int)]
        order = rng.permutation(len(y))
        return X[order], y[order]

    # --------------------------------------------------------------- truth

    def _latent(self, X):
        latent = np.asarray(X, dtype=float) @ self.rotation
        return latent[:, : self.structure_dim], np.linalg.norm(
            latent[:, self.structure_dim :], axis=1
        )

    def manifold_distance(self, X):
        """Euclidean distance to the clean minority manifold."""
        structure, rest = self._latent(X)
        nearest = np.min([c.distance(structure) for _, c in self.minority], axis=0)
        return np.hypot(nearest, rest)

    def majority_distance(self, X):
        """Distance to the clean structured majority support (background excluded)."""
        structure, rest = self._latent(X)
        nearest = np.min(
            [c.distance(structure) for _, c, structured in self.majority if structured], axis=0
        )
        return np.hypot(nearest, rest)

    def is_intrusion(self, X):
        """True where the true majority support is closer than the minority manifold."""
        return self.majority_distance(X) < self.manifold_distance(X)

    def bayes_score(self, X, prior):
        """Posterior probability of the minority class under the true distribution.

        ``prior`` is the minority share of the population being scored. With
        ``sigma = 0`` the supports are disjoint and the score is the indicator
        of the minority manifold.
        """
        if self.sigma == 0:
            return (self.manifold_distance(X) <= _EXACT).astype(float)
        structure, _ = self._latent(X)

        def mixture(components):
            return logsumexp(
                [np.log(w) + c.log_density(structure, self.sigma) for w, c, *_ in components],
                axis=0,
            )

        odds = np.log(prior / (1 - prior)) + mixture(self.minority) - mixture(self.majority)
        return 1 / (1 + np.exp(-np.clip(odds, -700, 700)))

    def describe(self):
        return dict(
            family=self.family,
            r=self.r,
            D=self.D,
            sigma=self.sigma,
            delta=self.delta,
            **self.params,
        )


def random_rotation(dimension, rng):
    """Haar-distributed orthogonal matrix."""
    matrix, upper = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    return matrix * np.sign(np.diag(upper))


def _patch(r, low, high, offset):
    """Box over r tangent axes followed by one normal axis fixed at ``offset``."""
    return Box(np.r_[low, offset], np.r_[high, offset])


def make_dgp(
    family,
    r=2,
    D=10,
    sigma=0.05,
    delta=None,
    seed=None,
    *,
    radius=1.0,
    n_patches=2,
    gap=0.3,
    rho_obs=1.0,
    background=0.2,
):
    """Create a generator.

    Parameters
    ----------
    family : one of ``FAMILIES``.
    r : intrinsic dimension of the minority manifold (``S2cap`` requires 2).
    D : ambient dimension, at least ``r + 1``.
    sigma : noise standard deviation on every ambient axis.
    delta : separation between minority and majority supports; ``None`` uses
        ``DEFAULT_DELTA[family]``.
    seed : seeds the random embedding rotation only. Data draws use the
        generator passed to :meth:`ManifoldDGP.sample`.
    radius : sphere radius of ``S2cap`` (curvature ``1 / radius``).
    n_patches, gap : number of minority patches and gap width in ``S3``.
    rho_obs : rate at which ``S4`` training data observes interior majority rows.
    background : majority share of the uniform background in ``S1`` and ``S3``.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}.")
    if r < 1 or D < r + 1:
        raise ValueError("Require r >= 1 and D >= r + 1.")
    if sigma < 0:
        raise ValueError("sigma must be nonnegative.")
    delta = DEFAULT_DELTA[family] if delta is None else float(delta)
    m = r + 1
    params = {}
    half = np.full(r, 0.5)
    if family == "S1":
        minority = [(1.0, _patch(r, -half, half, 0.0))]
        majority = [
            (1 - background, _patch(r, -half, half, delta), True),
            (background, Box(np.full(m, -1.0), np.full(m, 1.0)), False),
        ]
    elif family == "S3":
        if n_patches < 2:
            raise ValueError("S3 needs at least two patches.")
        width = 1.0 / n_patches
        extent = 1.0 + (n_patches - 1) * gap
        starts = -extent / 2 + np.arange(n_patches) * (width + gap)

        def strip(low, high, offset):
            lower, upper = -half.copy(), half.copy()
            lower[0], upper[0] = low, high
            return _patch(r, lower, upper, offset)

        minority = [(1.0 / n_patches, strip(s, s + width, 0.0)) for s in starts]
        outer_low, outer_high = np.full(m, -1.0), np.full(m, 1.0)
        outer_low[0], outer_high[0] = -extent / 2 - 0.5, extent / 2 + 0.5
        gap_share = 0.2
        majority = [(1 - background - gap_share, strip(-extent / 2, extent / 2, delta), True)]
        majority += [
            (gap_share / (n_patches - 1), strip(s + width, s + width + gap, 0.0), True)
            for s in starts[:-1]
        ]
        majority.append((background, Box(outer_low, outer_high), False))
        params = dict(n_patches=n_patches, gap=gap)
    elif family == "S2":
        if delta >= 1:
            raise ValueError("S2 requires delta < 1.")
        minority = [(1.0, Sphere(1.0, m))]
        majority = [(0.5, Sphere(1.0 + delta, m), True), (0.5, Sphere(1.0 - delta, m), True)]
    elif family == "S2cap":
        if r != 2:
            raise ValueError("S2cap is defined for r = 2.")
        if delta >= radius:
            raise ValueError("S2cap requires delta < radius.")
        cos_angle = 1 - 1 / (2 * np.pi * radius**2)
        if cos_angle <= -1:
            raise ValueError("A unit-area cap needs radius > 0.282.")
        minority = [(1.0, Cap(radius, cos_angle))]
        majority = [
            (0.5, Cap(radius + delta, cos_angle), True),
            (0.5, Cap(radius - delta, cos_angle), True),
        ]
        params = dict(radius=radius, curvature=1 / radius)
    else:  # S4
        if delta >= 1:
            raise ValueError("S4 requires delta < 1.")
        if not 0 <= rho_obs <= 1:
            raise ValueError("rho_obs must be in [0, 1].")
        minority = [(1.0, Sphere(1.0, m))]
        majority = [(0.5, Ball(1.0 - delta, m), True), (0.5, Sphere(1.0 + delta, m), True)]
        params = dict(rho_obs=rho_obs)
    weights = np.array([w for w, *_ in majority])
    train = weights.copy()
    if family == "S4":
        train[0] *= rho_obs
    return ManifoldDGP(
        family=family,
        r=r,
        D=D,
        sigma=float(sigma),
        delta=delta,
        minority=minority,
        majority=majority,
        train_majority_weights=train / train.sum(),
        rotation=random_rotation(D, np.random.default_rng(seed)),
        params=params,
    )
