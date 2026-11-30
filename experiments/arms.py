"""Arms of the v0.2 factorial design, control arms and external comparators.

Core arms are named ``G<g>A<a>`` (generation geometry x acceptance rules):

====  ============================================================
G0    segments only (``max_dim=1``)
G1    ambient simplex, dimension fixed at two
G2    ambient simplex, adaptive dimension
G3    tangent-projected simplex, adaptive dimension (the proposal)
G4    G3's dimensions, random subspace of each neighbourhood span
G5    G3's dimension distribution, dimensions shuffled across anchors
A0    no acceptance rule
A1    contract + majority (the v0.1 rules)
A2    contract + majority + support (default)
A3    A2 + clique rule (``clique_ratio=2.0``)
====  ============================================================
"""

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from ats_smote import AdaptiveTangentSpaceSMOTE

GEOMETRY = {
    "G0": dict(max_dim=1),
    "G1": dict(projection="ambient", dim_estimator="fixed", max_dim=2),
    "G2": dict(projection="ambient"),
    "G3": {},
    "G4": {},
    "G5": {},
}
ACCEPTANCE = {
    "A0": dict(acceptance="none"),
    "A1": dict(acceptance=("contract", "majority")),
    "A2": {},
    "A3": dict(clique_ratio=2.0),
}
SPREADS = (0.1, 0.25, 0.5, 0.75)
RATIOS = (0.25, 0.5)
CLASSIFIERS = ("logistic", "knn", "rf", "hgb")


class RandomSubspaceATS(AdaptiveTangentSpaceSMOTE):
    """G4: project onto a random r_i-dimensional subspace of the neighbourhood span.

    The local dimensions are those of G3; only the directions differ. If PCA
    directions carry no information, this arm performs like G3.
    """

    _full_axes = True

    def _select_basis(self, axes, dimensions, rank, rng):
        n, width, _ = axes.shape
        keep = min(self.max_dim, width)
        mixing = rng.normal(size=(n, keep, width))
        # Only the first rank[i] principal axes span neighbourhood i.
        mixing = np.where(np.arange(width)[None, None, :] < rank[:, None, None], mixing, 0.0)
        frame = np.einsum("nkw,nwd->nkd", mixing, axes)
        # Gram-Schmidt keeps nested spans: the first r rows span a random r-subspace.
        orthonormal, _ = np.linalg.qr(frame.transpose(0, 2, 1))
        return orthonormal.transpose(0, 2, 1)


class ShuffledDimensionATS(AdaptiveTangentSpaceSMOTE):
    """G5: keep G3's distribution of local dimensions but assign them at random.

    If per-anchor estimation carries no information beyond the mix of
    dimensions, this arm performs like G3.
    """

    def _select_dimension(self, dimensions, rank, rng):
        return rng.permutation(dimensions)


_GEOMETRY_CLASS = {"G4": RandomSubspaceATS, "G5": ShuffledDimensionATS}


class SmoteVariant:
    """Adapter giving a ``smote_variants`` oversampler the ``fit_resample`` interface."""

    def __init__(self, name, random_state):
        self.name, self.random_state = name, random_state

    def fit_resample(self, X, y):
        import smote_variants

        # The package resets its logger to INFO on import and logs every call.
        logging.getLogger("smote_variants").setLevel(logging.ERROR)

        sampler = getattr(smote_variants, self.name)(proportion=1.0, random_state=self.random_state)
        return sampler.sample(np.asarray(X, dtype=float), np.asarray(y))


@dataclass(frozen=True)
class Arm:
    name: str
    group: str
    class_weight: bool = False

    def build(self, seed):
        """Return a fresh sampler, or ``None`` for arms that do not resample."""
        return _build(self.name, seed)


def core_name(geometry, acceptance):
    return f"{geometry}{acceptance}"


def _core(name, seed, **extra):
    geometry, acceptance = name[:2], name[2:4]
    cls = _GEOMETRY_CLASS.get(geometry, AdaptiveTangentSpaceSMOTE)
    return cls(random_state=seed, **GEOMETRY[geometry], **ACCEPTANCE[acceptance], **extra)


def _build(name, seed):
    if name in ("none", "class_weight"):
        return None
    if name[:1] == "G" and name[2:3] == "A":
        if name.endswith("_skip"):
            return _core(name, seed, fallback="skip")
        if "_ratio" in name:
            return _core(name, seed, sampling_strategy=float(name.split("_ratio")[1]))
        return _core(name, seed)
    if name.startswith("spread_"):
        return AdaptiveTangentSpaceSMOTE(
            max_dim=1, acceptance="none", spread=float(name.split("_")[1]), random_state=seed
        )
    from imblearn.combine import SMOTEENN, SMOTETomek
    from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler

    if name.startswith("smote_ratio"):
        return SMOTE(sampling_strategy=float(name[len("smote_ratio") :]), random_state=seed)
    simple = {
        "ros": RandomOverSampler,
        "smote": SMOTE,
        "borderline_smote": BorderlineSMOTE,
        "adasyn": ADASYN,
        "smote_enn": SMOTEENN,
        "smote_tomek": SMOTETomek,
    }
    if name in simple:
        return simple[name](random_state=seed)
    variants = {"safe_level_smote": "Safe_Level_SMOTE", "ln_smote": "LN_SMOTE", "mwmote": "MWMOTE"}
    if name in variants:
        return SmoteVariant(variants[name], seed)
    if name == "geometric_smote":
        from imblearn_extra.gsmote import GeometricSMOTE

        return GeometricSMOTE(random_state=seed)
    if name == "loras":
        from pyloras import LORAS

        return LORAS(random_state=seed)
    if name == "simplicial_smote":
        from baselines import SimplicialSMOTE

        return SimplicialSMOTE(random_state=seed)
    raise KeyError(f"Unknown arm {name!r}.")


CORE = [core_name(g, a) for g in GEOMETRY for a in ACCEPTANCE]
SKIP = ["G0A2_skip", "G3A2_skip"]
SPREAD = [f"spread_{s:.2f}" for s in SPREADS]
RATIO = [f"{base}_ratio{r}" for base in ("G3A2", "smote") for r in RATIOS]
EXTERNAL = [
    "none",
    "class_weight",
    "ros",
    "smote",
    "borderline_smote",
    "adasyn",
    "smote_enn",
    "smote_tomek",
    "safe_level_smote",
    "ln_smote",
    "mwmote",
    "geometric_smote",
    "loras",
    "simplicial_smote",
]

# Arms needed by the pre-specified contrasts P1-P7 (the spread curve of P7
# runs from random oversampling at s = 0 to G0A0, which is SMOTE, at s = 1).
CONTRAST = ["G0A2", "G1A2", "G2A2", "G3A2", "G4A2", "G5A2", "G3A1", "G3A0", "G0A0", *SPREAD, "ros"]

ARM_SETS = {
    "sweep": [*CORE, *SKIP, *SPREAD, *RATIO, *EXTERNAL],
    # G0A0 is SMOTE in distribution, so imbalanced-learn's SMOTE is not repeated here.
    "grid": [*CONTRAST, "none", "smote_enn", "geometric_smote", "simplicial_smote"],
    "contrast": CONTRAST,
    "real": [
        "G0A2",
        "G1A2",
        "G2A2",
        "G3A1",
        "G3A2",
        *SPREAD,
        "none",
        "ros",
        "smote",
        "borderline_smote",
        "adasyn",
        "smote_enn",
        "geometric_smote",
        "simplicial_smote",
    ],
    "smoke": ["none", "smote", "G0A2", "G3A2", "G4A2", "G5A2", "spread_0.50", "simplicial_smote"],
}


def group_of(name):
    if name in CORE or name in SKIP:
        return "core"
    if name in SPREAD or name in RATIO:
        return "control"
    return "external"


def get_arms(spec):
    """Resolve a named arm set or an explicit list of arm names."""
    names = ARM_SETS[spec] if isinstance(spec, str) else list(spec)
    for name in names:
        _build(name, 0)
    return [Arm(name, group_of(name), class_weight=name == "class_weight") for name in names]


def make_classifier(name, seed, weighted=False):
    """Fixed, untuned classifiers; ``weighted`` applies balanced class weights."""
    weight = "balanced" if weighted else None
    if name == "logistic":
        return LogisticRegression(max_iter=1000, class_weight=weight, random_state=seed)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=1)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, class_weight=weight, random_state=seed, n_jobs=1
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(class_weight=weight, random_state=seed)
    raise KeyError(f"Unknown classifier {name!r}.")
