# Adaptive Tangent-Space SMOTE

[Algorithm](docs/ALGORITHM.md) · [When to use it](docs/WHEN_TO_USE.md) ·
[v0.2 results](results/v0.2/REPORT.md) · [Preregistration](docs/PREREGISTRATION.md) ·
[Validation](docs/VALIDATION.md) · [Changelog](CHANGELOG.md)

An experimental oversampler for **dense, numeric, binary classification**, with
a pre-resampling diagnosis tool and a benchmark whose true minority manifold is
known. Distribution: **`ats-smote`** · Python import: **`ats_smote`** · version
**0.2.0**.

Each synthetic row is drawn uniformly from a simplex spanned by a minority
anchor and `r` of its nearest minority neighbours, where `r` is a local
dimension estimate; the simplex can be projected onto the local principal
axes, and candidates are filtered by rules computed from training rows. With
`r = 1` and no rules the method is exactly SMOTE, so the effect of each added
ingredient can be measured separately. This is a linear approximation, not a
curvature estimator, and the rules are heuristics on training data, not a
guarantee about the true class support.

## What the v0.2 experiments found

Hypotheses, defaults, contrasts and decision rules were registered before the
experiments ([preregistration](docs/PREREGISTRATION.md)). A difference in average
precision (AP) counts as a gain only when its whole confidence interval lies
above +0.005, and as practically equivalent when it lies within ±0.005.

**The registered hypotheses were not supported.**

- *Tangent simplices against segments with the same rules* (the primary
  contrast): +0.0020 AP, interval [−0.0014, +0.0053] (undetermined) at the flat
  benchmark centre and −0.0004 [−0.0013, +0.0006] (equivalent) at the curved
  one, over 60 independent datasets each. None of the 40 cells of the
  minority-size × intrinsic-dimension grid shows a gain.
- *Tangent projection* moved synthetic rows farther from the true manifold in
  every noisy cell, never closer.
- *The support rule* did not lower intrusion into the true majority support.
- *Against SMOTE* the default configuration was not higher at any benchmark
  centre and was lower by 0.004 to 0.012 AP at three of four. The acceptance
  rules shrink the spread of synthetic rows, and in this benchmark AP fell with
  spread. The exception is a minority class split into four clusters with
  majority rows between them, where the rules gained 0.012 AP.
- *On 26 real datasets* the primary contrast was again practically equivalent:
  +0.0012 normalised AP, interval [−0.0007, +0.0033]. The usage rule fixed
  beforehand from the synthetic results ("no dataset is expected to gain") held
  for 22 of the 26. On this collection every oversampler, SMOTE and this one
  included, scored lower AP than no resampling.
- *Cost.* At 100,000 rows the sampler is 11 to 30 times faster than 0.1.0 but
  about 125 times slower than SMOTE (9.1 s against 0.07 s), and its time grows
  faster with size. With the rules switched off it is within 2.4 times of
  SMOTE. The default configuration did not finish one million rows within the
  ten-minute limit.

So this release does **not** claim an accuracy advantage over SMOTE. What it
offers is a sampler whose ingredients can be switched independently, a
diagnosis tool, a benchmark with a known minority manifold, and the raw results
of a preregistered negative finding. Details and limits:
[results/v0.2/REPORT.md](results/v0.2/REPORT.md), [docs/WHEN_TO_USE.md](docs/WHEN_TO_USE.md).

## Install and run

Targets Python 3.10–3.13 with scikit-learn 1.7.x and imbalanced-learn 0.14.x.
Runtime bounds are in `pyproject.toml`; the versions used for the experiments
are in `requirements-reproduce.txt` and `results/v0.2/environment.json`.
No GPU or credentials are needed.

```bash
git clone https://github.com/hublemon/adaptive-tangent-space-smote.git
cd adaptive-tangent-space-smote
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

Install from source or a release wheel. This project is **not published to
PyPI**; `pip install ats-smote` is not the installation instruction.

```python
from imblearn.pipeline import Pipeline
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ats_smote import AdaptiveTangentSpaceSMOTE, diagnose, format_diagnosis

X, y = make_classification(n_samples=1200, n_features=8, n_informative=5,
                           weights=[0.9, 0.1], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=42
)

# Look before resampling: local dimensions, minority types, expected paths.
print(format_diagnosis(diagnose(X_train, y_train)))

model = Pipeline([
    ("scale", StandardScaler()),
    ("sample", AdaptiveTangentSpaceSMOTE(random_state=42)),
    ("clf", RandomForestClassifier(random_state=42)),
])
model.fit(X_train, y_train)
print(model.named_steps["sample"].diagnostics_)
```

Fit scalers and samplers only inside each training fold. The
[imbalanced-learn leakage guide](https://imbalanced-learn.org/stable/common_pitfalls.html)
explains why resampling before splitting gives misleading results.

## Contract

`fit_resample(X, y)` returns NumPy arrays with the original rows first and the
synthetic minority rows appended: exactly the requested number, fewer with
`fallback="skip"`, or a `SamplingError` with `fallback="raise"`. Inputs are
copied and converted to float64. An integer seed controls private generators;
the global NumPy state is untouched, and the output does not depend on
`batch_size` or `n_jobs`. Labels may be numbers, booleans or strings; exactly
two classes are required. Sparse matrices, categorical or mixed features,
complex values, NaN, infinity, multilabel and multiclass targets are rejected.
Integer category codes are not detected. Scale features inside a pipeline.

| Parameter | Default | Meaning |
|---|---:|---|
| `sampling_strategy` | `"auto"` | balance, a final minority/majority ratio in (0, 1], or `{minority_label: final_count}` |
| `k_neighbors` | 5 | minority neighbours a simplex may use |
| `k_dim` | `None` | neighbours for dimension estimation; `None` is `max(2·max_dim + 2, 8)` |
| `max_dim` | 3 | largest local dimension; 1 generates segments only |
| `dim_estimator` | `"gap"` | `"gap"`, `"variance"`, `"mle"` or `"fixed"` |
| `variance_threshold` | 0.9 | used by `"variance"` only |
| `projection` | `"tangent"` | `"tangent"` or `"ambient"` |
| `acceptance` | `("contract", "majority", "support")` | active rules, or `"none"` |
| `majority_ratio` | 0.8 | ρ of the contract and majority rules |
| `support_ratio` | `"auto"` | τ of the support rule |
| `clique_ratio` | `None` | c of the clique rule; `None` disables it |
| `spread` | 1.0 | multiplier of the displacement from the anchor |
| `max_attempts` | 20 | candidates per row and stage |
| `segment_fallback` | `True` | try segments after failed simplices |
| `fallback` | `"duplicate"` | `"duplicate"`, `"skip"` or `"raise"` |
| `store_metadata` | `True` | keep per-row provenance |
| `batch_size`, `n_jobs` | 4096, `None` | block size and query threads; neither changes the output |
| `random_state` | `None` | nonnegative integer seed |

When the minority class has fewer than `2·k_dim + 1` rows (17 by default) every
anchor uses dimension one: the sampler then generates filtered segments.

`diagnostics_` reports requested and generated counts, the share of each
generation path (`simplex`, `segment`, `duplicate`, `skipped`), rejections by
the first rule failed, local dimensions and their reasons, the resolved support
scale, the number of tree queries and stage timings. `sample_metadata_` is a
structured array with each row's anchor index, path, dimension, contraction
radius and attempts. Duplicate fallbacks copy observed rows and are **not**
claimed to satisfy the rules; check the duplicate share when judging diversity.

The 0.1.0 arguments `adapt_dimension`, `check_boundary`, `safety_ratio` and
`allow_fallback` were removed; passing one raises a `TypeError` that names its
replacement. **The same seed does not reproduce 0.1.0 output.** See the
[changelog](CHANGELOG.md).

## What else is in the repository

| Component | Purpose |
|---|---|
| `ats_smote.diagnose` | `diagnose(X, y)`: class sizes, local and TwoNN intrinsic dimension, safe/borderline/rare/outlier shares, 1-NN overlap, discrete-feature share, the generation paths the sampler would take, and the usage rule of [WHEN_TO_USE](docs/WHEN_TO_USE.md) |
| `ats_smote.bench` | generators S1–S4 with a known minority manifold, Bayes-optimal posterior, and metrics: intrusion rate, distance to the manifold, coverage gain, improved precision/recall, spread |
| `ats_smote.acceptance` | the four acceptance rules as independent predicates |
| `baselines/simplicial.py` | Simplicial SMOTE (re-implementation); differences from the paper are in [baselines/README.md](baselines/README.md) |
| `experiments/`, `analysis/` | configuration-driven, resumable runners and the code that rebuilds every table and figure |

## Reproduce

```bash
python -m pip install -r requirements-reproduce.txt
python -m pip install -e '.[dev,experiments,comparators]'
python -m pytest --cov=ats_smote --cov-report=term-missing
ruff check .
python examples/quickstart.py
python -m build && python -m twine check dist/*
```

The experiment commands, their order and what each runner guarantees are in
[experiments/README.md](experiments/README.md). The raw rows are committed as
`results/v0.2/*/rows.csv.gz`; `python -m analysis.report all` and
`python -m analysis.tables_md` rebuild `results/v0.2/tables`, `figures` and
`TABLES.md` from them. The real datasets are downloaded by
`imblearn.datasets.fetch_datasets()` into scikit-learn's data home and are not
redistributed here.

## Limits

- The geometry is linear and local. Sparse or disconnected neighbourhoods give
  wrong tangent estimates, and with noise in many ambient dimensions the local
  dimension estimate is unreliable (see the report).
- The acceptance rules see training rows only. They cannot identify a class
  boundary that the training data do not show.
- Oversampling changes the training prior and can worsen calibration and false
  positives at the default threshold.
- Cost is higher than SMOTE's: the rules need nearest-majority information for
  candidates that distance bounds cannot settle.
- Dense numeric binary data only.

## Provenance

Sampling from simplices of several neighbours is prior work, including
[Simplicial SMOTE](https://arxiv.org/abs/2503.03418),
[Geometric SMOTE](https://arxiv.org/abs/1709.07377) and
[LoRAS](https://doi.org/10.1007/s10994-020-05913-4). This project studies local
dimension selection, tangent projection and acceptance rules around such
sampling; it does not claim novelty for simplex sampling itself.

Original code: [MIT](LICENSE). Third-party terms and data sources:
[attributions](docs/ATTRIBUTION.md). DHS data is not used.
Project idea, requirements and ownership: **hublemon**. Code, tests and
experiments were prepared with automated development assistance (the working
arrangement is described in `docs/DESIGN_v0.2.md`); maintainer review and
academic contribution disclosure remain separate from Git authorship.
Departmental Open S/W recognition has not been verified.
