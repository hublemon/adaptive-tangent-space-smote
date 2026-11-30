# Changelog

## 0.2.0 — 2026-11-30

Breaking release. The generator, the argument names and the random stream all
changed, so **the same `random_state` does not reproduce 0.1.0 output**. The
0.1.0 sampler is kept unchanged in `experiments/legacy_v01` for comparison.

### Generator

- Anchor-centred r-simplex sampling: `r_i` of the anchor's `k_neighbors`
  neighbours are drawn without replacement and the row is a uniform
  (Dirichlet(1)) draw from the simplex they span with the anchor. The expected
  anchor weight is `1 / (r_i + 1)`; 0.1.0 averaged over the anchor and all
  seven neighbours (`1 / 8`), which pulled rows towards the neighbourhood centroid.
- `r_i = 1` is always an ambient segment, so `max_dim=1, acceptance="none",
  spread=1` has the SMOTE distribution (tested component by component against
  imbalanced-learn).
- Candidates that break a rule are rejected and redrawn. 0.1.0 shrank them
  onto the radius sphere.
- Sampling neighbours (`k_neighbors`, default 5) are separate from the
  dimension-estimation neighbours (`k_dim`, default `max(2 * max_dim + 2, 8)`).
  When `k_dim > (n_minority - 1) / 2` every anchor uses dimension one
  (`insufficient_local_data`).
- Acceptance rules are independent: contract (C), majority (M), support (S,
  new) and clique (Q, new, off by default). See `ats_smote.acceptance`.
- Generation is batched in rounds over the rows still unfinished; neighbourhood
  SVDs are batched; neighbour search switches from a kd-tree to brute force at
  12 features. Rules are decided from distance bounds when possible and by
  exact queries otherwise, with identical decisions.

### Arguments

| 0.1.0 | 0.2.0 |
| --- | --- |
| `adapt_dimension=True` | `dim_estimator="variance"` |
| `adapt_dimension=False` | `dim_estimator="fixed"` |
| `check_boundary=True` | `acceptance=("contract", "majority")` |
| `check_boundary=False` | `acceptance="none"` |
| `safety_ratio` | `majority_ratio` |
| `allow_fallback=False` | `segment_fallback=False, fallback="raise"` |
| `k_neighbors=8` | `k_neighbors=5` plus `k_dim` |

Passing a removed name raises `TypeError` naming its replacement. New
arguments: `k_dim`, `dim_estimator` (`"variance"`, `"gap"`, `"mle"`,
`"fixed"`), `projection` (`"tangent"`, `"ambient"`), `acceptance`,
`support_ratio`, `clique_ratio`, `spread`, `segment_fallback`,
`fallback="skip"`, `store_metadata`, `batch_size`, `n_jobs`.

The default acceptance is now `("contract", "majority", "support")` and the
default dimension estimator is `"gap"`, chosen by accuracy on data of known
intrinsic dimension (`results/v0.2/dimension_study`).

### Diagnostics

- `diagnostics_` keys changed: `tangent` became `simplex`;
  `boundary_rejections` and `radius_rejections` became
  `rejections = {"clique", "radius", "support", "majority"}`, counted under the
  first rule a candidate fails; new `skipped`, `rounds`, `queries`,
  `support_scale`, `support_ratio`, `neighbor_search` and `timing_seconds`
  (`knn`, `majority`, `svd`, `generate`, `accept`, `total`).
- `sample_metadata_` is a NumPy structured array (`anchor_index`, `path`,
  `dimension`, `radius`, `attempts`) instead of a list of dicts, or `None` with
  `store_metadata=False`.

### New modules

- `ats_smote.diagnose`: `diagnose(X, y)` and `format_diagnosis` report class
  sizes, local and TwoNN intrinsic dimension, minority types, 1-NN overlap,
  discrete-feature share, expected generation paths and the usage rule. Both
  are exported from the package.
- `ats_smote.bench`: generators S1, S2, S2cap, S3 and S4 with a known minority
  manifold (distance to the manifold, intrusion test, Bayes posterior) and
  geometry metrics.
- `ats_smote.acceptance`, `ats_smote.neighbors`: the rules and the two exact
  neighbour-search backends.
- `baselines/simplicial.py`: Simplicial SMOTE (re-implementation).
- `experiments/` runners driven by YAML files, resumable per task, and
  `analysis/` code that rebuilds every table and figure from the raw rows.

### Results of this release

The experiments were preregistered (`docs/PREREGISTRATION.md`). Their outcome is
negative for the method's hypotheses: tangent simplices did not improve average
precision over segments with the same rules in any tested condition, tangent
projection moved synthetic rows away from the true manifold, and the support
rule did not lower intrusion. The default configuration is not more accurate
than SMOTE. See `results/v0.2/REPORT.md` and `docs/WHEN_TO_USE.md`.

## 0.1.0 — 2026-11-20

First experimental release of Adaptive Tangent-Space SMOTE (`ats-smote`, `ats_smote`).

- Weighted local PCA dimension selection with support and stability heuristics.
- Projected convex-region sampling, majority-aware radius and distance acceptance.
- Bounded retries, segment interpolation, duplicate/error policies.
- Dense binary validation, private seeded RNG, sklearn cloning and imblearn Pipeline.
- Diagnostics, per-row provenance and three research ablations.
- Tests, quickstart, repeated-CV comparisons, scarcity/dimension studies and failure figures.
- Source/wheel packaging, MIT license and reproducibility documentation.

Limits: linear approximation, small-data evaluation, possible off-support
generation, neighborhood uncertainty, averaging concentration and altered
class-prior calibration. Ablation failures are not imputed. No PyPI publication
or academic-recognition claim. See results/REPORT.md for measured gains and losses.
