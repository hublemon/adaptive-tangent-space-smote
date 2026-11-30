# Algorithm and code review guide (v0.2)

Scope: dense numeric features, two classes, Euclidean geometry, a linear
(tangent-plane) approximation of the minority manifold. There is no curvature
term, no categorical handling and no multiclass extension. The 0.1.0 algorithm
is described in the `v0.1.0` tag and kept runnable in `experiments/legacy_v01`.

Notation: minority rows `x_1..x_m` in `d` features, majority rows `M`,
`d_min(z)` and `d_maj(z)` the distances from `z` to the nearest training
minority and majority row.

## 1. Neighbours

For each minority row the `K = max(k_neighbors, k_dim)` nearest other minority
rows are found once. A row is excluded by index, so exact duplicates remain
neighbours at distance zero. The first `k_neighbors` (default 5) are the
*sampling neighbours* `N_i`; the first `k_dim` (default `max(2 max_dim + 2, 8)`)
are the *dimension neighbours*.

Search is exact. With fewer than 12 features a kd-tree is used, otherwise
blocked brute force; both return the same neighbours
(`ats_smote.neighbors`).

## 2. Local dimension and axes

If `max_dim = 1` nothing is estimated. If `k_dim > (m - 1) / 2` the
neighbourhood would be a large part of the class, so every anchor gets
`r_i = 1` (`insufficient_local_data`).

Otherwise, with offsets `o_j = x_j - x_i` over the anchor (zero offset) and its
dimension neighbours, `h` the median positive offset norm,
`w_j ∝ exp(-||o_j||² / 2h²)` and `c = Σ w_j o_j`, the SVD of the rows
`sqrt(w_j)(o_j - c)` gives variances `λ_1 ≥ λ_2 ≥ …` and principal axes. The
numerical rank keeps singular values above `1e-10` times the largest.

`dim_estimator` selects `r_i`:

| Value | Rule |
| --- | --- |
| `"gap"` (default) | `argmax_j λ_j / λ_{j+1}` over `j ≤ min(max_dim, rank)` for which a `(j+1)`-th eigenvalue exists. An exactly rank-deficient neighbourhood returns its rank; with `d` features the estimate is at most `d - 1`. |
| `"variance"` | smallest `j` whose cumulative variance share reaches `variance_threshold`; reset to 1 unless the estimate is unchanged after removing the furthest neighbour and `λ_j ≥ 1.1 λ_{j+1}` (the 0.1 rule). |
| `"mle"` | Levina–Bickel estimate from the neighbour distances, with the inverse estimates averaged over the anchor and its neighbours, rounded. |
| `"fixed"` | `min(max_dim, rank)`. |

Every adaptive estimate of two or more needs `r_i + 2` distinct rows in the
neighbourhood, otherwise `r_i = 1` (`uncertain`). Finally
`r_i ≤ min(max_dim, rank, k_neighbors)`. An anchor whose sampling neighbours all
coincide with it cannot move (`zero_rank`).

The default estimator was chosen by accuracy on data of known intrinsic
dimension (`results/v0.2/dimension_study`). At the benchmark's centre noise
level none of the three estimators is accurate; see `results/v0.2/REPORT.md`.

## 3. Generation

For each requested row an anchor `x_i` is drawn uniformly. `r_i` of its
sampling neighbours are drawn without replacement, `S ⊂ N_i`, and

    x~ = x_i + s · P_i Σ_{j∈S} w_j (x_j − x_i),   (w_0, w_S) ~ Dirichlet(1,…,1)

- The weights are uniform on the simplex spanned by the anchor and `S`. The
  anchor's expected weight is `1 / (r_i + 1)`.
- `P_i = U_i U_iᵀ` with `U_i` the leading `r_i` local axes
  (`projection="tangent"`) or `P_i = I` (`"ambient"`).
- With `r_i = 1` the row is always the ambient segment point
  `x_i + s·u·(x_j − x_i)`, `u ~ U(0,1)`. So `max_dim=1`, `acceptance="none"`,
  `spread=1` has exactly the SMOTE distribution: uniform anchor, uniform
  neighbour among the five nearest, uniform coefficient.
- `s = spread ∈ (0, 1]` scales the displacement.

Tangent projection is an orthogonal projection of the displacement, so it never
lengthens it, but the projected point can leave the convex hull of the vertices.

## 4. Acceptance rules

Rules are evaluated in this order and a rejected candidate is counted under
the first rule it fails (`diagnostics_["rejections"]`).

| Rule | Switch | Accept when | Counter |
| --- | --- | --- | --- |
| Q clique | `clique_ratio=c` | every pair among the anchor and `S` is within `c·h_i`, `h_i` the anchor's median sampling-neighbour distance | `clique` |
| C contract | `"contract"` | `‖x~ − x_i‖ ≤ ρ · d_maj(x_i)` | `radius` |
| S support | `"support"` | `d_min(x~) ≤ τ·h`, `h` the median nearest-neighbour distance among minority rows | `support` |
| M majority | `"majority"` | `d_min(x~) < ρ · d_maj(x~)` | `majority` |

`ρ = majority_ratio` (0.8). `τ = support_ratio`; `"auto"` sets it to the 95th
percentile of the minority nearest-neighbour distances divided by their median,
so about 95% of the training rows would pass S against the others.

A rejected candidate is redrawn (new neighbours and weights). It is never
shrunk towards the anchor. The rules use training rows only: they cannot detect
a class boundary that the training data do not show.

**Deciding rules without tree queries.** The anchor and the selected vertices
are minority rows with known majority distances, so for a candidate

    d_min(x~) ≤ min_v ‖x~ − v‖,
    max_v (d_maj(v) − ‖x~ − v‖) ≤ d_maj(x~) ≤ min_v (d_maj(v) + ‖x~ − v‖).

When these bounds settle S or M the tree is not queried. Otherwise `d_min` is
queried exactly, and M is decided by whether any majority row lies within
`d_min(x~) / ρ` (a bounded range count on the kd-tree). Decisions are the same
as direct evaluation; `tests/test_sampler.py` compares both paths.

## 5. Rounds and fallback

Generation proceeds in rounds over the rows not yet filled. Each round draws
one candidate per unfinished row, in blocks of `batch_size`, and tests them
together. A row that has had `max_attempts` rejected simplex candidates moves
to the segment stage (`segment_fallback`), with a new budget of `max_attempts`.
A row that exhausts its last stage follows `fallback`:

- `"duplicate"`: copy the anchor (not claimed to satisfy the rules),
- `"skip"`: return fewer rows than requested,
- `"raise"`: `SamplingError`.

Random numbers are drawn per round for all unfinished rows, so the output does
not depend on `batch_size` or `n_jobs`. It does differ from 0.1.0 for the same
seed.

## 6. Invariance

Every rule compares Euclidean distances through relative thresholds, and local
PCA is rotation equivariant. For a rotation `Q`, a shift `b` and `c > 0`:
`ATS(X Qᵀ + b) = ATS(X) Qᵀ + b` and `ATS(cX) = c·ATS(X)` for the same seed, up to
rounding (`tests/test_properties.py`). Feature-wise rescaling changes the method;
standardise inside a pipeline.

## 7. Cost

With `m` minority rows, `G` generated rows, `A` average attempts per row and
`Q(n)` the cost of one neighbour query among `n` rows:

| Stage (`timing_seconds`) | Work |
| --- | --- |
| `knn` | `m · Q(m)` |
| `majority` | build the majority index, `m · Q(|M|)` |
| `svd` | `m · k_dim · d · min(k_dim, d)` |
| `generate` | `G · A · r · d` |
| `accept` | `G · A · r · d` for the bounds, plus exact queries only for candidates the bounds do not settle |

Extra memory is `O(m (k_dim + max_dim · d))` for neighbours and axes plus
`O(batch_size · r · d)` per block; `sample_metadata_` is a structured array and
can be switched off.

## 8. Review order

1. `src/ats_smote/validation.py`: inputs, parameters, requested counts.
2. `acceptance.py`: the four rules as predicates, and the support scale.
3. `neighbors.py`: the two search backends.
4. `geometry.py`: batched weighted PCA and the dimension estimators.
5. `sampler.py`: `_local_state` (geometry), `_generate` (rounds and fallback),
   `_propose` (simplex draw and projection), `_accept` (rules and bounds).
6. `diagnose.py`: the pre-resampling report.
7. `bench/dgp.py`, `bench/metrics.py`: generators with a known manifold and the
   geometry metrics.
8. `tests/`: `test_properties.py` (equivariance, SMOTE equivalence, simplex
   containment), `test_sampler.py` (rule compliance by brute force, fallbacks),
   `test_bench.py` (densities against Monte Carlo), `test_runner.py`
   (resumable experiment smoke test).
9. `experiments/` and `analysis/`: see `experiments/README.md`.
