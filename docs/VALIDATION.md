# Validation evidence

Two sections: version 0.2.0 (2026-11-30) and, below it, the unchanged record
for version 0.1.0 (2026-11-20). Every command listed was run; nothing here is
a remote CI result unless it says so.

## Version 0.2.0 — 2026-11-30

Machine: Linux 6.8, Intel i7-11800H (8 cores), 15 GB. The experiment
environment is Python 3.10.12 with numpy 2.2.6, scipy 1.15.3, scikit-learn
1.7.2 and imbalanced-learn 0.14.0 (`requirements-reproduce.txt`,
`results/v0.2/environment.json`).

### The CI commands, run locally

These are the steps of `.github/workflows/ci.yml`. The local runs in this
table were made before anything was pushed; the remote runs are under
"Remote CI" below.

| Command | Experiment environment (all extras) | Fresh venv, `pip install -e '.[dev,experiments]'`, Python 3.10.12 | Same, Python 3.12.13 |
|---|---|---|---|
| `python -m pytest --cov=ats_smote --cov-report=term-missing` | 279 passed | 273 passed, 6 skipped | 273 passed, 6 skipped |
| `ruff check .` | passed | passed | passed |
| `python examples/quickstart.py` | exit 0 | exit 0 | exit 0 |
| `python -m build` | sdist and wheel built | not run | not run |
| `python -m twine check dist/*` | both passed | not run | not run |

- The fresh environments resolved numpy 2.2.6 / scipy 1.15.3 (Python 3.10) and
  numpy 2.5.5 / scipy 1.18.1 (Python 3.12), with scikit-learn 1.7.2 and
  imbalanced-learn 0.14.2. Python 3.11 and 3.13 were not tried locally.
- The 6 skipped tests need the `comparators` extra (baycomp, smote-variants,
  imbalanced-learn-extra, pyloras), which the CI workflow does not install.
- Statement coverage of `src/ats_smote` is 98% (1,009 statements, 23 missed);
  `sampler.py`, `acceptance.py` and `validation.py` are at 100%.
- Quickstart output was identical in both fresh environments apart from
  timings: AP 0.5694, balanced accuracy 0.8000, 328 synthetic rows
  (209 simplex, 119 segment, 0 duplicate) from 635 attempts.
- The Python block in `README.md` ran without error.
- The wheel (37 kB) was installed into a separate Python 3.12 environment; the
  module loaded from site-packages and `fit_resample` ran. The sdist is 21.8 MB
  because it carries the raw result rows (`results/v0.2/main/rows.csv.gz` is
  16.2 MB).
- `pip check` reports no conflict in the fresh environments. In the experiment
  environment it reports the undeclared-but-unused dependencies of
  smote-variants (tensorflow, keras, mkl, statistics), which was installed
  with `--no-deps` on purpose (`docs/PROGRESS.md`, decision D4).

### What the 279 tests cover

| File | Tests | Subject |
|---|---:|---|
| `test_sampler.py` | 87 | API, row counts, seeds, fallbacks, removed arguments, metadata, diagnostics, acceptance rules, independence from `batch_size` and `n_jobs`, kd-tree and brute-force agreement |
| `test_properties.py` | 48 | equivariance under rigid motion and scaling, SMOTE equivalence at `max_dim=1` without rules, simplex and projection invariants, experiment hooks |
| `test_geometry.py` | 17 | local PCA and the four dimension estimators |
| `test_bench.py` | 31 | generators S1–S4, Bayes posterior, benchmark metrics |
| `test_baselines.py` | 10 | Simplicial SMOTE (re-implementation) |
| `test_runner.py`, `test_experiments.py` | 61 | arms, configurations, resumable runners, weighted test metrics |
| `test_analysis.py`, `test_report.py`, `test_real_and_diagnose.py` | 24 | contrasts, intervals and verdicts, multiple-comparison corrections, table and report builders, `diagnose` |
| `test_pipeline.py` | 1 | use inside an imbalanced-learn `Pipeline` with cross-validation |

### Experiments

- Stage-1 gate (`results/v0.2/stage1_gate.json`): on the sparse annulus the
  intrusion rate of the candidate generator without rules is 0.503, against
  0.992 for the 0.1.0 generator and 0.267 for SMOTE.
- Synthetic main run: 86 cells, 2,640 (cell, replicate) jobs, 146,340 rows, no
  failure. All rows carry commit `f83c00d`, a clean working tree and the
  SHA-256 of the preregistration.
- Real data: 26 datasets, 370 splits, 25,160 rows, no failure and no timeout.
  All rows carry commit `74abfa2` and a clean working tree. `protein_homo` was
  excluded by the size rule registered beforehand.
- Cost: 125 (method, data, size) measurements, 123 completed and 2 stopped at
  the 600-second limit (the default configuration and its kd-tree variant at
  one million rows).
- Order of commitments: the preregistration was committed before the main
  run and the usage rule before the real-data run. Hashes and file checksums
  are in `docs/PROGRESS.md`.
- `python -m analysis.report all` and `python -m analysis.tables_md` were
  rerun on the committed rows. Every table and figure came out byte-identical
  except the Bayesian signed-rank probabilities in `real_cross_dataset.csv`,
  `real_cross_dataset_by_classifier.csv` and the matching column of
  `TABLES.md`. Those are Monte Carlo estimates (50,000 draws); the seed in the
  registered `analysis/stats.py` does not reach baycomp's sampler, so they
  move by about 0.001 between runs (P1: 0.9993 and 0.9991 inside the ROPE).
  The registered module was left unchanged, and the committed files are the
  ones from the original analysis run. No verdict uses these probabilities.

The findings are in `results/v0.2/REPORT.md`. The registered hypotheses were
not supported; no superiority over SMOTE is claimed.

### Remote CI

`main` (`32de9e5..82bcfdd`) and then the tag `v0.2.0` were pushed on
2026-11-30, at 22:36 and 22:39 KST. Each push started the workflow on commit
`82bcfdd`, and both runs succeeded on all four Python versions.

| Run | Trigger | Python 3.10 | 3.11 | 3.12 | 3.13 |
|---|---|---|---|---|---|
| [46430114830](https://github.com/hublemon/adaptive-tangent-space-smote/actions/runs/46430114830) | push to `main` | success | success | success | success |
| [46430537188](https://github.com/hublemon/adaptive-tangent-space-smote/actions/runs/46430537188) | push of `v0.2.0` | success | success | success | success |

In all eight jobs pytest reported 273 passed and 6 skipped with 98% coverage
of 1,009 statements, `ruff check .` passed, the quickstart exited 0, and
`twine check` passed for the wheel and the sdist. The 6 skipped tests are the
ones that need the `comparators` extra, as in the fresh local environments.

The commit that adds this section comes after the tag. The tag itself still
points at `82bcfdd`, the commit both runs tested.

### Not verified

- Python 3.11 and 3.13 locally; they were checked only by the remote runs
  above.
- The tests that need the `comparators` extra on any Python other than
  3.10.12; the remote workflow does not install that extra.
- Timings on another machine. The cost figures are single-machine,
  single-thread measurements.
- The three smote-variants comparators were run only with the dependency set
  described in D4.

## Version 0.1.0 — 2026-11-20

Local execution: Linux; Python 3.10.12 for experiments. Numerical dependencies are pinned in
requirements-reproduce.txt; the complete experiment environment is in
results/environment.json. Tests and commands were actually executed.

## Package and behavior

- Editable installation into both the development environment and a newly
  created, isolated virtual environment passed. The clean install used
  `pip install -c requirements-reproduce.txt -e '.[dev,experiments]'` with build isolation.
- `python -m pytest --cov=ats_smote --cov-report=term-missing`: **54 passed**, runtime
  package statement coverage **98% (224/228)**. Tests cover exact row counts,
  input preservation, label handling, seed/global-RNG behavior, clone/set_params,
  tangent/segment geometry, safety/radius, small/duplicate samples, bounded
  rejection, invalid inputs, repeated fits, and Pipeline/CV leakage prevention.
- `ruff check .`: passed. `pip check`: no broken requirements.
- `python examples/quickstart.py`: AP **0.5681**, balanced accuracy **0.7937**;
  420 training and 180 untouched test rows. Added rows: 248 tangent, 80 segment,
  0 duplicate. 1,305 boundary rejections out of 1,633 attempts.
- The complete Python block in README.md was executed successfully.
- Additional isolated Python **3.11.15, 3.12.13 and 3.13.14** environments each
  passed all **54 tests** and quickstart. All four Python versions produced the
  same displayed quickstart metrics and path/rejection counts with the pinned
  numerical libraries. This is local compatibility evidence, not a remote CI run.
- Source distribution and wheel build, `twine check`, archive-content checks
  and installation from the wheel passed. The installed module was verified
  to load from site-packages rather than the development source tree.

## Experiments

- Fixed seeds 0–4 × 3 stratified folds × 5 datasets × 12 methods × 2 classifiers:
  **1,800 recorded model evaluations**, 1,656 successful and 144 explicit failures.
- All **150 ATS evaluations** succeeded. Removing fallback failed on 71 of 75
  splits (142 model rows). ADASYN failed on one moons split (2 model rows).
- **360** seed-0 smoke evaluations matched the corresponding full-run rows
  exactly, excluding runtime. Split identities and 75 disjoint train/test
  partitions were checked. Repeated CV folds across seeds are not independent.
- 35 scarcity experiments (7 minority sample counts × 5 seeds) and 10 controlled
  intrinsic-dimension experiments were executed. Line recovery was 100%; plane
  recovery averaged 98.2%. These noiseless checks do not establish accuracy on
  noisy or unknown manifolds.
- A separate adversarial missing-boundary case accepted 88 candidates, of which
  87 (98.86%) entered the unobserved true majority region. A test preserves this
  counterexample to any claim that empirical safety proves true support.

The largest mean ATS-vs-SMOTE AP gain in this suite is sparse-annulus Random
Forest: 0.4288 versus 0.3401. Breast-cancer results are slightly worse for ATS:
0.9888 versus 0.9893 (Random Forest), 0.9940 versus 0.9941 (logistic regression).
No significance or overall superiority claim is made. Full paired results,
ablation tables, false positives, Brier scores and geometry are in results/REPORT.md
and the accompanying CSV files.

## Issues found and resolved

The initial environment lacked a sufficiently recent setuptools and wheel;
installing the declared build backend resolved editable installation. An initial
ablation test incorrectly required boundary checks to change output for widely
separated classes; it now exercises a nearby-class case and passes. Source
distribution inspection found examples/experiments were omitted by default;
MANIFEST.in now includes the reproducibility materials. No sampler defaults were
changed in response to benchmark scores.

When 0.1.0 was prepared the CI workflow could not be pushed (the credential
lacked the `workflow` scope). It was added afterwards through the GitHub web
interface (commit `32de9e5`) and its one run, on the 0.1.0 code, succeeded.
`docs/github-actions-ci.yml` is an identical copy of `.github/workflows/ci.yml`.
