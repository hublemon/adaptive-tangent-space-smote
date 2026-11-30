# Experiments

The v0.2 experiments follow `docs/DESIGN_v0.2.md` and the registered protocol
in `docs/PREREGISTRATION.md`. The v0.1 experiments are kept as an archive at the
end of this file.

## Install

```bash
python -m pip install -r requirements-reproduce.txt
python -m pip install -e '.[dev,experiments,comparators]'
python -m pip install --no-deps smote-variants==1.0.1   # see requirements-reproduce.txt
```

Every command below is run from the repository root with one thread per
process; parallelism is over independent tasks only:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Order of the v0.2 runs

| Step | Command | Output |
| --- | --- | --- |
| Stage 1 gate | `python -m experiments.stage1_gate` | `results/v0.2/stage1_gate.json` |
| Difficulty calibration | `python -m experiments.calibrate` | `results/v0.2/calibration.json` |
| Dimension estimators | `python -m experiments.dimension_study` | `results/v0.2/dimension_study/` |
| Pilot | `python -m experiments.run_synthetic experiments/configs/pilot.yaml` then `python -m experiments.pilot_report results/v0.2/pilot` | `results/v0.2/pilot/` |
| Test weighting check | `python -m experiments.check_test_weighting` | `results/v0.2/test_weighting/` |
| Main synthetic experiment | `python -m experiments.run_synthetic experiments/configs/main.yaml --jobs 8` | `results/v0.2/main/rows.csv.gz`, `cells.csv` |
| Dataset table | `python -m experiments.run_real experiments/configs/real.yaml --list` | `results/v0.2/real_datasets.csv` |
| Meta-features | `python -m experiments.run_real experiments/configs/real.yaml --meta` | `results/v0.2/real/meta_features.csv` |
| Prior classification | `python -m experiments.classify_datasets` | `results/v0.2/real/prior_classification.csv` |
| Real-data benchmark | `python -m experiments.run_real experiments/configs/real.yaml --jobs 8` | `results/v0.2/real/rows.csv.gz` |
| Cost | `python -m experiments.run_cost` (idle machine) | `results/v0.2/cost/` |
| Tables and figures | `python -m analysis.report all` | `results/v0.2/tables/`, `results/v0.2/figures/` |

The order matters for two commits: `docs/PREREGISTRATION.md` was committed
before the main synthetic experiment, and the usage rule with the prior
classification of the real datasets before the real-data benchmark. Their
hashes are in `docs/PROGRESS.md`.

## What the runners guarantee

- **Synthetic** (`run_synthetic.py`). One replicate is one independent dataset
  from a generator in `ats_smote.bench`: a fresh embedding rotation, training
  sample and test sample. Nothing is cross-validated. Scaling is fitted on the
  training sample and samplers see scaled training rows only. The test sample
  has 2,000 positives; with `test_negatives_per_positive` it has fewer
  negatives than the imbalance ratio and weights them so that AP, Brier and ECE
  estimate the population values.
- **Real** (`run_real.py`). Repeated stratified 5-fold splits shared by every
  arm; scaling, resampling and fitting on the training fold only; the test fold
  keeps its class distribution. The number of repeats depends only on dataset
  size. Each resampling call and each fit has a 30-minute limit.
- **Both.** Sampler and classifier settings are fixed defaults; nothing is
  tuned. Each (cell, replicate) or (dataset, split) is a resumable task: stored
  rows are skipped on restart. A failed or timed-out arm is stored with its
  status and error and is never replaced by another value. Every row carries
  the data seed, the arm seed, the git commit, package versions and the
  SHA-256 of `docs/PREREGISTRATION.md` at run time.
- **Cost** (`run_cost.py`). Each (method, size) is measured in a fresh
  single-threaded process: one warm-up call, then timed calls; peak resident
  memory growth over the loaded data; a 10-minute limit per call.

Row stores of unfinished runs live in `results/v0.2/_work/` and are not
committed. The data files of the real benchmark stay in scikit-learn's data
home, outside the repository; only the dataset table with checksums is
committed.

## Files

| File | Purpose |
| --- | --- |
| `arms.py` | G0–G5 × A0–A3, control arms, external comparators, classifiers |
| `common.py` | seeds, provenance, row storage, classifier scoring |
| `configs/*.yaml` | cells, arms, classifiers, replicates and seeds of each run |
| `run_synthetic.py`, `run_real.py`, `run_cost.py` | the three runners |
| `calibrate.py`, `dimension_study.py`, `pilot_report.py`, `check_test_weighting.py` | steps before registration |
| `classify_datasets.py` | applies the usage rule to the dataset meta-features |
| `stage1_gate.py` | sparse-annulus check of the rewritten generator |
| `legacy_v01/` | frozen 0.1.0 sampler |
| `../baselines/simplicial.py` | Simplicial SMOTE (re-implementation) |
| `../analysis/` | contrasts, intervals, decision rules, tables and figures |

## v0.1 archive

`run_benchmarks.py`, `geometry_study.py`, `report.py` and `datasets.py`
reproduce `results/REPORT.md` with the frozen 0.1.0 sampler
(`experiments/legacy_v01`):

```bash
python -m experiments.run_benchmarks --output results
python -m experiments.geometry_study --output results
python -m experiments.report --output results
```

That protocol used five seeds × three stratified folds on five small datasets
(four of them two-dimensional), logistic regression and a random forest, and
re-split the same data, so its fold results are not independent. The v0.2
design replaces it; see the re-diagnosis in `docs/DESIGN_v0.2.md`.
