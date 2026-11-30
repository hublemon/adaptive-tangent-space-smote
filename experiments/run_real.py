"""python -m experiments.run_real experiments/configs/real.yaml [--jobs 8]

Real-data benchmark on the 27 datasets of ``imblearn.datasets.fetch_datasets``.

- Outer evaluation: repeated stratified k-fold with splits shared by every
  arm. The number of repeats depends only on the dataset's size, through
  ``split_tiers`` (training rows x features). Datasets with more than
  ``exclude_train_rows_above`` training rows are not run.
- Scaling, resampling and fitting use the training fold only; the test fold
  keeps its class distribution and is never resampled.
- Sampler settings are the registered defaults; nothing is tuned.
- Each (dataset, split) is one resumable task. A fit that fails or exceeds
  ``fit_seconds_limit`` is stored as failed and never replaced.
- ``--list`` writes the dataset table (sizes, imbalance ratio, checksums) and
  ``--meta`` the meta-features, without training any model.

The data files stay in scikit-learn's data home, outside this repository.
"""

import argparse
import hashlib
import signal
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ats_smote.bench import metrics as bench
from ats_smote.diagnose import diagnose

from .arms import get_arms
from .common import (
    ROOT,
    provenance,
    read_rows,
    sampler_columns,
    score_classifier,
    split_synthetic,
    stable_seed,
    write_rows,
)

OUTPUT = ROOT / "results" / "v0.2"


class FitTimeout(Exception):
    pass


@contextmanager
def time_limit(seconds):
    """Raise ``FitTimeout`` in this process after ``seconds`` (POSIX only)."""

    def handler(signum, frame):
        raise FitTimeout(f"exceeded {seconds:.0f} s")

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def load_datasets():
    """The benchmark as ``{name: (X, y)}`` with minority label 1, plus file checksums."""
    from imblearn.datasets import fetch_datasets
    from sklearn.datasets import get_data_home

    bunches = fetch_datasets()
    home = Path(get_data_home()) / "zenodo"
    data, checksums = {}, {}
    for position, (name, bunch) in enumerate(bunches.items(), start=1):
        data[name] = (np.asarray(bunch.data, dtype=float), (bunch.target == 1).astype(int))
        path = home / f"x{position}data.npz"
        checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""
    return data, checksums


def repeats_for(cost, config):
    """Repeats of the k-fold split for a dataset of the given training cost."""
    for tier in config["split_tiers"]:
        if tier["max_cost"] is None or cost <= tier["max_cost"]:
            return int(tier["n_repeats"])
    raise ValueError("split_tiers must end with a tier without max_cost.")


def dataset_table(data, checksums, config):
    """Sizes, flags and the size-based evaluation plan of every dataset."""
    rows = []
    for name, (X, y) in data.items():
        n_min = int(y.sum())
        train_rows = int(round(len(y) * (1 - 1 / config["n_splits"])))
        cost = train_rows * X.shape[1]
        excluded = train_rows > config["exclude_train_rows_above"]
        rows.append(
            dict(
                dataset=name,
                n_samples=len(y),
                n_features=X.shape[1],
                n_minority=n_min,
                imbalance_ratio=round((len(y) - n_min) / n_min, 2),
                train_minority=int(n_min * (1 - 1 / config["n_splits"])),
                test_minority_per_split=round(n_min / config["n_splits"], 1),
                discrete_feature_share=round(
                    float(np.mean([len(np.unique(X[:, j])) <= 10 for j in range(X.shape[1])])), 3
                ),
                train_cost=cost,
                excluded=excluded,
                n_repeats=0 if excluded else repeats_for(cost, config),
                sha256=checksums[name],
            )
        )
    table = pd.DataFrame(rows)
    table["mostly_discrete"] = table["discrete_feature_share"] > 0.5
    table["few_test_positives"] = table["test_minority_per_split"] < 10
    return table


def meta_features(name, X, y, seed):
    """Dataset-level meta-features from the features and labels only (no model is trained)."""
    with threadpool_limits(limits=1):
        summary = diagnose(X, y, random_state=seed)["summary"]
    return dict(dataset=name, **summary)


def splits_for(y, config, n_repeats):
    cv = RepeatedStratifiedKFold(
        n_splits=config["n_splits"], n_repeats=n_repeats, random_state=config["seed"]
    )
    return list(cv.split(np.zeros(len(y)), y))


def run_task(name, X, y, split, train, test, config, work, constant):
    path = work / "rows" / name / f"split_{split:02d}.csv"
    stored = read_rows(path)
    done = set(zip(stored["arm"], stored["classifier"])) if len(stored) else set()
    arms = get_arms(config["arms"])
    todo = []
    for arm in arms:
        names = [
            c
            for c in config["classifiers"]
            if not (arm.class_weight and c == "knn") and (arm.name, c) not in done
        ]
        if names:
            todo.append((arm, names))
    if not todo:
        return 0
    limit = float(config["fit_seconds_limit"])
    rows = []
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(X[train])
        X_train, X_test = scaler.transform(X[train]), scaler.transform(X[test])
        y_train, y_test = y[train], y[test]
        minority = X_train[y_train == 1]
        base = dict(
            experiment=config["name"],
            dataset=name,
            split=split,
            repeat=split // config["n_splits"],
            fold=split % config["n_splits"],
            split_id=hashlib.sha256(np.r_[train, -1, test].astype("<i8").tobytes()).hexdigest()[
                :16
            ],
            n_train=len(train),
            n_test=len(test),
            n_train_minority=int(y_train.sum()),
            n_test_minority=int(y_test.sum()),
            test_prevalence=float(y_test.mean()),
            n_features=X.shape[1],
            **constant,
        )
        for arm in todo:
            arm, classifiers = arm
            arm_seed = stable_seed(config["seed"], name, split, arm.name) % (2**31 - 1)
            row = dict(base, arm=arm.name, arm_group=arm.group, arm_seed=arm_seed, status="ok")
            row["error"] = ""
            X_fit, y_fit = X_train, y_train
            try:
                sampler = arm.build(arm_seed)
                if sampler is not None:
                    tick = perf_counter()
                    with time_limit(limit):
                        X_fit, y_fit = sampler.fit_resample(X_train, y_train)
                    row["seconds_resample"] = perf_counter() - tick
                    row["n_resampled"] = len(y_fit)
                    row["n_resampled_minority"] = int(np.sum(y_fit == 1))
                    row.update(sampler_columns(sampler))
                    synthetic = split_synthetic(X_train, X_fit)
                    if synthetic is not None:
                        row["n_generated"] = len(synthetic)
                        if len(synthetic):
                            nearest = bench.nearest_distance(minority, synthetic)
                            row["spread_nearest"] = float(
                                nearest.mean() / bench.neighbor_scale(minority)
                            )
                            row["duplicate_fraction"] = float(np.mean(nearest == 0))
            except FitTimeout as error:
                row.update(status="timeout", error=f"sampler: {error}")
            except Exception as error:  # noqa: BLE001 - failures are data, not crashes
                row.update(status="failed", error=f"sampler: {type(error).__name__}: {error}"[:300])
            for classifier in classifiers:
                record = dict(row, classifier=classifier)
                if row["status"] == "ok":
                    try:
                        with time_limit(limit):
                            record.update(
                                score_classifier(
                                    classifier,
                                    arm_seed,
                                    arm.class_weight,
                                    X_fit,
                                    y_fit,
                                    X_test,
                                    y_test,
                                )
                            )
                    except FitTimeout as error:
                        record.update(status="timeout", error=f"classifier: {error}")
                    except Exception as error:  # noqa: BLE001
                        record.update(
                            status="failed",
                            error=f"classifier: {type(error).__name__}: {error}"[:300],
                        )
                rows.append(record)
    write_rows(path, pd.concat([stored, pd.DataFrame(rows)], ignore_index=True))
    return len(rows)


def safe_task(*args):
    try:
        return args[0], args[3], run_task(*args), ""
    except Exception:  # noqa: BLE001 - report and continue with the other tasks
        return args[0], args[3], 0, traceback.format_exc()[-800:]


def merge(config, table, work, output):
    frames = [
        read_rows(path)
        for name in table["dataset"]
        for path in sorted((work / "rows" / name).glob("split_*.csv"))
    ]
    frames = [frame for frame in frames if len(frame)]
    rows = pd.concat(frames, ignore_index=True)
    wanted = {arm.name for arm in get_arms(config["arms"])}
    rows = rows[rows["arm"].isin(wanted) & rows["classifier"].isin(config["classifiers"])]
    rows = rows.sort_values(["dataset", "split", "arm", "classifier"]).reset_index(drop=True)
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "rows.csv.gz", index=False)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--list", action="store_true", help="write the dataset table and stop")
    parser.add_argument("--meta", action="store_true", help="write meta-features and stop")
    parser.add_argument("--datasets", nargs="*", default=None, help="restrict to these datasets")
    parser.add_argument("--max-splits", type=int, default=None, help="first splits only (timing)")
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    work = args.work or OUTPUT / "_work" / config["name"]
    output = args.output or OUTPUT / config["name"]
    data, checksums = load_datasets()
    table = dataset_table(data, checksums, config)
    if args.list:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        table.to_csv(OUTPUT / "real_datasets.csv", index=False)
        print(table.drop(columns="sha256").to_string(index=False))
        return 0
    if args.meta:
        features = Parallel(n_jobs=args.jobs)(
            delayed(meta_features)(name, *data[name], config["seed"]) for name in table["dataset"]
        )
        frame = pd.DataFrame(features).merge(
            table[["dataset", "train_minority", "mostly_discrete"]], on="dataset"
        )
        output.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output / "meta_features.csv", index=False)
        print(frame.round(3).to_string(index=False))
        return 0
    table = table[~table["excluded"]]
    if args.datasets:
        table = table[table["dataset"].isin(args.datasets)]
    # Small datasets first; the largest run last.
    table = table.sort_values("train_cost")
    constant = provenance()
    tasks = []
    for record in table.itertuples():
        X, y = data[record.dataset]
        splits = splits_for(y, config, record.n_repeats)
        if args.max_splits is not None:
            splits = splits[: args.max_splits]
        tasks += [
            (record.dataset, X, y, index, train, test) for index, (train, test) in enumerate(splits)
        ]
    print(
        f"{config['name']}: {len(table)} datasets, {len(tasks)} tasks; commit "
        f"{constant['git_commit'][:8]}{' (uncommitted changes)' if constant['git_dirty'] else ''}; "
        f"preregistration {constant['preregistration_sha256'][:12] or 'absent'}",
        flush=True,
    )
    started = perf_counter()
    results = Parallel(n_jobs=args.jobs, return_as="generator_unordered", max_nbytes=None)(
        delayed(safe_task)(*task, config, work, constant) for task in tasks
    )
    written = 0
    for count, (name, split, rows, error) in enumerate(results, start=1):
        written += rows
        if error:
            print(f"TASK CRASH {name} split {split}:\n{error}", flush=True)
        elapsed = perf_counter() - started
        print(
            f"{count}/{len(tasks)} {name} split {split}: {rows} rows; {elapsed:.0f}s elapsed",
            flush=True,
        )
    rows = merge(config, table, work, output)
    bad = rows[rows["status"] != "ok"]
    print(f"merged {len(rows)} rows ({len(bad)} not ok) into {output / 'rows.csv.gz'}", flush=True)
    if len(bad):
        print(bad.groupby(["dataset", "arm", "status"]).size().to_string(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
