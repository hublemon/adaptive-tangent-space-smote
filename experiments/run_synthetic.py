"""python -m experiments.run_synthetic experiments/configs/<name>.yaml [--jobs 8]

Runs the synthetic benchmark described by a YAML file and writes one row per
(cell, replicate, arm, classifier).

- Every replicate is an independent dataset: a fresh embedding rotation, a
  fresh training sample and a fresh test sample with ``test_positives``
  minority rows. No data is reused across replicates and nothing is
  cross-validated.
- The test sample represents the cell's imbalance ratio IR. With
  ``test_negatives_per_positive: m`` it holds ``min(m, IR)`` negatives per
  positive, each weighted ``IR / min(m, IR)``, and the prevalence-dependent
  metrics (AP, Brier, ECE) are weighted accordingly; without the key it holds
  IR negatives per positive and no weights are used.
- A design may set its own ``replicates`` and ``classifiers``. A cell that
  belongs to several designs takes the largest replicate count and the union
  of arms and classifiers. With no classifier a cell is "sampler only": one
  row per arm with the geometry metrics and no model.
- Scaling is fitted on the training sample; samplers see scaled training rows
  only; the test sample keeps the true class distribution.
- Each (cell, replicate) is one resumable task. Rows already stored are
  skipped, so an interrupted run continues where it stopped and new arms can be
  added to finished cells without recomputing the old ones.
- A failed arm is stored with ``status="failed"`` and its error; it is never
  replaced by another value.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ats_smote.bench import make_dgp
from ats_smote.bench import metrics as bench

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

CELL_KEYS = ("family", "r", "D", "n_min", "IR", "sigma", "delta", "radius", "n_patches", "rho_obs")
SAMPLER_ONLY = "sampler_only"
FAMILY_OPTIONS = {"S2cap": ("radius",), "S3": ("n_patches",), "S4": ("rho_obs",)}
DEFAULT_OPTIONS = dict(radius=1.0, n_patches=2, rho_obs=1.0)


# ----------------------------------------------------------------------- cells


def cell_id(cell):
    text = (
        f"{cell['family']}_r{cell['r']}_D{cell['D']}_n{cell['n_min']}"
        f"_IR{cell['IR']}_s{cell['sigma']:g}"
    )
    for key, tag in (("radius", "R"), ("n_patches", "c"), ("rho_obs", "obs")):
        if key in FAMILY_OPTIONS.get(cell["family"], ()):
            text += f"_{tag}{cell[key]:g}"
    return text


def _resolve(centre, family, overrides):
    cell = dict(centre, family=family, delta=None, **DEFAULT_OPTIONS)
    cell.update(overrides)
    if cell["D"] == "r+1":
        cell["D"] = cell["r"] + 1
    cell["D"] = max(int(cell["D"]), cell["r"] + 1)
    cell["sigma"] = float(cell["sigma"])
    return cell


def expand_cells(config):
    """Cells of every design in a config, merged by id (arms are unioned)."""
    cells = {}
    centre = config["centre"]
    for design in config["designs"]:
        overrides = []
        if "cells" in design:
            overrides += [dict(c) for c in design["cells"]]
        for family in design.get("families", []):
            for key, levels in design.get("vary", {}).items():
                overrides += [{"family": family, key: level} for level in levels]
            if "grid" in design:
                (a, a_levels), (b, b_levels) = design["grid"].items()
                overrides += [{"family": family, a: x, b: y} for x in a_levels for y in b_levels]
            if "vary" not in design and "grid" not in design:
                overrides.append({"family": family})
        arms = [arm.name for arm in get_arms(design["arms"])]
        classifiers = design.get("classifiers", config["classifiers"])
        extra = config.get("extra_classifiers", {}) if classifiers else {}
        for entry in overrides:
            cell = _resolve(centre, entry.pop("family"), entry)
            key = cell_id(cell)
            stored = cells.setdefault(
                key, dict(cell, id=key, arms=[], designs=[], classifiers=[], replicates=0)
            )
            stored["arms"] += [a for a in arms if a not in stored["arms"]]
            stored["designs"].append(design["name"])
            wanted = [*extra.get(cell["family"], []), *classifiers]
            stored["classifiers"] += [c for c in wanted if c not in stored["classifiers"]]
            stored["replicates"] = max(
                stored["replicates"], int(design.get("replicates", config["replicates"]))
            )
    return list(cells.values())


def build_dgp(cell, seed, D=None):
    options = {key: cell[key] for key in FAMILY_OPTIONS.get(cell["family"], ())}
    return make_dgp(
        cell["family"],
        r=cell["r"],
        D=cell["D"] if D is None else D,
        sigma=cell["sigma"],
        delta=cell["delta"],
        seed=seed,
        **options,
    )


# ----------------------------------------------------------------------- tasks


def bayes_task(cell, config, work):
    """Bayes-optimal AP of a cell, estimated once on a large test sample."""
    path = work / "bayes" / f"{cell['id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    seed = stable_seed(config["seed"], "bayes", cell["id"])
    with threadpool_limits(limits=1):
        dgp = build_dgp(cell, seed, D=cell["r"] + 1)
        positives = int(config.get("bayes_positives", 5000))
        X, y = dgp.sample(
            positives, positives * cell["IR"], np.random.default_rng(seed + 1), split="test"
        )
        value = float(average_precision_score(y, dgp.bayes_score(X, 1 / (1 + cell["IR"]))))
    result = dict(cell=cell["id"], bayes_ap=value, delta=dgp.delta, positives=positives)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result) + "\n")
    return result


def synthetic_metrics(dgp, scaler, sampler, X_train, y_train, synthetic, reference):
    """Where the synthetic rows fall, relative to the true manifold and the training rows."""
    minority_rows = np.flatnonzero(y_train == 1)
    minority = X_train[minority_rows]
    original = scaler.inverse_transform(synthetic)
    minority_original = scaler.inverse_transform(minority)
    nearest = bench.nearest_distance(minority, synthetic)
    scale = bench.neighbor_scale(minority)
    distance, ratio = bench.manifold_distance(dgp, original)
    gain, before = bench.coverage_gain(reference, minority_original, original)
    subset = original
    if len(original) > 2000:
        subset = original[np.random.default_rng(0).choice(len(original), 2000, replace=False)]
    precision, recall = bench.improved_precision_recall(reference, subset)
    columns = dict(
        intrusion_rate=bench.intrusion_rate(dgp, original),
        manifold_distance=distance,
        manifold_distance_over_sigma=ratio,
        coverage_gain=gain,
        coverage_before=before,
        support_precision=precision,
        support_recall=recall,
        spread_nearest=float(nearest.mean() / scale),
        duplicate_fraction=float(np.mean(nearest == 0)),
    )
    metadata = getattr(sampler, "sample_metadata_", None)
    if metadata is not None and len(metadata) == len(synthetic):
        anchors = np.searchsorted(minority_rows, metadata["anchor_index"])
        columns["spread_anchor"] = bench.spread(synthetic, minority, anchors)
    dimensions = getattr(sampler, "local_dimensions_", None)
    if dimensions is not None:
        columns["dimension_accuracy"] = bench.dimension_accuracy(dimensions, dgp.r)
    return columns


def run_task(cell, rep, config, work, constant):
    """Compute the missing rows of one (cell, replicate) and store them."""
    path = work / "rows" / cell["id"] / f"rep_{rep:03d}.csv"
    stored = read_rows(path)
    done = set(zip(stored["arm"], stored["classifier"])) if len(stored) else set()
    arms = get_arms(cell["arms"])
    models = cell["classifiers"] or [SAMPLER_ONLY]
    wanted = [(arm, [c for c in models if not (arm.class_weight and c == "knn")]) for arm in arms]
    todo = [(arm, [c for c in names if (arm.name, c) not in done]) for arm, names in wanted]
    todo = [(arm, names) for arm, names in todo if names]
    if not todo:
        return 0
    data_seed = stable_seed(config["seed"], cell["id"], rep)
    rows = []
    with threadpool_limits(limits=1):
        dgp = build_dgp(cell, data_seed)
        rng = np.random.default_rng(data_seed + 1)
        n_min, n_maj = cell["n_min"], cell["n_min"] * cell["IR"]
        X_raw, y_train = dgp.sample(n_min, n_maj, rng)
        positives = int(config["test_positives"])
        per_positive = min(int(config.get("test_negatives_per_positive", cell["IR"])), cell["IR"])
        X_test_raw, y_test = dgp.sample(positives, positives * per_positive, rng, split="test")
        test_weight = None
        if per_positive != cell["IR"]:
            test_weight = np.where(y_test == 1, 1.0, cell["IR"] / per_positive)
        reference = dgp.sample_minority(int(config["reference_minority"]), rng)
        scaler = StandardScaler().fit(X_raw)
        X_train, X_test = scaler.transform(X_raw), scaler.transform(X_test_raw)
        minority_raw = X_raw[y_train == 1]
        base = dict(
            experiment=config["name"],
            cell=cell["id"],
            **{key: cell[key] for key in CELL_KEYS},
            rep=rep,
            data_seed=data_seed,
            n_train=len(y_train),
            n_train_minority=n_min,
            n_test=len(y_test),
            test_negative_weight=cell["IR"] / per_positive,
            intrusion_train=bench.intrusion_rate(dgp, minority_raw),
            manifold_distance_train=bench.manifold_distance(dgp, minority_raw)[0],
            **constant,
        )
        base["delta"] = dgp.delta
        for arm, classifiers in todo:
            arm_seed = stable_seed(data_seed, arm.name) % (2**31 - 1)
            row = dict(base, arm=arm.name, arm_group=arm.group, arm_seed=arm_seed, status="ok")
            row["error"] = ""
            X_fit, y_fit = X_train, y_train
            try:
                sampler = arm.build(arm_seed)
                if sampler is not None:
                    tick = perf_counter()
                    X_fit, y_fit = sampler.fit_resample(X_train, y_train)
                    row["seconds_resample"] = perf_counter() - tick
                    row["n_resampled"] = len(y_fit)
                    row["n_resampled_minority"] = int(np.sum(y_fit == 1))
                    row.update(sampler_columns(sampler))
                    synthetic = split_synthetic(X_train, X_fit)
                    if synthetic is not None:
                        row["n_generated"] = len(synthetic)
                        if len(synthetic):
                            row.update(
                                synthetic_metrics(
                                    dgp, scaler, sampler, X_train, y_train, synthetic, reference
                                )
                            )
            except Exception as error:  # noqa: BLE001 - failures are data, not crashes
                row.update(status="failed", error=f"sampler: {type(error).__name__}: {error}"[:300])
            for name in classifiers:
                record = dict(row, classifier=name)
                if row["status"] == "ok" and name != SAMPLER_ONLY:
                    try:
                        record.update(
                            score_classifier(
                                name,
                                arm_seed,
                                arm.class_weight,
                                X_fit,
                                y_fit,
                                X_test,
                                y_test,
                                test_weight,
                            )
                        )
                    except Exception as error:  # noqa: BLE001
                        record.update(
                            status="failed",
                            error=f"classifier: {type(error).__name__}: {error}"[:300],
                        )
                rows.append(record)
    frame = pd.concat([stored, pd.DataFrame(rows)], ignore_index=True)
    write_rows(path, frame)
    return len(rows)


def safe_task(*args):
    try:
        return run_task(*args), ""
    except Exception:  # noqa: BLE001 - report and continue with the other tasks
        return 0, traceback.format_exc()[-800:]


# ----------------------------------------------------------------------- merge


def merge(config, cells, work, output):
    """Collect every stored row of the config's cells into one compressed CSV."""
    frames = []
    for cell in cells:
        for path in sorted((work / "rows" / cell["id"]).glob("rep_*.csv")):
            frame = read_rows(path)
            frames.append(frame[frame["rep"] < cell["replicates"]])
    rows = pd.concat(frames, ignore_index=True)
    wanted = {
        (cell["id"], arm, model)
        for cell in cells
        for arm in cell["arms"]
        for model in (cell["classifiers"] or [SAMPLER_ONLY])
    }
    rows = rows[[key in wanted for key in zip(rows["cell"], rows["arm"], rows["classifier"])]]
    bayes = {
        cell["id"]: json.loads((work / "bayes" / f"{cell['id']}.json").read_text())["bayes_ap"]
        for cell in cells
    }
    rows = rows.assign(bayes_ap=rows["cell"].map(bayes))
    rows = rows.sort_values(["cell", "rep", "arm", "classifier"]).reset_index(drop=True)
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "rows.csv.gz", index=False)
    table = pd.DataFrame(
        [
            dict(
                cell=cell["id"],
                **{key: cell[key] for key in CELL_KEYS if key != "delta"},
                bayes_ap=bayes[cell["id"]],
                designs=";".join(cell["designs"]),
                replicates=cell["replicates"],
                arms=len(cell["arms"]),
                classifiers=";".join(cell["classifiers"]),
            )
            for cell in cells
        ]
    )
    table.to_csv(output / "cells.csv", index=False)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--work", type=Path, default=None, help="resumable row store")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    work = args.work or ROOT / "results" / "v0.2" / "_work" / config["name"]
    output = args.output or ROOT / "results" / "v0.2" / config["name"]
    cells = expand_cells(config)
    constant = provenance()
    most = max(cell["replicates"] for cell in cells)
    tasks = [(cell, rep) for rep in range(most) for cell in cells if rep < cell["replicates"]]
    print(
        f"{config['name']}: {len(cells)} cells, {len(tasks)} tasks; "
        f"commit {constant['git_commit'][:8]}"
        f"{' (uncommitted changes)' if constant['git_dirty'] else ''}; "
        f"preregistration {constant['preregistration_sha256'][:12] or 'absent'}",
        flush=True,
    )
    if not args.merge_only:
        started = perf_counter()
        Parallel(n_jobs=args.jobs)(delayed(bayes_task)(cell, config, work) for cell in cells)
        print(f"Bayes AP of {len(cells)} cells: {perf_counter() - started:.0f}s", flush=True)
        started = perf_counter()
        results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(safe_task)(cell, rep, config, work, constant) for cell, rep in tasks
        )
        written = crashed = 0
        for count, (rows, error) in enumerate(results, start=1):
            written += rows
            if error:
                crashed += 1
                print(f"TASK CRASH {crashed}:\n{error}", flush=True)
            if count % max(1, len(tasks) // 100) == 0 or count == len(tasks):
                elapsed = perf_counter() - started
                print(
                    f"{count}/{len(tasks)} tasks, {written} new rows, {elapsed:.0f}s elapsed, "
                    f"about {elapsed / count * (len(tasks) - count):.0f}s left",
                    flush=True,
                )
        if crashed:
            print(f"{crashed} tasks crashed; rerun to retry them.", flush=True)
    rows = merge(config, cells, work, output)
    failed = int((rows["status"] != "ok").sum())
    print(f"merged {len(rows)} rows ({failed} failed) into {output / 'rows.csv.gz'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
