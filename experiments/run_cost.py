"""python -m experiments.run_cost [--output results/v0.2/cost]

Time and memory of ``fit_resample`` by method and problem size.

- Each (method, size) runs in a fresh process: the data are generated, the
  resident set size is noted, one warm-up call is discarded and the following
  calls are timed (five, or three from 100,000 rows). The summary uses the
  median. When the warm-up call alone takes more than ``SLOW_CALL`` seconds,
  only one further call is timed; the ``calls`` column records how many were.
- The process is single threaded (``OMP_NUM_THREADS=1`` and friends).
- Memory is the peak resident set size during the calls minus the resident set
  size after the data were loaded and the sampler's modules imported (the
  kernel's peak counter is reset at that point). It includes the returned
  array, whose size is reported as ``output_mb``. ``tracemalloc`` peaks come
  from a separate process, because tracing slows the run.
- A call that exceeds the time limit is recorded as ``timeout``; larger sizes
  of that method are then skipped and recorded as ``skipped``.
- Data: benchmark family S1 (a two-dimensional patch in ``d`` features with
  noise) or ``blobs`` (two overlapping full-dimensional Gaussians), imbalance
  ratio 20, classes balanced by the sampler.

Run it on an otherwise idle machine.
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import tracemalloc
from pathlib import Path
from queue import Empty, Queue
from time import perf_counter

import numpy as np
import pandas as pd

METHODS = {
    "smote": "SMOTE (imbalanced-learn)",
    "borderline_smote": "Borderline-SMOTE",
    "smote_enn": "SMOTE-ENN",
    "geometric_smote": "Geometric SMOTE",
    "loras": "LoRAS",
    "simplicial_smote": "Simplicial SMOTE (re-implementation)",
    "ats_v01": "ATS v0.1",
    "G3A2": "ATS v0.2 (default)",
    "G3A2_kd_tree": "ATS v0.2, kd-tree",
    "G3A2_brute": "ATS v0.2, brute force",
    "G0A2": "ATS v0.2, segments + rules",
    "G3A0": "ATS v0.2, no rules",
}
SIZES = (1_000, 10_000, 100_000, 1_000_000)
DIMENSIONS = (2, 8, 32, 128)
ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
SLOW_CALL = 60.0


def make_data(kind, n, d, seed=0, imbalance=20):
    rng = np.random.default_rng(seed)
    n_min = n // (imbalance + 1)
    n_maj = n - n_min
    if kind == "blobs":
        X = rng.normal(size=(n, d))
        X[n_min:, 0] += 2.0
        y = np.r_[np.ones(n_min, dtype=int), np.zeros(n_maj, dtype=int)]
        return X, y
    from ats_smote.bench import make_dgp

    dgp = make_dgp("S1", r=min(2, d - 1), D=d, sigma=0.05, seed=seed)
    return dgp.sample(n_min, n_maj, rng)


def build(method, seed):
    if method == "ats_v01":
        from experiments.legacy_v01 import AdaptiveTangentSpaceSMOTE

        return AdaptiveTangentSpaceSMOTE(random_state=seed)
    from experiments.arms import get_arms

    name, search = method, None
    for suffix in ("kd_tree", "brute"):
        if method.endswith("_" + suffix):
            name, search = method[: -len(suffix) - 1], suffix
    sampler = get_arms([name])[0].build(seed)
    if search:
        sampler._neighbor_search = search
    if hasattr(sampler, "store_metadata"):
        sampler.set_params(store_metadata=False)
    return sampler


def _status_kb(field):
    """A memory field of /proc/self/status in kB (Linux), or None."""
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def _reset_peak():
    """Reset the kernel's peak resident set size to the current value (Linux)."""
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
        return True
    except OSError:
        return False


def child(args):
    """Runs inside the measured process; prints one JSON line per call."""
    from sklearn.preprocessing import StandardScaler

    X, y = make_data(args.data, args.n, args.d)
    X = StandardScaler().fit_transform(X)
    build(args.method, 0)  # import the sampler's modules before the memory baseline
    # Peak memory is measured from here: data generation is not part of the sampler.
    reset = _reset_peak()
    baseline = _status_kb("VmRSS") if reset else None
    if baseline is None:
        baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.tracemalloc:
        tracemalloc.start()
    calls = args.repeats + 1
    call = 0
    while call < calls:
        sampler = build(args.method, call)
        tick = perf_counter()
        resampled, _ = sampler.fit_resample(X, y)
        seconds = perf_counter() - tick
        peak = _status_kb("VmHWM") if reset else None
        if peak is None:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record = dict(
            call=call,
            warmup=call == 0,
            seconds=seconds,
            generated=len(resampled) - len(X),
            rss_growth_mb=max(0, peak - baseline) / 1024,
            output_mb=resampled.nbytes / 2**20,
            data_mb=X.nbytes / 2**20,
        )
        diagnostics = getattr(sampler, "diagnostics_", None)
        if isinstance(diagnostics, dict) and "timing_seconds" in diagnostics:
            record.update({"stage_" + k: v for k, v in diagnostics["timing_seconds"].items()})
            record["attempts"] = diagnostics["attempts"]
            record["neighbor_search"] = diagnostics["neighbor_search"]
            record["queries_majority"] = diagnostics["queries"]["majority"]
        if args.tracemalloc:
            record["tracemalloc_peak_mb"] = tracemalloc.get_traced_memory()[1] / 2**20
        print(json.dumps(record), flush=True)
        del resampled
        if call == 0 and seconds > SLOW_CALL:
            calls = 2
        call += 1


def measure(method, data, n, d, repeats, limit, trace=False):
    """Run one configuration in a child process, killing it at the time limit."""
    command = [
        sys.executable, "-m", "experiments.run_cost", "--child", "--method", method,
        "--data", data, "--n", str(n), "--d", str(d), "--repeats", str(repeats),
    ]  # fmt: skip
    if trace:
        command.append("--tracemalloc")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **ENV},
    )
    lines = Queue()

    def pump():
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    records, status = [], "ok"
    # Data generation and scaling come before the first timed call.
    allowance = limit + 120
    while True:
        try:
            line = lines.get(timeout=allowance)
        except Empty:
            process.kill()
            status = "timeout"
            break
        if line is None:
            break
        records.append(json.loads(line))
        allowance = limit
    process.wait()
    if status == "ok" and process.returncode != 0:
        status = "failed"
    error = process.stderr.read()[-300:] if status == "failed" else ""
    return records, status, error


def slope(sizes, seconds):
    """Least-squares slope of log(time) on log(size)."""
    sizes, seconds = np.asarray(sizes, float), np.asarray(seconds, float)
    keep = np.isfinite(seconds) & (seconds > 0)
    if keep.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(sizes[keep]), np.log(seconds[keep]), 1)[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=Path("results/v0.2/cost"))
    parser.add_argument("--methods", nargs="*", default=list(METHODS))
    parser.add_argument("--sizes", nargs="*", type=int, default=list(SIZES))
    parser.add_argument("--dimensions", nargs="*", type=int, default=list(DIMENSIONS))
    parser.add_argument("--data", nargs="*", default=["S1", "blobs"])
    parser.add_argument("--limit", type=float, default=600.0, help="seconds per call")
    parser.add_argument(
        "--large-methods",
        nargs="*",
        default=None,
        help="methods to run at one million rows (default: all)",
    )
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--method")
    parser.add_argument("--n", type=int)
    parser.add_argument("--d", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tracemalloc", action="store_true")
    args = parser.parse_args(argv)
    if args.child:
        args.data = args.data[0] if isinstance(args.data, list) else args.data
        return child(args)
    args.output.mkdir(parents=True, exist_ok=True)
    runs_path = args.output / "runs.csv"
    runs = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
    done = set(zip(runs["method"], runs["data"], runs["n"], runs["d"])) if len(runs) else set()
    plan = [(data, n, 16, "n") for data in args.data for n in args.sizes]
    plan += [("S1", 10_000, d, "d") for d in args.dimensions]
    stopped = set()
    for data, n, d, axis in plan:
        for method in args.methods:
            if (method, data, n, d) in done:
                continue
            if (
                n >= 1_000_000
                and args.large_methods is not None
                and method not in args.large_methods
            ):
                continue
            repeats = 3 if n >= 100_000 else 5
            common = dict(method=method, data=data, n=n, d=d, axis=axis)
            if (method, data, axis) in stopped:
                rows = [dict(common, status="skipped", call=-1)]
            else:
                records, status, error = measure(method, data, n, d, repeats, args.limit)
                rows = [dict(common, status="ok", **record) for record in records]
                if status != "ok":
                    rows.append(dict(common, status=status, call=-1, error=error))
                    stopped.add((method, data, axis))
                elif n <= 100_000 and method.startswith(("G", "ats")):
                    traced, trace_status, _ = measure(method, data, n, d, 1, args.limit, trace=True)
                    if trace_status == "ok" and traced:
                        peak = traced[-1].get("tracemalloc_peak_mb", np.nan)
                        for row in rows:
                            row["tracemalloc_peak_mb"] = peak
            runs = pd.concat([runs, pd.DataFrame(rows)], ignore_index=True)
            runs.to_csv(runs_path, index=False)
            timed = [r["seconds"] for r in rows if r.get("status") == "ok" and not r.get("warmup")]
            shown = f"{np.median(timed):.3f}s" if timed else rows[-1]["status"]
            print(f"{data:5s} n={n:<8d} d={d:<4d} {method:18s} {shown}", flush=True)
    summarize(runs, args.output)
    return 0


def summarize(runs, output):
    """Median time and memory per configuration, and log-log slopes in n."""
    timed = runs[(runs["status"] == "ok") & (runs["warmup"] == False)]  # noqa: E712
    keys = ["method", "data", "n", "d", "axis"]
    columns = [c for c in timed.columns if c.startswith("stage_")]
    extra = [c for c in ("tracemalloc_peak_mb", "attempts", "queries_majority") if c in timed]
    summary = timed.groupby(keys).agg(
        seconds=("seconds", "median"),
        seconds_min=("seconds", "min"),
        seconds_max=("seconds", "max"),
        calls=("seconds", "size"),
        rss_growth_mb=("rss_growth_mb", "max"),
        output_mb=("output_mb", "first"),
        data_mb=("data_mb", "first"),
        generated=("generated", "first"),
        **{c: (c, "median") for c in [*columns, *extra]},
    )
    summary = summary.reset_index()
    status = runs[runs["status"] != "ok"][[*keys, "status"]].drop_duplicates(keys)
    summary = pd.concat([summary, status], ignore_index=True).sort_values(keys)
    summary["status"] = summary["status"].fillna("ok")
    summary.to_csv(output / "summary.csv", index=False)
    by_n = summary[(summary["axis"] == "n") & (summary["status"] == "ok")]
    slopes = [
        dict(
            method=method,
            data=data,
            slope=slope(part["n"], part["seconds"]),
            sizes=";".join(str(n) for n in part["n"]),
        )
        for (method, data), part in by_n.groupby(["method", "data"])
    ]
    pd.DataFrame(slopes).to_csv(output / "slopes.csv", index=False)
    return summary


if __name__ == "__main__":
    sys.exit(main())
