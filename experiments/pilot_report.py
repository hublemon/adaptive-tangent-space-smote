"""python -m experiments.pilot_report results/v0.2/pilot

Summarise the pilot for planning only: the spread of the paired AP differences
(to set the number of replicates), run time and failures.

The means, signs and intervals of the differences are deliberately not
computed here. Defaults, rules and hypotheses are fixed before the main
experiment and are not chosen from pilot performance.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.stats import CONTRASTS, contrast_differences, required_replicates


def report(rows):
    differences = contrast_differences(rows)
    spread = differences.groupby("cell").std(ddof=1)
    needed = spread.apply(lambda column: column.map(required_replicates))
    first = rows.drop_duplicates(["cell", "rep", "arm"])
    seconds = (
        rows.groupby(["cell", "rep"])[["seconds_fit", "seconds_predict"]].sum().sum(axis=1)
        + first.groupby(["cell", "rep"])["seconds_resample"].sum()
    )
    timing = (
        seconds.groupby("cell")
        .agg(["mean", "max"])
        .rename(columns=dict(mean="task_seconds_mean", max="task_seconds_max"))
    )
    timing["arms"] = rows.groupby("cell")["arm"].nunique()
    timing["rows_per_task"] = rows.groupby(["cell", "rep"]).size().groupby("cell").mean()
    failures = rows[rows["status"] != "ok"]
    return dict(
        sd=spread,
        needed=needed,
        timing=timing,
        failures=failures.groupby(["cell", "arm", "error"]).size().rename("rows").reset_index(),
        counts=differences.groupby("cell").count(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = pd.read_csv(args.directory / "rows.csv.gz", low_memory=False)
    result = report(rows)
    pd.set_option("display.width", 200)
    print("SD of the paired AP difference per replicate (mean of kNN, RF, HGB)")
    print(result["sd"].round(4).to_string())
    print("\nReplicates needed to detect 0.01 with 80% power at two-sided 5%")
    print(result["needed"].round(0).to_string())
    print("\nSeconds per (cell, replicate) task, single thread")
    print(result["timing"].round(1).to_string())
    print(
        f"\nFailed rows: {int(result['failures']['rows'].sum()) if len(result['failures']) else 0}"
    )
    if len(result["failures"]):
        print(result["failures"].to_string(index=False))
    summary = dict(
        contrasts={name: question for name, (_, _, question) in CONTRASTS.items()},
        replicates=int(rows["rep"].nunique()),
        sd=json.loads(result["sd"].round(5).to_json(orient="index")),
        replicates_needed=json.loads(result["needed"].round(1).to_json(orient="index")),
        task_seconds=json.loads(result["timing"].round(2).to_json(orient="index")),
        failed_rows=int(result["failures"]["rows"].sum()) if len(result["failures"]) else 0,
        median_sd={name: float(np.nanmedian(result["sd"][name])) for name in result["sd"]},
    )
    (args.directory / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
