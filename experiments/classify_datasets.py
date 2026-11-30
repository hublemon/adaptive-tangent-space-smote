"""python -m experiments.classify_datasets

Apply the usage rule (``ats_smote.diagnose.USAGE_RULE``) to the meta-features of
the real datasets and write the prior classification "gain" / "no gain".

This uses dataset features and labels only. It is run, and its output
committed, before any model is trained on the real data.
"""

import argparse
from pathlib import Path

import pandas as pd

from ats_smote import diagnose as diagnosis

from .common import ROOT


def classify(meta, rule=None):
    rule = diagnosis.USAGE_RULE if rule is None else rule
    if rule is None:
        raise SystemExit("USAGE_RULE is not defined yet.")
    records = []
    for row in meta.to_dict("records"):
        outcome = diagnosis.evaluate_usage_rule(row, rule)
        record = dict(dataset=row["dataset"], expected=outcome["expected"])
        for name, check in outcome["conditions"].items():
            record[f"{name}_value"] = check["value"]
            record[f"{name}_met"] = check["met"]
        records.append(record)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--directory", type=Path, default=ROOT / "results" / "v0.2" / "real")
    args = parser.parse_args()
    meta = pd.read_csv(args.directory / "meta_features.csv")
    table = classify(meta)
    table.to_csv(args.directory / "prior_classification.csv", index=False)
    print(table.to_string(index=False))
    print(table["expected"].value_counts().to_string())


if __name__ == "__main__":
    main()
