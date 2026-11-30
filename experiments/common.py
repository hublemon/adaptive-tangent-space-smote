"""Shared helpers for the v0.2 runners: seeds, provenance, row storage, metrics."""

import hashlib
import importlib.metadata
import os
import platform
import subprocess
import tempfile
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)

from ats_smote.bench.metrics import expected_calibration_error, recall_at_fpr

from .arms import make_classifier

ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION = ROOT / "docs" / "PREREGISTRATION.md"
PACKAGES = ("ats-smote", "numpy", "scipy", "scikit-learn", "imbalanced-learn")


def stable_seed(*parts):
    """Deterministic 63-bit seed from arbitrary labels (independent of PYTHONHASHSEED)."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


def sha256_file(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def provenance():
    """Columns identifying the code and environment that produced a row."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "", False
    record = dict(
        git_commit=commit,
        git_dirty=dirty,
        preregistration_sha256=sha256_file(PREREGISTRATION),
        python=platform.python_version(),
    )
    for package in PACKAGES:
        record["version_" + package.replace("-", "_")] = importlib.metadata.version(package)
    return record


def single_thread_environment():
    """Pin BLAS/OpenMP pools to one thread; call before importing numpy-heavy work."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def read_rows(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def write_rows(path, frame):
    """Atomically replace ``path`` with ``frame`` (a crash never leaves a partial file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(handle)
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def split_synthetic(X_before, X_after):
    """Synthetic rows of a resampled array, or ``None`` when they cannot be identified.

    Oversamplers that append rows keep the input as a prefix. Samplers that
    also remove rows (SMOTE-ENN, SMOTE-Tomek) do not, so their synthetic rows
    are not scored.
    """
    n = len(X_before)
    if len(X_after) >= n and np.array_equal(X_after[:n], X_before):
        return X_after[n:]
    return None


def sampler_columns(sampler):
    """Flatten the diagnostics of an ATS-family sampler into row columns."""
    diagnostics = getattr(sampler, "diagnostics_", None)
    if not isinstance(diagnostics, dict) or "rejections" not in diagnostics:
        return {}
    generated, attempts = diagnostics["generated"], diagnostics["attempts"]
    total = max(1, generated + diagnostics["skipped"])
    columns = dict(
        path_simplex=diagnostics["simplex"] / total,
        path_segment=diagnostics["segment"] / total,
        path_duplicate=diagnostics["duplicate"] / total,
        path_skipped=diagnostics["skipped"] / total,
        attempts=attempts,
        acceptance_rate=(generated - diagnostics["duplicate"]) / attempts if attempts else np.nan,
        support_ratio=diagnostics["support_ratio"],
        support_scale=diagnostics["support_scale"],
        queries_minority=diagnostics["queries"]["minority"],
        queries_majority=diagnostics["queries"]["majority"],
    )
    for key, value in diagnostics["rejections"].items():
        columns["rejected_" + key] = value / attempts if attempts else np.nan
    for key, value in diagnostics["timing_seconds"].items():
        columns["seconds_" + key] = value
    dimensions = getattr(sampler, "local_dimensions_", None)
    if dimensions is not None and len(dimensions):
        columns["dimension_mean"] = float(np.mean(dimensions))
        columns["dimension_median"] = float(np.median(dimensions))
        for value in (1, 2, 3):
            columns[f"dimension_share_{value}"] = float(np.mean(dimensions == value))
    reasons = diagnostics["geometry_reasons"]
    count = max(1, sum(reasons.values()))
    for key in ("insufficient_local_data", "uncertain"):
        columns["reason_" + key] = reasons.get(key, 0) / count
    return columns


def score_classifier(name, seed, weighted, X_train, y_train, X_test, y_test, test_weight=None):
    """Fit one classifier and score it on the untouched test distribution.

    ``test_weight`` holds one weight per test row when the test sample was
    drawn with fewer negatives than the population ratio; prevalence-dependent
    metrics then use it so that they estimate the population value.
    """
    model = make_classifier(name, seed, weighted)
    tick = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X_train, y_train)
    fitted = perf_counter()
    probability = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    predicted = perf_counter()
    decision = (probability >= 0.5).astype(int)
    return dict(
        ap=float(average_precision_score(y_test, probability, sample_weight=test_weight)),
        roc_auc=float(roc_auc_score(y_test, probability, sample_weight=test_weight)),
        recall_fpr01=recall_at_fpr(y_test, probability, 0.01, test_weight),
        recall_fpr05=recall_at_fpr(y_test, probability, 0.05, test_weight),
        brier=float(brier_score_loss(y_test, probability, sample_weight=test_weight)),
        ece=expected_calibration_error(y_test, probability, sample_weight=test_weight),
        recall_default=float(recall_score(y_test, decision, zero_division=0)),
        fpr_default=float(np.mean(decision[y_test == 0] == 1)),
        balanced_accuracy_default=float(balanced_accuracy_score(y_test, decision)),
        seconds_fit=fitted - tick,
        seconds_predict=predicted - fitted,
    )
