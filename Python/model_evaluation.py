"""
model_evaluation.py
===================
Module 6 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
One evaluation protocol for every model, so results are comparable:

* classification metrics for the customer-segment task;
* an injected-anomaly benchmark for the detectors. The dataset has no fraud
  label, so known anomalies are planted into unflagged held-out transactions.
  Results describe THESE simulated patterns, not real fraud.

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from feature_engineering import derive_features

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "Results"
MODELS_DIR = BASE_DIR / "Models"

TARGET_FPR = 0.05          # each detector may flag 5% of normal validation rows
BENCHMARK_SEEDS = range(10)
INJECTION_SHARE = 0.10     # share of normal test rows replaced, per pattern
PATTERNS = ["large_amount", "login_attack", "balance_drain", "takeover_burst"]


def save_metrics(name: str, metrics: dict) -> Path:
    """Write ``Results/<name>.json``."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    print(f"[model_evaluation] Saved -> {path.relative_to(BASE_DIR)}")
    return path


def segment_metrics(y_true, y_pred) -> dict:
    """Accuracy and macro-averaged metrics for the 4-class segment task."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def _inject(rows: pd.DataFrame, pattern: str, rng: np.random.Generator) -> pd.DataFrame:
    """Overwrite raw-scale columns of ``rows`` with one anomaly pattern."""
    rows, n = rows.copy(), len(rows)
    if pattern == "large_amount":        # visible to the Sprint 1 rule
        rows["TransactionAmount"] = rng.uniform(1000, 1900, n)
    elif pattern == "login_attack":      # visible to the Sprint 1 rule
        rows["LoginAttempts"] = rng.integers(3, 6, n)
    elif pattern == "balance_drain":     # amount below the 913.49 rule threshold
        rows["TransactionAmount"] = rng.uniform(300, 850, n)
        rows["AccountBalance"] = rows["TransactionAmount"] / rng.uniform(0.85, 1.0, n)
    elif pattern == "takeover_burst":    # each signal alone is below the rule
        rows["TransactionAmount"] = rng.uniform(500, 850, n)
        rows["LoginAttempts"] = 2
        rows["HoursSinceLast"] = rng.uniform(0.02, 0.5, n)
        rows["IsNewDevice"] = 1
        rows["IsNewLocation"] = 1
        rows["IsFirstTransaction"] = 0
    else:
        raise ValueError(pattern)
    return rows


def make_benchmark(test: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Unflagged test rows with a disjoint 10% injected per pattern.

    Adds ``Pattern`` ("normal" or the pattern name) and ``IsInjected`` (0/1).
    """
    rng = np.random.default_rng(seed)
    base = test[~test["IsAnomaly"].astype(bool)].reset_index(drop=True)
    order, size = rng.permutation(len(base)), int(len(base) * INJECTION_SHARE)
    parts = []
    for i, pattern in enumerate(PATTERNS):
        rows = _inject(base.iloc[order[i * size:(i + 1) * size]], pattern, rng)
        parts.append(rows.assign(Pattern=pattern))
    parts.append(base.iloc[order[len(PATTERNS) * size:]].assign(Pattern="normal"))
    bench = derive_features(pd.concat(parts, ignore_index=True))
    bench["IsInjected"] = (bench["Pattern"] != "normal").astype(int)
    return bench


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Sprint 1 rule as a 0/1 score (IQR amount outlier OR >= 3 logins)."""
    return ((df["TransactionAmount"] > 913.49) | (df["LoginAttempts"] >= 3)).to_numpy(float)


def evaluate_detector(score_fn: Callable[[pd.DataFrame], np.ndarray],
                      val: pd.DataFrame, test: pd.DataFrame,
                      threshold: float | None = None) -> dict:
    """Benchmark a detector (higher score = more anomalous), mean over seeds.

    The alert threshold is the 95th score percentile of unflagged VALIDATION
    rows, unless one is given.
    """
    if threshold is None:
        normal_val = val[~val["IsAnomaly"].astype(bool)]
        threshold = float(np.quantile(score_fn(normal_val), 1 - TARGET_FPR))
    runs = []
    for seed in BENCHMARK_SEEDS:
        bench = make_benchmark(test, seed)
        score, y = np.asarray(score_fn(bench), dtype=float), bench["IsInjected"]
        flag = score > threshold
        run = {
            "roc_auc": roc_auc_score(y, score),
            "pr_auc": average_precision_score(y, score),
            "precision": precision_score(y, flag, zero_division=0),
            "recall": recall_score(y, flag),
            "f1": f1_score(y, flag),
            "false_positive_rate": float(flag[y == 0].mean()),
        }
        run |= {f"recall_{p}": float(flag[bench["Pattern"] == p].mean()) for p in PATTERNS}
        runs.append(run)
    runs = pd.DataFrame(runs)
    return {"threshold": threshold, **runs.mean().to_dict(),
            "roc_auc_std": float(runs["roc_auc"].std()), "f1_std": float(runs["f1"].std())}
