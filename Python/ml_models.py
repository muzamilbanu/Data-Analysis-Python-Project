"""
ml_models.py
============
Module 7 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
Train and compare the classical machine-learning models for Sprint 2:

  * supervised customer-segment models (target: CustomerOccupation),
    selected by grouped cross-validation macro-F1 on train + val;
  * a leakage experiment showing how the rule-derived columns inflate the
    IsAnomaly classifier;
  * unsupervised anomaly detectors scored on the injected-anomaly benchmark.

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from feature_engineering import (ANOMALY_FEATURES, LEAKY_FEATURES, SEED,
                                 SEGMENT_CATEGORICAL, SEGMENT_NUMERIC,
                                 SEGMENT_TARGET, build_features,
                                 segment_preprocessor, split_data)
from model_evaluation import (MODELS_DIR, evaluate_detector, rule_score,
                              save_metrics, segment_metrics)


def _dev_split(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Train + validation rows used for fitting every Sprint 2 model."""
    return pd.concat([train, val], ignore_index=True)


# --------------------------------------------------------------------------- #
# 1. Segment models
# --------------------------------------------------------------------------- #
def train_segment_models(train: pd.DataFrame, val: pd.DataFrame,
                         test: pd.DataFrame) -> dict:
    """CV-select the segment model, fit on dev, dump the best pipeline."""
    dev = _dev_split(train, val)
    x_cols = SEGMENT_NUMERIC + SEGMENT_CATEGORICAL
    y_dev, y_test = dev[SEGMENT_TARGET], test[SEGMENT_TARGET]

    estimators = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=2),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, random_state=SEED),
    }

    cv = GroupKFold(n_splits=5)
    groups = dev["AccountID"].to_numpy()
    models: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    for name, estimator in estimators.items():
        pipeline = Pipeline([("prep", segment_preprocessor()),
                             ("model", estimator)])
        scores = cross_val_score(pipeline, dev[x_cols], y_dev, groups=groups,
                                 cv=cv, scoring="f1_macro", n_jobs=2)
        pipeline.fit(dev[x_cols], y_dev)
        fitted[name] = pipeline
        metrics = segment_metrics(y_test, pipeline.predict(test[x_cols]))
        metrics["cv_macro_f1_mean"] = float(scores.mean())
        metrics["cv_macro_f1_std"] = float(scores.std())
        models[name] = metrics
        print(f"[segment] {name:20s} CV macro-F1 {scores.mean():.4f} "
              f"+/- {scores.std():.4f} | test macro-F1 {metrics['macro_f1']:.4f}")

    best_name = max(models, key=lambda n: models[n]["cv_macro_f1_mean"])
    best_model = fitted[best_name]
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "segment_model.joblib", compress=3)
    print(f"[segment] Best by CV mean: {best_name}")

    # Permutation importance of the best model on test, raw input columns.
    imp = permutation_importance(best_model, test[x_cols], y_test,
                                 scoring="f1_macro", n_repeats=10,
                                 random_state=SEED, n_jobs=2)
    importance = {col: float(val) for col, val in zip(x_cols, imp.importances_mean)}

    # Confusion matrix with sorted class labels.
    y_pred = best_model.predict(test[x_cols])
    labels = sorted(set(y_test) | set(y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    return {
        "models": models,
        "best_segment_model": best_name,
        "importance": importance,
        "confusion": {"labels": [str(label) for label in labels],
                      "matrix": cm.tolist()},
    }


# --------------------------------------------------------------------------- #
# 2. Leakage experiment
# --------------------------------------------------------------------------- #
def leakage_experiment(train: pd.DataFrame, val: pd.DataFrame,
                       test: pd.DataFrame) -> dict:
    """Compare IsAnomaly classifiers with and without the rule columns."""
    dev = _dev_split(train, val)
    y_dev = dev["IsAnomaly"].astype(int)
    y_test = test["IsAnomaly"].astype(int)
    base_rate = float(y_test.mean())

    feature_sets = {
        "with_rule_columns": ANOMALY_FEATURES,
        "without_rule_columns": [c for c in ANOMALY_FEATURES
                                 if c not in LEAKY_FEATURES],
    }
    results: dict[str, dict] = {}
    for name, cols in feature_sets.items():
        model = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2,
            random_state=SEED, n_jobs=2)
        model.fit(dev[cols], y_dev)
        proba = model.predict_proba(test[cols])[:, 1]
        results[name] = {
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "pr_auc": float(average_precision_score(y_test, proba)),
            "base_rate": base_rate,
            "n_features": len(cols),
        }
        print(f"[leakage] {name:22s} ROC-AUC {results[name]['roc_auc']:.4f} | "
              f"PR-AUC {results[name]['pr_auc']:.4f} | base rate {base_rate:.4f}")
    return results


# --------------------------------------------------------------------------- #
# 3. Unsupervised anomaly detectors
# --------------------------------------------------------------------------- #
def isolation_forest_score(model, df: pd.DataFrame) -> np.ndarray:
    """Anomaly score from an Isolation Forest pipeline (higher = more anomalous)."""
    return -np.asarray(model.score_samples(df[ANOMALY_FEATURES]), dtype=float)


def train_detectors(train: pd.DataFrame, val: pd.DataFrame,
                    test: pd.DataFrame) -> dict:
    """Fit the unsupervised detectors on unflagged train rows and benchmark."""
    normal = train[~train["IsAnomaly"].astype(bool)]
    x_train = normal[ANOMALY_FEATURES]

    pipelines = {
        "Isolation Forest": IsolationForest(
            n_estimators=300, random_state=SEED, n_jobs=2),
        "Local Outlier Factor": LocalOutlierFactor(
            novelty=True, n_neighbors=20),
        "One-Class SVM": OneClassSVM(kernel="rbf", nu=0.05),
    }

    results: dict[str, dict] = {}
    for name, estimator in pipelines.items():
        pipeline = Pipeline([("scaler", StandardScaler()),
                             ("model", estimator)])
        pipeline.fit(x_train)

        def score_fn(df: pd.DataFrame, pipe: Pipeline = pipeline) -> np.ndarray:
            return -np.asarray(pipe.score_samples(df[ANOMALY_FEATURES]), dtype=float)

        results[name] = evaluate_detector(score_fn, val, test)
        print(f"[detector] {name:22s} ROC-AUC "
              f"{results[name]['roc_auc']:.4f} | F1 {results[name]['f1']:.4f}")

        if name == "Isolation Forest":
            MODELS_DIR.mkdir(exist_ok=True)
            joblib.dump(pipeline, MODELS_DIR / "isolation_forest.joblib", compress=3)

    results["Sprint 1 rule"] = evaluate_detector(rule_score, val, test,
                                                 threshold=0.5)
    print(f"[detector] {'Sprint 1 rule':22s} ROC-AUC "
          f"{results['Sprint 1 rule']['roc_auc']:.4f} | "
          f"F1 {results['Sprint 1 rule']['f1']:.4f}")
    return results


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    df = build_features()
    train, val, test = split_data(df)
    print(f"Rows: train={len(train)}  validation={len(val)}  test={len(test)}")

    segment = train_segment_models(train, val, test)
    leakage = leakage_experiment(train, val, test)
    detectors = train_detectors(train, val, test)

    metrics = {
        "segment": segment["models"],
        "best_segment_model": segment["best_segment_model"],
        "segment_importance": segment["importance"],
        "segment_confusion": segment["confusion"],
        "leakage": leakage,
        "detectors": detectors,
    }
    save_metrics("ml_metrics", metrics)
    print("\n[ml_models] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
