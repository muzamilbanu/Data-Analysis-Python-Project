"""
feature_engineering.py
======================
Module 5 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
Turn the Sprint 1 cleaned dataset into model-ready features, and provide the
single train / validation / test split that every Sprint 2 model shares.

Design rules
------------
* History features only look at an account's EARLIER transactions.
* Splits are grouped by AccountID: no account appears in two splits.
* ``IsAnomaly`` is a rule on amount and login attempts, not a fraud label.
  ``LEAKY_FEATURES`` lists every column that can reconstruct that rule.

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from exploratory_analysis import load_cleaned

SEED = 42
FIRST_TXN_GAP_HOURS = 24.0 * 365  # an account's first transaction has no gap

# Unsupervised detectors: behaviour of the transaction, no customer demographics.
ANOMALY_FEATURES = [
    "LogAmount", "LogBalance", "LogAmountToBalance", "LoginAttempts",
    "LogDuration", "LogHoursSinceLast", "LogAmountVsPast",
    "IsNewDevice", "IsNewLocation", "IsFirstTransaction",
]
# Columns from which the IsAnomaly rule can be rebuilt (directly or combined).
LEAKY_FEATURES = ["LogAmount", "LoginAttempts", "LogAmountToBalance", "LogAmountVsPast"]

# Supervised customer-segment task (target: CustomerOccupation, a real column).
SEGMENT_TARGET = "CustomerOccupation"
SEGMENT_NUMERIC = [
    "CustomerAge", "LogBalance", "LogAmount", "LogAmountToBalance",
    "LogDuration", "LoginAttempts", "LogHoursSinceLast",
    "TransactionMonth", "TransactionDayOfWeek", "TransactionHour",
]
SEGMENT_CATEGORICAL = ["TransactionType", "Channel"]


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """(Re)compute the row-level features from the raw-scale columns.

    Needs: TransactionAmount, AccountBalance, TransactionDuration,
    HoursSinceLast, PastMeanAmount.
    """
    df = df.copy()
    df["LogAmount"] = np.log1p(df["TransactionAmount"])
    df["LogBalance"] = np.log1p(df["AccountBalance"])
    df["LogAmountToBalance"] = np.log1p(df["TransactionAmount"] / df["AccountBalance"])
    df["LogDuration"] = np.log1p(df["TransactionDuration"])
    df["LogHoursSinceLast"] = np.log1p(df["HoursSinceLast"])
    df["LogAmountVsPast"] = df["LogAmount"] - np.log1p(df["PastMeanAmount"])
    return df


def build_features(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add account-history and transformed features to the cleaned dataset."""
    df = load_cleaned() if df is None else df.copy()
    df = df.sort_values(["AccountID", "TransactionDate"]).reset_index(drop=True)
    by_account = df.groupby("AccountID")

    df["IsFirstTransaction"] = (by_account.cumcount() == 0).astype(int)
    df["HoursSinceLast"] = (by_account["TransactionDate"].diff().dt.total_seconds()
                            .div(3600).fillna(FIRST_TXN_GAP_HOURS))
    past_mean = by_account["TransactionAmount"].transform(
        lambda s: s.shift().expanding().mean())
    # No history -> compare the amount with itself, i.e. "no deviation".
    df["PastMeanAmount"] = past_mean.fillna(df["TransactionAmount"])
    for col, name in [("DeviceID", "IsNewDevice"), ("Location", "IsNewLocation")]:
        seen_before = df.duplicated(["AccountID", col])
        df[name] = (~seen_before & (df["IsFirstTransaction"] == 0)).astype(int)
    return derive_features(df)


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Account-grouped 60 / 20 / 20 train, validation, test split."""
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    dev_idx, test_idx = next(outer.split(df, groups=df["AccountID"]))
    dev, test = df.iloc[dev_idx], df.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    tr_idx, val_idx = next(inner.split(dev, groups=dev["AccountID"]))
    return (dev.iloc[tr_idx].reset_index(drop=True),
            dev.iloc[val_idx].reset_index(drop=True),
            test.reset_index(drop=True))


def segment_preprocessor() -> ColumnTransformer:
    """Unfitted scaler + one-hot encoder for the customer-segment task."""
    return ColumnTransformer([
        ("num", StandardScaler(), SEGMENT_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         SEGMENT_CATEGORICAL),
    ])


def segment_feature_scores(train: pd.DataFrame) -> pd.Series:
    """Mutual information of each numeric feature with the segment (train only)."""
    mi = mutual_info_classif(train[SEGMENT_NUMERIC], train[SEGMENT_TARGET],
                             random_state=SEED)
    return pd.Series(mi, index=SEGMENT_NUMERIC).sort_values(ascending=False)


def main() -> None:
    df = build_features()
    train, val, test = split_data(df)
    print(f"Rows: train={len(train)}  validation={len(val)}  test={len(test)}")
    print(f"Missing values in model features: "
          f"{int(df[ANOMALY_FEATURES + SEGMENT_NUMERIC].isna().sum().sum())}")
    print("\nMutual information with CustomerOccupation (train split):")
    print(segment_feature_scores(train).round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
