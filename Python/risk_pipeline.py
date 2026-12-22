"""
risk_pipeline.py
================
Module 11 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
Integrate the separate components into one transaction risk score:

  Sprint 1 rule  +  Isolation Forest (ML)  +  Autoencoder (DL)
      -> RiskScore, RiskLevel
  segment model (ML)      -> PredictedSegment
  narrative / reason text (NLP) -> what an analyst reads

The image model (CV) is compared in Sprint 2 but not used for scoring: it
solves the same segment task as the tabular model from the same columns.

Requires ml_models.py and deep_learning.py to have been run (saved models).

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd

from data_loading import DATASET_DIR
from deep_learning import autoencoder_score, load_autoencoder
from feature_engineering import (SEGMENT_CATEGORICAL, SEGMENT_NUMERIC,
                                 build_features, split_data)
from ml_models import isolation_forest_score
from model_evaluation import (MODELS_DIR, TARGET_FPR, evaluate_detector,
                              rule_score, save_metrics)
from nlp_analysis import explain_alert, fit_bins, narrate

SCORED_PATH = DATASET_DIR / "scored_transactions.csv"
REFERENCE_PATH = MODELS_DIR / "risk_reference.json"


class RiskScorer:
    """Hybrid detector built from the saved Sprint 2 models."""

    def __init__(self) -> None:
        self.forest = joblib.load(MODELS_DIR / "isolation_forest.joblib")
        self.segment = joblib.load(MODELS_DIR / "segment_model.joblib")
        self.autoencoder, self.scaler = load_autoencoder()
        self.reference: dict = (json.loads(REFERENCE_PATH.read_text())
                                if REFERENCE_PATH.exists() else {})

    def _raw_scores(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {"forest": isolation_forest_score(self.forest, df),
                "autoencoder": autoencoder_score(self.autoencoder, self.scaler, df)}

    def calibrate(self, val: pd.DataFrame) -> None:
        """Learn score percentiles and the alert threshold from normal validation rows."""
        normal = val[~val["IsAnomaly"].astype(bool)]
        self.reference = {name: np.sort(scores).tolist()
                          for name, scores in self._raw_scores(normal).items()}
        self.reference["threshold"] = float(
            np.quantile(self.model_score(normal), 1 - TARGET_FPR))
        REFERENCE_PATH.write_text(json.dumps(self.reference) + "\n")

    def model_score(self, df: pd.DataFrame) -> np.ndarray:
        """Mean percentile (0-1) of the ML and DL scores among normal rows."""
        return np.mean([
            np.searchsorted(self.reference[name], scores, side="right")
            / len(self.reference[name])
            for name, scores in self._raw_scores(df).items()], axis=0)

    def hybrid_score(self, df: pd.DataFrame) -> np.ndarray:
        """Model score, lifted above every unflagged row when the rule fires."""
        return self.model_score(df) + rule_score(df)

    def score(self, df: pd.DataFrame, bins: dict) -> pd.DataFrame:
        """Risk level, predicted segment and explanation for each transaction."""
        model, rule = self.model_score(df), rule_score(df).astype(bool)
        alert = model > self.reference["threshold"]
        out = df[["TransactionID", "AccountID", "TransactionDate", "TransactionAmount",
                  "Channel", "Location", "LoginAttempts", "AccountBalance"]].copy()
        out["RuleFlag"] = rule
        out["ModelScore"] = model.round(4)
        out["ModelAlert"] = alert
        out["RiskLevel"] = np.select([rule & alert, rule | alert], ["High", "Medium"], "Low")
        out["PredictedSegment"] = self.segment.predict(
            df[SEGMENT_NUMERIC + SEGMENT_CATEGORICAL])
        out["Reason"] = [explain_alert(row) if level != "Low" else ""
                         for (_, row), level in zip(df.iterrows(), out["RiskLevel"])]
        out["Narrative"] = narrate(df, bins)
        return out


def main() -> None:
    df = build_features()
    train, val, test = split_data(df)
    scorer = RiskScorer()
    scorer.calibrate(val)

    detectors = {
        "ML + DL ensemble": evaluate_detector(scorer.model_score, val, test),
        "Hybrid (rule + ML + DL)": evaluate_detector(scorer.hybrid_score, val, test),
    }
    print(pd.DataFrame(detectors).round(3).to_string())

    scored = scorer.score(df, fit_bins(train))
    split_of = {a: name for name, part in
                [("train", train), ("validation", val), ("test", test)]
                for a in part["AccountID"].unique()}
    scored.insert(2, "Split", scored["AccountID"].map(split_of))
    scored = scored.sort_values(["RuleFlag", "ModelScore"], ascending=False)
    scored.to_csv(SCORED_PATH, index=False)

    print("\nRisk level by data split:")
    levels = pd.crosstab(scored["Split"], scored["RiskLevel"])
    print(levels.to_string())
    print("\nHighest-risk transactions:")
    print(scored.head(5)[["TransactionID", "RiskLevel", "ModelScore", "Reason"]]
          .to_string(index=False))
    save_metrics("integration_metrics", {
        "detectors": detectors,
        "risk_levels": scored["RiskLevel"].value_counts().to_dict(),
        "new_model_alerts": int((scored["ModelAlert"] & ~scored["RuleFlag"]).sum()),
    })


if __name__ == "__main__":
    sys.exit(main())
