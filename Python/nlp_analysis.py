"""
nlp_analysis.py
===============
Module 10 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
Provide the natural-language-processing layer of the project:

  * generate one readable narrative per transaction from the structured
    columns;
  * classify the customer segment from narrative text with TF-IDF + Logistic
    Regression;
  * let an analyst search transactions with a plain-English query;
  * explain an anomaly alert with a deterministic, rule-based sentence.

Note on the data
----------------
The dataset contains no free text. Every narrative is generated from the
structured columns, so the text holds no information beyond the table itself.
``CustomerOccupation`` and ``IsAnomaly`` are never written into the text.

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

from feature_engineering import (SEED, SEGMENT_TARGET, build_features, split_data)
from model_evaluation import MODELS_DIR, save_metrics, segment_metrics

# Quartile columns and their bag-of-words-friendly level tokens.
BIN_COLUMNS = [
    "TransactionAmount", "AccountBalance",
    "TransactionDuration", "CustomerAge",
]
LEVEL_NAMES = ["lowest", "low", "high", "highest"]
TOKEN_PREFIX = {
    "TransactionAmount": "amount",
    "AccountBalance": "balance",
    "TransactionDuration": "duration",
    "CustomerAge": "age",
}

C_GRID = [0.1, 1.0, 10.0]
TOP_TERMS_K = 5

# Deterministic alert rules from the Sprint 1 analysis.
AMOUNT_OUTLIER_THRESHOLD = 913.49
HIGH_BALANCE_SHARE = 0.5
RECENT_GAP_HOURS = 1.0
LOG_PAST_AVERAGE_RATIO = 1.5  # log scale: about 4.5 times the past average


# --------------------------------------------------------------------------- #
# 1. Narrative generation
# --------------------------------------------------------------------------- #
def fit_bins(train: pd.DataFrame) -> dict[str, np.ndarray]:
    """Inner quartile edges (25 / 50 / 75 percent) fitted on ``train``."""
    return {col: np.quantile(train[col].to_numpy(dtype=float), [0.25, 0.5, 0.75])
            for col in BIN_COLUMNS}


def narrate(df: pd.DataFrame, bins: dict[str, np.ndarray]) -> list[str]:
    """One readable sentence per row, using quartile tokens from ``bins``."""
    levels = {
        col: np.clip(np.digitize(df[col].to_numpy(dtype=float), bins[col]), 0, 3)
        for col in BIN_COLUMNS
    }
    words = {
        col: [f"{TOKEN_PREFIX[col]}_{LEVEL_NAMES[int(i)]}" for i in levels[col]]
        for col in BIN_COLUMNS
    }

    dates = pd.to_datetime(df["TransactionDate"])
    days = dates.dt.day_name().astype(str).to_numpy()
    months = dates.dt.month_name().astype(str).to_numpy()
    channels = df["Channel"].astype(str).to_numpy()
    types = df["TransactionType"].astype(str).str.lower().to_numpy()
    locations = df["Location"].astype(str).to_numpy()
    merchants = df["MerchantID"].astype(str).to_numpy()
    devices = df["DeviceID"].astype(str).to_numpy()
    logins = df["LoginAttempts"].to_numpy()
    new_location = df["IsNewLocation"].to_numpy().astype(int)
    new_device = df["IsNewDevice"].to_numpy().astype(int)
    first = df["IsFirstTransaction"].to_numpy().astype(bool)

    sentences: list[str] = []
    for i in range(len(df)):
        login_phrase = ("single login attempt" if int(logins[i]) == 1
                        else f"{int(logins[i])} login attempts")
        if first[i]:  # nothing to compare the device or location with yet
            history_phrase = "first transaction on the account"
        else:
            history_phrase = (("new location" if new_location[i] else "repeat location")
                              + ", " + ("new device" if new_device[i] else "known device"))
        sentences.append(
            f"{channels[i]} {types[i]} of {words['TransactionAmount'][i]} "
            f"in {locations[i]} at merchant {merchants[i]} on device {devices[i]}, "
            f"{words['AccountBalance'][i]}, {words['TransactionDuration'][i]}, "
            f"{words['CustomerAge'][i]}, {login_phrase}, "
            f"{history_phrase}, on {days[i]} in {months[i]}."
        )
    return sentences


# --------------------------------------------------------------------------- #
# 2. Text classifier for the customer segment
# --------------------------------------------------------------------------- #
def _make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)


def _fit_logistic(X, y, c: float) -> LogisticRegression:
    # sklearn 1.10 replaced C with alpha = 1 / C.
    return LogisticRegression(alpha=1 / c, max_iter=2000, random_state=SEED).fit(X, y)


def _top_terms(model: LogisticRegression, vectorizer: TfidfVectorizer,
               k: int = TOP_TERMS_K) -> dict[str, list[str]]:
    features = np.array(vectorizer.get_feature_names_out())
    terms: dict[str, list[str]] = {}
    for idx, label in enumerate(model.classes_):
        top = model.coef_[idx].argsort()[::-1][:k]
        terms[str(label)] = [str(features[j]) for j in top]
    return terms


def train_text_classifier(train: pd.DataFrame, val: pd.DataFrame,
                          test: pd.DataFrame) -> dict:
    """Fit TF-IDF + Logistic Regression on train, tune C on val, test once."""
    bins = fit_bins(train)
    text_train = narrate(train, bins)
    text_val = narrate(val, bins)
    text_test = narrate(test, bins)

    vectorizer = _make_vectorizer()
    X_train = vectorizer.fit_transform(text_train)
    X_val = vectorizer.transform(text_val)
    X_test = vectorizer.transform(text_test)
    y_train = train[SEGMENT_TARGET].astype(str).to_numpy()
    y_val = val[SEGMENT_TARGET].astype(str).to_numpy()
    y_test = test[SEGMENT_TARGET].astype(str).to_numpy()

    val_scores: dict[str, float] = {}
    best_c, best_f1, best_model = C_GRID[0], -1.0, None
    for c in C_GRID:
        model = _fit_logistic(X_train, y_train, c)
        f1 = f1_score(y_val, model.predict(X_val), average="macro", zero_division=0)
        val_scores[str(c)] = float(f1)
        if f1 > best_f1:
            best_c, best_f1, best_model = c, f1, model

    test_metrics = segment_metrics(y_test, best_model.predict(X_test))
    return {
        "metrics": test_metrics,
        "best_C": best_c,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "top_terms": _top_terms(best_model, vectorizer),
        "val_scores": val_scores,
    }


# --------------------------------------------------------------------------- #
# 3. Plain-English narrative search
# --------------------------------------------------------------------------- #
class NarrativeSearch:
    """Cosine-similarity search over transaction narratives."""

    def __init__(self, df: pd.DataFrame, bins: dict[str, np.ndarray]):
        self.narratives = narrate(df, bins)
        self.transaction_ids = df["TransactionID"].astype(str).to_numpy()
        self.vectorizer = _make_vectorizer()
        self.matrix = self.vectorizer.fit_transform(self.narratives)

    def search(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Return the ``top_k`` most similar transactions to ``query``."""
        columns = ["TransactionID", "Similarity", "Narrative"]
        if not query.strip():
            return pd.DataFrame(columns=columns)
        query_vec = self.vectorizer.transform([query])
        similarity = cosine_similarity(query_vec, self.matrix).ravel()
        order = np.argsort(-similarity)[:top_k]
        return pd.DataFrame({
            "TransactionID": self.transaction_ids[order],
            "Similarity": similarity[order],
            "Narrative": [self.narratives[i] for i in order],
        })


# --------------------------------------------------------------------------- #
# 4. Deterministic alert explanations
# --------------------------------------------------------------------------- #
def explain_alert(row: pd.Series) -> str:
    """Plain-English reason(s) why a transaction was flagged."""
    reasons: list[str] = []

    amount = float(row["TransactionAmount"])
    balance = float(row["AccountBalance"])
    login_attempts = int(row["LoginAttempts"])
    hours_since_last = float(row["HoursSinceLast"])
    first_transaction = int(row["IsFirstTransaction"]) == 1
    past_mean = float(row["PastMeanAmount"])

    if amount > AMOUNT_OUTLIER_THRESHOLD:
        reasons.append(
            f"amount {amount:.2f} is above the {AMOUNT_OUTLIER_THRESHOLD} outlier threshold")
    if login_attempts >= 2:
        reasons.append(f"{login_attempts} login attempts")
    if balance > 0 and amount / balance > HIGH_BALANCE_SHARE:
        reasons.append(f"uses {(amount / balance) * 100:.1f}% of the account balance")
    if hours_since_last < RECENT_GAP_HOURS:
        reasons.append(
            f"only {hours_since_last * 60:.0f} minutes after the previous transaction")
    if int(row["IsNewDevice"]) == 1 and int(row["IsNewLocation"]) == 1:
        reasons.append("new device and new location for this account")
    if (not first_transaction and past_mean > 0
            and float(row["LogAmountVsPast"]) > LOG_PAST_AVERAGE_RATIO):
        reasons.append(
            f"amount is {amount / past_mean:.1f} times the account's past average")

    if not reasons:
        return "Unusual combination of features; no single rule was triggered."
    sentence = "; ".join(reasons)
    return sentence[0].upper() + sentence[1:] + "."


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    df = build_features()
    train, val, test = split_data(df)
    bins = fit_bins(train)

    print(f"[nlp_analysis] Rows: train={len(train)}  validation={len(val)}  test={len(test)}")
    print("Quartile edges (train only):")
    for col, edges in bins.items():
        print(f"  {col:<20}: " + "  ".join(f"{e:.2f}" for e in edges))

    classifier = train_text_classifier(train, val, test)
    print("\nValidation macro-F1 per C:")
    for c, score in classifier["val_scores"].items():
        print(f"  C={c:<4} -> {score:.4f}")
    print(f"Best C: {classifier['best_C']}   vocabulary size: {classifier['vocabulary_size']}")
    print("\nTest segment metrics:")
    for key, value in classifier["metrics"].items():
        print(f"  {key:<16}: {value:.4f}")
    print("\nTop terms per class:")
    for label, terms in classifier["top_terms"].items():
        print(f"  {label:<10}: {', '.join(terms)}")

    examples = narrate(test.head(3), bins)
    print("\nExample narratives (test rows):")
    for sentence in examples:
        print(f"  - {sentence}")

    search = NarrativeSearch(df, bins)
    query = "online debit on a new device with multiple login attempts"
    hits = search.search(query, top_k=3)
    print(f"\nSearch query: {query!r}")
    for _, hit in hits.iterrows():
        print(f"  {hit['TransactionID']}  similarity={hit['Similarity']:.3f}")
        print(f"    {hit['Narrative']}")

    print("\nAlert explanations:")
    print(f"  highest amount: {explain_alert(df.loc[df['TransactionAmount'].idxmax()])}")
    print(f"  first test row: {explain_alert(test.iloc[0])}")

    MODELS_DIR.mkdir(exist_ok=True)
    save_metrics("nlp_metrics", {
        "segment": {"TF-IDF + Logistic Regression": classifier["metrics"]},
        "best_C": classifier["best_C"],
        "vocabulary_size": classifier["vocabulary_size"],
        "top_terms": classifier["top_terms"],
        "example_narratives": examples,
        "example_search": {"query": query, "results": hits["Narrative"].tolist()},
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
