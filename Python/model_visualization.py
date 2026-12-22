"""
model_visualization.py
======================
Module 12 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
Draw the Sprint 2 figures from the saved metrics in ``Results/``:

  * segment_model_comparison.png - ML vs DL vs CV vs NLP on one task
  * anomaly_model_comparison.png - detectors on the injected-anomaly benchmark
  * leakage_check.png            - why the rule flag is not a training target
  * training_curves.png          - deep-learning loss curves
  * transaction_images.png       - average transaction image per occupation
  * risk_overview.png            - output of the integrated risk score

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from data_visualization import _save
from feature_engineering import SEGMENT_NUMERIC, SEGMENT_TARGET, build_features, split_data
from model_evaluation import PATTERNS, RESULTS_DIR
from risk_pipeline import SCORED_PATH

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#c2c2c2", "#191919"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#84b9f3", "#0f4a96"])
DIVERGING = LinearSegmentedColormap.from_list("bwo", [BLUE, "#efefef", ORANGE])


def load_metrics() -> dict[str, dict]:
    return {name: json.loads((RESULTS_DIR / f"{name}_metrics.json").read_text())
            for name in ["ml", "dl", "cv", "nlp", "integration"]}


def segment_table(metrics: dict) -> pd.DataFrame:
    """Test metrics of every segment model, best first."""
    rows = [{"Model": model, "Family": family.upper(), **values}
            for family in ["ml", "dl", "cv", "nlp"]
            for model, values in metrics[family]["segment"].items()]
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False, ignore_index=True)


def detector_table(metrics: dict) -> pd.DataFrame:
    """Benchmark metrics of every anomaly detector, best F1 first."""
    rows = [{"Detector": name, **values}
            for family in ["ml", "dl", "integration"]
            for name, values in metrics[family]["detectors"].items()]
    return pd.DataFrame(rows).sort_values("f1", ascending=False, ignore_index=True)


def _barh(ax, labels, values, title: str, xlabel: str, fmt: str = "%.2f", colors=BLUE) -> None:
    bars = ax.barh(labels, values, color=colors, height=0.6)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt=fmt, padding=4, color=INK, fontsize=10)
    ax.set(title=title, xlabel=xlabel)
    ax.margins(x=0.14)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True)


def plot_segment_models(metrics: dict) -> None:
    table = segment_table(metrics)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6),
                             gridspec_kw={"width_ratios": [1.2, 1, 1]})
    is_baseline = table["Model"].str.contains("baseline")
    _barh(axes[0], table["Family"] + ": " + table["Model"], table["macro_f1"],
          "Macro-F1 on unseen accounts", "Macro-F1 (test)",
          colors=[GREY if b else BLUE for b in is_baseline])

    best, confusion = metrics["ml"]["best_segment_model"], metrics["ml"]["segment_confusion"]
    sns.heatmap(np.array(confusion["matrix"]), annot=True, fmt="d", cmap=SEQUENTIAL,
                xticklabels=confusion["labels"], yticklabels=confusion["labels"],
                cbar=False, linewidths=2, ax=axes[1])
    axes[1].set(title=f"Confusion matrix: {best}", xlabel="Predicted", ylabel="Actual")

    importance = pd.Series(metrics["ml"]["segment_importance"]).sort_values(ascending=False).head(6)
    _barh(axes[2], importance.index, importance, f"Permutation importance: {best}",
          "Drop in macro-F1 when shuffled", fmt="%.3f")
    fig.suptitle("Customer Segment Models: ML, DL, CV and NLP on the same split",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save(fig, "segment_model_comparison.png")


def plot_detectors(metrics: dict) -> None:
    table = detector_table(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw={"width_ratios": [1, 1.3]})
    _barh(axes[0], table["Detector"], table["f1"], "Overall F1", "F1 (mean of 10 runs)",
          colors=[GREY if d == "Sprint 1 rule" else BLUE for d in table["Detector"]])
    recall = table.set_index("Detector")[[f"recall_{p}" for p in PATTERNS]] * 100
    recall.columns = [p.replace("_", " ") for p in PATTERNS]
    sns.heatmap(recall, annot=True, fmt=".0f", cmap=SEQUENTIAL, vmin=0, vmax=100,
                linewidths=2, cbar=False, ax=axes[1])
    axes[1].set(title="Injected anomalies caught, by pattern (%)", ylabel="")
    axes[1].tick_params(axis="y", rotation=0)
    fig.suptitle("Anomaly Detectors on simulated (injected) anomalies, not real fraud",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save(fig, "anomaly_model_comparison.png")


def plot_leakage(metrics: dict) -> None:
    leakage = metrics["ml"]["leakage"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    _barh(ax, ["With amount and login columns", "Without them"],
          [leakage[k]["roc_auc"] for k in ["with_rule_columns", "without_rule_columns"]],
          "Predicting the Sprint 1 rule flag (Random Forest)", "ROC-AUC (test)")
    ax.axvline(0.5, color=INK, ls="--", lw=1)
    ax.text(0.505, 0.5, "random guess", fontsize=9, color="#666666", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    fig.tight_layout()
    _save(fig, "leakage_check.png")


def plot_training(metrics: dict) -> None:
    curves = [("Autoencoder (reconstruction)", metrics["dl"]["autoencoder_history"], "MSE"),
              ("MLP (segment)", metrics["dl"]["mlp_history"], "Cross-entropy"),
              ("CNN on GASF images (segment)", metrics["cv"]["cnn_history"], "Cross-entropy")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (title, history, ylabel) in zip(axes, curves):
        epochs = range(1, len(history["train"]) + 1)
        ax.plot(epochs, history["train"], color=BLUE, lw=2, label="train")
        ax.plot(epochs, history["val"], color=ORANGE, lw=2, label="validation")
        ax.axvline(int(np.argmin(history["val"])) + 1, color=GREY, ls="--", lw=1.2,
                   label="best epoch (kept)")
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.legend(fontsize=9)
    fig.suptitle("Deep Learning Training Curves", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save(fig, "training_curves.png")


def plot_transaction_images(train: pd.DataFrame) -> None:
    from computer_vision import image_scaler, to_images
    images = to_images(image_scaler(train), train)[:, 0]
    fig, axes = plt.subplots(1, 4, figsize=(20, 7), sharey=True, layout="constrained")
    for ax, occupation in zip(axes, sorted(train[SEGMENT_TARGET].unique())):
        mean_image = images[(train[SEGMENT_TARGET] == occupation).to_numpy()].mean(axis=0)
        mesh = ax.imshow(mean_image, cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_title(occupation)
        ax.set_xticks(range(len(SEGMENT_NUMERIC)), SEGMENT_NUMERIC, rotation=90, fontsize=8)
        ax.set_yticks(range(len(SEGMENT_NUMERIC)), SEGMENT_NUMERIC, fontsize=8)
        ax.grid(False)
    fig.colorbar(mesh, ax=axes, shrink=0.8, label="cos(phi_i + phi_j)")
    fig.suptitle("Average Transaction Image (GASF) per Occupation, the CNN's input",
                 fontsize=15, fontweight="bold")
    _save(fig, "transaction_images.png")


def plot_risk(scored: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    levels = scored["RiskLevel"].value_counts().reindex(["High", "Medium", "Low"])
    _barh(axes[0], levels.index, levels, "Transactions by risk level", "Transactions",
          fmt="%d")
    bins = np.linspace(0, 1, 26)
    for flagged, color, label in [(False, BLUE, "rule not triggered"),
                                  (True, ORANGE, "rule triggered")]:
        axes[1].hist(scored.loc[scored["RuleFlag"] == flagged, "ModelScore"], bins=bins,
                     density=True, histtype="step", lw=2, color=color, label=label)
    axes[1].set(title="Model score vs Sprint 1 rule", ylabel="Density",
                xlabel="Model score (percentile among normal transactions)")
    axes[1].legend(loc="upper left")
    fig.suptitle("Integrated Risk Score", fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save(fig, "risk_overview.png")


def main() -> None:
    metrics = load_metrics()
    plot_segment_models(metrics)
    plot_detectors(metrics)
    plot_leakage(metrics)
    plot_training(metrics)
    plot_transaction_images(split_data(build_features())[0])
    plot_risk(pd.read_csv(SCORED_PATH))


if __name__ == "__main__":
    sys.exit(main())
