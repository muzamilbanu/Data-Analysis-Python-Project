"""
deep_learning.py
================
Module 8 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
PyTorch models for the two Sprint 2 tasks:

* an unsupervised autoencoder that scores transactions by reconstruction error
  for the anomaly detector benchmark;
* a supervised MLP that predicts ``CustomerOccupation`` for the customer-segment
  benchmark.

Scalers and preprocessors are fitted on train only, early stopping uses the
validation split, and the test split is touched once for final metrics.

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from feature_engineering import (ANOMALY_FEATURES, SEED, SEGMENT_CATEGORICAL,
                                 SEGMENT_NUMERIC, SEGMENT_TARGET,
                                 build_features, segment_preprocessor, split_data)
from model_evaluation import (MODELS_DIR, evaluate_detector, save_metrics,
                              segment_metrics)

AE_LATENT = 3
AE_LR = 1e-3
AE_WEIGHT_DECAY = 1e-5
AE_BATCH = 64
AE_MAX_EPOCHS = 200
AE_PATIENCE = 15

MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4
MLP_BATCH = 64
MLP_MAX_EPOCHS = 150
MLP_PATIENCE = 15

AUTOENCODER_PATH = MODELS_DIR / "autoencoder.pt"


# --------------------------------------------------------------------------- #
# Autoencoder
# --------------------------------------------------------------------------- #
class Autoencoder(nn.Module):
    """10 -> 16 -> 8 -> 3 bottleneck -> 8 -> 16 -> 10 reconstruction network."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, AE_LATENT),
        )
        # Linear bottleneck output, ReLU only between decoder layers.
        self.decoder = nn.Sequential(
            nn.Linear(AE_LATENT, 8), nn.ReLU(),
            nn.Linear(8, 16), nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_autoencoder(train: pd.DataFrame, val: pd.DataFrame
                      ) -> tuple[Autoencoder, StandardScaler, dict[str, list[float]]]:
    """Fit scaler and autoencoder on unflagged rows; early stop on val loss."""
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    normal_train = train[~train["IsAnomaly"].astype(bool)]
    normal_val = val[~val["IsAnomaly"].astype(bool)]

    scaler = StandardScaler().fit(normal_train[ANOMALY_FEATURES])
    x_train = torch.tensor(scaler.transform(normal_train[ANOMALY_FEATURES]),
                           dtype=torch.float32)
    x_val = torch.tensor(scaler.transform(normal_val[ANOMALY_FEATURES]),
                         dtype=torch.float32)

    model = Autoencoder(len(ANOMALY_FEATURES))
    optimiser = torch.optim.Adam(model.parameters(), lr=AE_LR,
                                 weight_decay=AE_WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(SEED)

    history: dict[str, list[float]] = {"train": [], "val": []}
    best_val, best_state, stale = float("inf"), None, 0

    for _ in range(AE_MAX_EPOCHS):
        model.train()
        order = rng.permutation(len(x_train))
        total = 0.0
        for start in range(0, len(order), AE_BATCH):
            batch = x_train[order[start:start + AE_BATCH]]
            optimiser.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), x_val).item()
        history["train"].append(total / len(x_train))
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= AE_PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, scaler, history


def autoencoder_score(model: Autoencoder, scaler: StandardScaler,
                      df: pd.DataFrame) -> np.ndarray:
    """Per-row mean squared reconstruction error."""
    x = torch.tensor(scaler.transform(df[ANOMALY_FEATURES]), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        recon = model(x)
    return ((recon - x) ** 2).mean(dim=1).numpy()


def save_autoencoder(model: Autoencoder, scaler: StandardScaler,
                     path: Path = AUTOENCODER_PATH) -> Path:
    """Persist weights and the fitted scaler parameters."""
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "features": ANOMALY_FEATURES,
    }, path)
    return path


def load_autoencoder(path: Path | str = AUTOENCODER_PATH
                     ) -> tuple[Autoencoder, StandardScaler]:
    """Rebuild the autoencoder and its scaler from a saved checkpoint."""
    payload = torch.load(path, weights_only=True)
    features = payload["features"]
    model = Autoencoder(len(features))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    scaler = StandardScaler()
    mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
    scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
    scaler.mean_ = mean
    scaler.scale_ = scale
    scaler.var_ = scale ** 2
    scaler.n_features_in_ = len(features)
    scaler.feature_names_in_ = np.asarray(features, dtype=object)
    return model, scaler


# --------------------------------------------------------------------------- #
# Segment MLP
# --------------------------------------------------------------------------- #
class SegmentMLP(nn.Module):
    """input -> 64 -> 32 -> 4 feed-forward classifier with dropout."""

    def __init__(self, input_dim: int, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_segment_mlp(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
                      ) -> tuple[dict, dict[str, list[float]]]:
    """Train the segment MLP and return test metrics and loss history."""
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    preprocessor = segment_preprocessor()
    columns = SEGMENT_NUMERIC + SEGMENT_CATEGORICAL
    x_train = torch.tensor(
        preprocessor.fit_transform(train[columns]).astype(np.float32))
    x_val = torch.tensor(
        preprocessor.transform(val[columns]).astype(np.float32))
    x_test = torch.tensor(
        preprocessor.transform(test[columns]).astype(np.float32))

    classes = sorted(train[SEGMENT_TARGET].unique().tolist())
    label_to_idx = {label: i for i, label in enumerate(classes)}
    y_train = torch.tensor(train[SEGMENT_TARGET].map(label_to_idx).to_numpy(),
                           dtype=torch.long)
    y_val = torch.tensor(val[SEGMENT_TARGET].map(label_to_idx).to_numpy(),
                         dtype=torch.long)

    model = SegmentMLP(x_train.shape[1], len(classes))
    optimiser = torch.optim.Adam(model.parameters(), lr=MLP_LR,
                                 weight_decay=MLP_WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEED)

    history: dict[str, list[float]] = {"train": [], "val": []}
    best_val, best_state, stale = float("inf"), None, 0

    for _ in range(MLP_MAX_EPOCHS):
        model.train()
        order = rng.permutation(len(x_train))
        total = 0.0
        for start in range(0, len(order), MLP_BATCH):
            idx = order[start:start + MLP_BATCH]
            optimiser.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        history["train"].append(total / len(x_train))
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= MLP_PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_idx = model(x_test).argmax(dim=1).numpy()
    class_array = np.asarray(classes)
    metrics = segment_metrics(test[SEGMENT_TARGET].to_numpy(),
                              class_array[pred_idx])
    return metrics, history


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    df = build_features()
    train, val, test = split_data(df)
    print(f"Rows: train={len(train)}  validation={len(val)}  test={len(test)}")

    model, scaler, ae_history = train_autoencoder(train, val)
    ae_metrics = evaluate_detector(
        lambda frame: autoencoder_score(model, scaler, frame), val, test)
    saved = save_autoencoder(model, scaler)
    print(f"[deep_learning] Autoencoder trained for {len(ae_history['train'])} "
          f"epochs, saved -> {saved.relative_to(saved.parents[1])}")
    print(f"  threshold={ae_metrics['threshold']:.4f}  "
          f"roc_auc={ae_metrics['roc_auc']:.4f}  pr_auc={ae_metrics['pr_auc']:.4f}  "
          f"f1={ae_metrics['f1']:.4f}")

    mlp_metrics, mlp_history = train_segment_mlp(train, val, test)
    print(f"[deep_learning] Segment MLP trained for "
          f"{len(mlp_history['train'])} epochs")
    print(f"  accuracy={mlp_metrics['accuracy']:.4f}  "
          f"macro_f1={mlp_metrics['macro_f1']:.4f}")

    save_metrics("dl_metrics", {
        "detectors": {"Autoencoder": ae_metrics},
        "autoencoder_history": ae_history,
        "segment": {"MLP": mlp_metrics},
        "mlp_history": mlp_history,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
