"""
computer_vision.py
==================
Module 9 (Sprint 2) of the Banking Transaction Anomaly project.

Responsibility
--------------
The dataset has no images. This module is an experiment that encodes each
tabular row as a small image (Gramian Angular Summation Field) and trains a
CNN on them, evaluated on the same customer-segment task and the same
account-grouped split as the tabular models:

  * scale SEGMENT_NUMERIC features to [-1, 1] (train only);
  * encode each 10-feature row as a 10x10 GASF image;
  * train TransactionCNN (PyTorch, CPU) with early stopping on val loss;
  * report test segment metrics and save the model weights.

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

from feature_engineering import (SEED, SEGMENT_NUMERIC, SEGMENT_TARGET,
                                 build_features, split_data)
from model_evaluation import MODELS_DIR, save_metrics, segment_metrics

BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 12
LR = 1e-3
WEIGHT_DECAY = 1e-4
IMAGE_SIZE = 10  # len(SEGMENT_NUMERIC)
N_CLASSES = 4

torch.manual_seed(SEED)
torch.set_num_threads(2)


# --------------------------------------------------------------------------- #
# 1. Tabular rows -> GASF images
# --------------------------------------------------------------------------- #
def transactions_to_images(X: np.ndarray) -> np.ndarray:
    """Encode scaled rows (n, d) in [-1, 1] as GASF images (n, 1, d, d)."""
    X = np.clip(np.asarray(X, dtype=np.float32), -1.0, 1.0)
    # cos(phi_i + phi_j) = x_i*x_j - sqrt(1-x_i^2)*sqrt(1-x_j^2)
    root = np.sqrt(np.clip(1.0 - X * X, 0.0, 1.0))
    gasf = X[:, :, None] * X[:, None, :] - root[:, :, None] * root[:, None, :]
    return gasf.astype(np.float32)[:, None, :, :]


def image_scaler(train: pd.DataFrame) -> MinMaxScaler:
    """MinMaxScaler to [-1, 1], fitted on train numeric features only."""
    scaler = MinMaxScaler(feature_range=(-1, 1), clip=True)
    scaler.fit(train[SEGMENT_NUMERIC].to_numpy(dtype=np.float64))
    return scaler


def to_images(scaler: MinMaxScaler, df: pd.DataFrame) -> np.ndarray:
    """Scale ``df`` with ``scaler`` and encode it as GASF images."""
    scaled = scaler.transform(df[SEGMENT_NUMERIC].to_numpy(dtype=np.float64))
    return transactions_to_images(scaled)


# --------------------------------------------------------------------------- #
# 2. Model
# --------------------------------------------------------------------------- #
class TransactionCNN(nn.Module):
    """Small CNN for 10x10 single-channel transaction images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 10x10 -> 5x5
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------- #
# 3. Training / evaluation
# --------------------------------------------------------------------------- #
def _labels(df: pd.DataFrame, label_to_idx: dict[str, int]) -> np.ndarray:
    return np.array([label_to_idx[v] for v in df[SEGMENT_TARGET]], dtype=np.int64)


def _val_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
              criterion: nn.Module) -> float:
    model.eval()
    with torch.no_grad():
        return float(criterion(model(x), y).item())


def train_cnn(train: pd.DataFrame, val: pd.DataFrame,
              test: pd.DataFrame) -> tuple[dict, dict]:
    """Train the CNN with early stopping; return test metrics and history."""
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    classes = sorted(train[SEGMENT_TARGET].unique())
    label_to_idx = {name: i for i, name in enumerate(classes)}

    scaler = image_scaler(train)
    x_train = torch.from_numpy(to_images(scaler, train))
    x_val = torch.from_numpy(to_images(scaler, val))
    x_test = torch.from_numpy(to_images(scaler, test))
    y_train = torch.from_numpy(_labels(train, label_to_idx))
    y_val = torch.from_numpy(_labels(val, label_to_idx))

    model = TransactionCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(SEED)

    train_hist: list[float] = []
    val_hist: list[float] = []
    best_val, best_state, wait = float("inf"), None, 0
    n = len(x_train)

    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=generator)
        total = 0.0
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = criterion(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(idx)
        train_loss = total / n
        val_loss = _val_loss(model, x_val, y_val, criterion)
        train_hist.append(train_loss)
        val_hist.append(val_loss)

        if val_loss < best_val:
            best_val, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"[computer_vision] Early stop at epoch {epoch + 1} "
                      f"(best val loss {best_val:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_idx = model(x_test).argmax(dim=1).numpy()
    pred_labels = [classes[i] for i in pred_idx]
    metrics = segment_metrics(test[SEGMENT_TARGET].to_numpy(), pred_labels)

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "transaction_cnn.pt")
    print(f"[computer_vision] Saved -> {(MODELS_DIR / 'transaction_cnn.pt').name}")

    return metrics, {"train": train_hist, "val": val_hist}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    df = build_features()
    train, val, test = split_data(df)
    print(f"Rows: train={len(train)}  validation={len(val)}  test={len(test)}")
    print(f"Image shape: [1, {IMAGE_SIZE}, {IMAGE_SIZE}]  "
          f"features: {len(SEGMENT_NUMERIC)}")

    metrics, history = train_cnn(train, val, test)
    print(f"Epochs run: {len(history['train'])}  "
          f"best val loss: {min(history['val']):.4f}")
    print("Test metrics (CNN on GASF images):")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    save_metrics("cv_metrics", {
        "segment": {"CNN on GASF images": metrics},
        "cnn_history": history,
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE],
        "feature_order": SEGMENT_NUMERIC,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
