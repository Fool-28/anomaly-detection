"""Anomaly detectors. Each one is fit on normal data only and returns a score where higher means
more anomalous. Thresholds are calibrated afterwards on held-out normal data to a target false
positive rate, so the models are compared at the same alert budget.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .simulator import METRICS


class PerServiceScaler:
    """Standardises features per service, so one model can serve services with different baselines."""

    def fit(self, X: pd.DataFrame, services: pd.Series):
        self.scalers = {s: StandardScaler().fit(X[services == s]) for s in services.unique()}
        return self

    def transform(self, X: pd.DataFrame, services: pd.Series) -> np.ndarray:
        out = np.zeros(X.shape, dtype=float)
        for s, sc in self.scalers.items():
            m = (services == s).to_numpy()
            if m.any():
                out[m] = sc.transform(X[m])
        return np.clip(out, -20, 20)


class Detector:
    name = "base"
    threshold: float = np.inf

    def fit(self, X: pd.DataFrame, services: pd.Series) -> "Detector": ...
    def score(self, X: pd.DataFrame, services: pd.Series) -> np.ndarray: ...

    def calibrate(self, X: pd.DataFrame, services: pd.Series, target_fpr: float) -> float:
        self.threshold = float(np.quantile(self.score(X, services), 1 - target_fpr))
        return self.threshold

    def predict(self, X, services) -> np.ndarray:
        return (self.score(X, services) > self.threshold).astype(int)


class StaticThresholdDetector(Detector):
    """Statistical baseline 1: how many sigmas each raw metric is from its normal-period mean."""
    name = "static_3sigma"

    def fit(self, X, services):
        self.stats = {s: (X.loc[services == s, METRICS].mean(), X.loc[services == s, METRICS].std())
                      for s in services.unique()}
        return self

    def score(self, X, services):
        out = np.zeros(len(X))
        for s, (mu, sd) in self.stats.items():
            m = (services == s).to_numpy()
            out[m] = ((X.loc[m, METRICS] - mu).abs() / sd).max(axis=1).to_numpy()
        return out


class RollingZScoreDetector(Detector):
    """Statistical baseline 2: largest rolling z-score across metrics (deviation from the last 5 min)."""
    name = "rolling_zscore"

    def fit(self, X, services):
        self.cols = [c for c in X.columns if c.endswith("_z_30")]
        return self

    def score(self, X, services):
        return X[self.cols].abs().max(axis=1).to_numpy()


class IsolationForestDetector(Detector):
    name = "isolation_forest"

    def __init__(self, n_estimators: int = 300, seed: int = 0):
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=512, random_state=seed, n_jobs=-1)

    def fit(self, X, services):
        self.scaler = PerServiceScaler().fit(X, services)
        self.model.fit(self.scaler.transform(X, services))
        return self

    def score(self, X, services):
        return -self.model.score_samples(self.scaler.transform(X, services))


class AutoencoderDetector(Detector):
    """Dense autoencoder (bottleneck MLP trained to reproduce its input); score = reconstruction error."""
    name = "autoencoder"

    def __init__(self, hidden=(48, 12, 48), seed: int = 0):
        self.model = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", alpha=1e-4,
                                  learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                                  n_iter_no_change=10, random_state=seed)

    def fit(self, X, services):
        self.scaler = PerServiceScaler().fit(X, services)
        Z = self.scaler.transform(X, services)
        self.model.fit(Z, Z)
        return self

    def score(self, X, services):
        Z = self.scaler.transform(X, services)
        return np.mean((self.model.predict(Z) - Z) ** 2, axis=1)


ALL_DETECTORS = [StaticThresholdDetector, RollingZScoreDetector, IsolationForestDetector, AutoencoderDetector]
