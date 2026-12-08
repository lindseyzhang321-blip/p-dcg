"""Forecasting components: damped-trend smoother and the forecast-accuracy credit gate."""
from __future__ import annotations

import numpy as np


class HoltDamped:
    """Vectorised damped-trend exponential smoothing with 1-step error variance tracking."""

    def __init__(self, level0: np.ndarray, alpha=0.25, beta=0.05, phi=0.95):
        self.level = level0.astype(float).copy()
        self.trend = np.zeros_like(self.level)
        self.alpha, self.beta, self.phi = alpha, beta, phi
        self.var1 = (0.04 * self.level) ** 2

    def update(self, y: np.ndarray) -> None:
        pred = self.level + self.phi * self.trend
        err = y - pred
        self.var1 = 0.9 * self.var1 + 0.1 * err ** 2
        new_level = self.alpha * y + (1 - self.alpha) * pred
        self.trend = self.beta * (new_level - self.level) + (1 - self.beta) * self.phi * self.trend
        self.level = new_level

    def forecast(self, L: np.ndarray) -> np.ndarray:
        damp = self.phi * (1 - self.phi ** L) / (1 - self.phi)
        return np.maximum(self.level + self.trend * damp, 0.0)

    def sigma(self, L: np.ndarray, growth: float = 0.5) -> np.ndarray:
        return np.sqrt(self.var1) * np.sqrt(np.maximum(L, 1)) * growth


class CreditGate:
    """Historical forecast-accuracy credit gate.

    Tracks each team's realised/submitted ratio (bias) and MAPE. Credit in [0, 1] falls
    linearly with MAPE; the approved demand is credit * bias-corrected submission plus
    (1 - credit) * the statistical forecast, so persistent padding earns no capacity.
    """

    def __init__(self, shape, horizon: int, alpha=0.10, mape_scale=0.30):
        self.alpha, self.mape_scale = alpha, mape_scale
        self.bias = np.ones(shape)
        self.mape = np.full(shape, 0.15)
        self.pending = np.full((horizon, *shape), np.nan)   # submission made for target week

    def record_submission(self, t: int, L: np.ndarray, sub: np.ndarray) -> None:
        rr, aa = np.indices(L.shape)
        tgt = np.minimum(t + L, self.pending.shape[0] - 1)
        self.pending[tgt, rr, aa] = sub

    def observe(self, t: int, actual: np.ndarray) -> None:
        s = self.pending[t]
        ok = ~np.isnan(s) & (actual > 0)
        ratio = np.where(ok, actual / np.where(ok, s, 1.0), self.bias)
        ape = np.where(ok, np.abs(actual - np.where(ok, s, 0.0)) / np.where(actual > 0, actual, 1.0), self.mape)
        self.bias = (1 - self.alpha) * self.bias + self.alpha * ratio
        self.mape = (1 - self.alpha) * self.mape + self.alpha * ape

    @property
    def credit(self) -> np.ndarray:
        return np.clip(1.0 - self.mape / self.mape_scale, 0.0, 1.0)

    def approve(self, sub: np.ndarray, stat_fc: np.ndarray) -> np.ndarray:
        c = self.credit
        return c * (sub * self.bias) + (1 - c) * stat_fc
