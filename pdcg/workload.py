"""Synthetic non-stationary workload and supply scenario (one Monte Carlo trajectory)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import Config

MAX_L = 40  # forecast look-ahead room beyond the horizon


@dataclass
class Scenario:
    cfg: Config
    mean_demand: np.ndarray   # [T+MAX_L, R, A] expected demand, visible to product teams
    demand: np.ndarray        # [T, R, A] realised demand (server-equivalents)
    lead_mult: np.ndarray     # [T, A] supply-disruption multiplier on lead time
    pad: np.ndarray           # [R, A] team demand padding
    sub_noise: np.ndarray     # [T, R, A] multiplicative submission noise
    stress: bool

    def submission(self, t: int, L: np.ndarray) -> np.ndarray:
        """Demand each region/arch team submits at week t for its own lead-time horizon."""
        idx = np.minimum(t + L, self.mean_demand.shape[0] - 1)
        rr, aa = np.indices(L.shape)
        return self.mean_demand[idx, rr, aa] * (1 + self.pad) * self.sub_noise[t]


def make_scenario(cfg: Config, seed: int, stress: bool = False) -> Scenario:
    rng = np.random.default_rng(seed)
    T, R, A = cfg.weeks, cfg.R, cfg.A
    tt = np.arange(T + MAX_L)[:, None, None]
    base = cfg.base_util * cfg.fleet0()
    g = rng.uniform(*cfg.growth_range, size=(R, A))
    phase = rng.uniform(0, 2 * np.pi, size=(R, 1))
    mean = base * (1 + g * tt) * (1 + cfg.season_amp * np.sin(2 * np.pi * tt / 52 + phase))

    noise = np.zeros((T, R, A))
    e = np.zeros((R, A))
    for t in range(T):
        e = cfg.noise_ar * e + rng.normal(0, cfg.noise_sd, size=(R, A))
        noise[t] = e
    surge = np.zeros((T, R, A))
    starts = rng.random((T, R, A)) < cfg.surge_prob
    for t, r, a in zip(*np.nonzero(starts)):
        mag = rng.uniform(*cfg.surge_mag)
        ln = rng.integers(cfg.surge_len[0], cfg.surge_len[1] + 1)
        surge[t:t + ln, r, a] += mag
    demand = mean[:T] * (1 + noise + surge)

    lead_mult = np.ones((T, A))
    dstart = rng.random((T, A)) < cfg.disruption_prob
    for t, a in zip(*np.nonzero(dstart)):
        m = rng.uniform(*cfg.disruption_mult)
        ln = rng.integers(cfg.disruption_len[0], cfg.disruption_len[1] + 1)
        lead_mult[t:t + ln, a] = np.maximum(lead_mult[t:t + ln, a], m)

    if stress:
        lead_mult = lead_mult * cfg.stress_lead_mult
        ramp = np.ones(T)
        s, n = cfg.stress_start, cfg.stress_len
        ramp[s:s + n] = cfg.stress_demand_mult
        ramp[s:s + 4] = np.linspace(1, cfg.stress_demand_mult, 4)
        demand = demand * ramp[:, None, None]

    pad = rng.uniform(*cfg.pad_range, size=(R, A))
    sub_noise = np.exp(rng.normal(0, cfg.sub_noise, size=(T, R, A)))
    return Scenario(cfg, mean, demand, lead_mult, pad, sub_noise, stress)
