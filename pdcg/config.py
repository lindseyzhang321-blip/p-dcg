"""Model configuration. Every number here is a modelling assumption, not a measurement."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class Config:
    weeks: int = 104                       # 24-month rolling horizon
    regions: tuple = ("us-west", "us-east", "eu-central", "ap-southeast", "sa-east")
    archs: tuple = ("gp-compute", "storage-dense", "mem-optimized", "accelerator")
    initial_fleet: int = 180_000
    region_share: tuple = (0.30, 0.25, 0.20, 0.15, 0.10)
    arch_share: tuple = (0.45, 0.25, 0.20, 0.10)
    base_util: float = 0.78                # initial demand / installed capacity
    # per-architecture economics
    capex_unit: tuple = (14_000, 17_000, 22_000, 60_000)       # USD
    kw_unit: tuple = (0.40, 0.50, 0.55, 2.00)                  # peak IT kW
    embodied_t: tuple = (1.3, 1.6, 2.0, 4.5)                   # tCO2e per server
    lead_base_weeks: tuple = (12, 14, 18, 24)
    lead_region_add: tuple = (0, 1, 2, 0, 2)                   # logistics add-on, weeks
    # facilities
    pue0: tuple = (1.12, 1.20, 1.30, 1.25, 1.40)
    pue_idle_penalty: float = 0.20         # PUE worsens as utilisation falls
    power_headroom: tuple = (0.35, 0.45, 0.30, 0.40, 0.35)     # grid cap over initial IT load
    hub_region: tuple = (0, 1, 0, 2)       # region hosting each arch's pooled hub buffer
    energy_price: float = 0.07             # USD / kWh
    idle_power_frac: float = 0.5
    retire_rate: float = 0.0005            # weekly retirement, share of initial fleet
    # costs
    penalty_rate: float = 0.012            # SLA penalty per unmet server-week, share of unit capex
    expedite_weeks: int = 3
    expedite_premium: float = 0.15
    freight_per_server: float = 400.0
    option_fee_rate: float = 0.04          # annual fee on reserved option units, share of unit capex
    # workload model
    growth_range: tuple = (0.002, 0.005)   # weekly trend growth
    season_amp: float = 0.07
    noise_ar: float = 0.6
    noise_sd: float = 0.025
    surge_prob: float = 0.015              # weekly per (region, arch)
    surge_mag: tuple = (0.08, 0.25)
    surge_len: tuple = (3, 8)
    disruption_prob: float = 0.01          # weekly per arch: supply disruption starts
    disruption_mult: tuple = (1.2, 1.6)
    disruption_len: tuple = (8, 16)
    pad_range: tuple = (0.05, 0.25)        # team demand padding
    sub_noise: float = 0.08                # idiosyncratic forecast-submission noise
    # stress test
    stress_lead_mult: float = 1.5
    stress_demand_mult: float = 1.35
    stress_start: int = 26
    stress_len: int = 26

    # ------------------------------------------------------------------ derived
    @property
    def R(self): return len(self.regions)
    @property
    def A(self): return len(self.archs)

    def fleet0(self) -> np.ndarray:
        return self.initial_fleet * np.outer(self.region_share, self.arch_share)

    def lead_matrix(self) -> np.ndarray:
        L = np.add.outer(np.array(self.lead_region_add), np.array(self.lead_base_weeks))
        return np.clip(L, 12, 24).astype(int)

    def power_cap_kw(self) -> np.ndarray:
        it = self.fleet0() @ np.array(self.kw_unit)
        return it * (1 + np.array(self.power_headroom)) * (np.array(self.pue0) + 0.10)


@dataclass
class BaselineParams:
    safety_stock: float = 0.18             # static safety stock multiplier
    ma_window: int = 4                     # moving average over submitted forecasts


@dataclass
class PDCGParams:
    elasticity: float = 0.20               # WAN workload shift bound, share of regional demand
    z_local: float = 0.5                   # tier-1 regional buffer
    z_hub: float = 2.0                     # tier-2 pooled hub buffer
    z_opt: float = 1.64                    # option-exercise trigger quantile
    opt_frac: float = 0.04                 # reserved option units, share of approved demand
    err_growth: float = 0.5                # sigma_L = sigma_1 * sqrt(L) * err_growth
    credit_mape_scale: float = 0.30        # MAPE at which forecast credit reaches 0
    gate_alpha: float = 0.10               # EWMA for bias/MAPE tracking
    holt_alpha: float = 0.25
    holt_beta: float = 0.05
    holt_phi: float = 0.95
    plan_pue_margin: float = 0.05          # planning PUE = pue0 + margin
