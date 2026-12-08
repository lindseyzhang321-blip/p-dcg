"""Weekly fleet / procurement simulator. One run = one policy on one scenario."""
from __future__ import annotations

import numpy as np

from .config import Config
from .workload import MAX_L, Scenario

HOURS = 168.0


class Sim:
    def __init__(self, scenario: Scenario, policy):
        self.sc, self.cfg, self.policy = scenario, scenario.cfg, policy
        c = self.cfg
        T, R, A = c.weeks, c.R, c.A
        self.T, self.R, self.A = T, R, A
        self.fleet0 = c.fleet0()
        self.fleet = self.fleet0.copy()
        self.hub = np.zeros(A)
        self.arr = np.zeros((T + MAX_L + 80, R, A))
        self.arr_hub = np.zeros((T + MAX_L + 80, A))
        self.held = np.zeros((R, A))
        self.capex = np.array(c.capex_unit, float)
        self.kw = np.array(c.kw_unit, float)
        self.emb = np.array(c.embodied_t, float)
        self.pue0 = np.array(c.pue0, float)
        self.cap_kw = c.power_cap_kw()
        self.hub_region = np.array(c.hub_region)
        self.lead_base = c.lead_matrix()
        self.last_unmet = np.zeros((R, A))
        self.util_r = np.full(R, c.base_util)
        self.rr, self.aa = np.indices((R, A))
        self.m = dict(capex=0.0, energy=0.0, expedite_extra=0.0, option_fees=0.0, penalty=0.0,
                      demand=0.0, served=0.0, unmet=0.0, capacity=0.0, servers_bought=0.0,
                      embodied_t=0.0, stranded_sw=0.0, expedite_units=0.0)

    # ---------------------------------------------------------------- helpers
    def lead(self, t: int) -> np.ndarray:
        return np.clip(np.rint(self.lead_base * self.sc.lead_mult[t][None, :]), 1, 70).astype(int)

    def pipeline(self, t: int) -> np.ndarray:
        return self.arr[t + 1:].sum(axis=0)

    def hub_pipeline(self, t: int) -> np.ndarray:
        return self.arr_hub[t + 1:].sum(axis=0)

    def arrivals_within(self, t: int, h) -> np.ndarray:
        """Servers arriving in weeks t+1..t+h (h may be an [R, A] integer array)."""
        h = np.broadcast_to(np.asarray(h), (self.R, self.A))
        cum = np.cumsum(self.arr[t + 1:t + 1 + MAX_L + 60], axis=0)
        idx = np.clip(h - 1, 0, cum.shape[0] - 1)
        return cum[idx, self.rr, self.aa]

    def region_kw(self) -> np.ndarray:
        kw = (self.fleet * self.kw).sum(axis=1)
        for a in range(self.A):
            kw[self.hub_region[a]] += self.hub[a] * self.kw[a]
        return kw

    # ------------------------------------------------------------------- step
    def _serve(self, t: int):
        c, e = self.cfg, self.policy.elasticity
        D = self.sc.demand[t]
        pue = self.pue0 + c.pue_idle_penalty * np.clip(1 - self.util_r, 0, 1)
        kw = self.region_kw()
        pf = np.minimum(1.0, self.cap_kw / np.maximum(kw * pue, 1e-9))
        cap = self.fleet * pf[:, None]
        hubcap = self.hub * pf[self.hub_region]
        served = np.minimum(D, cap)
        shortage = D - served
        surplus = cap - served
        need = np.minimum(shortage, e * D)
        need_tot, sur_tot = need.sum(axis=0), surplus.sum(axis=0)
        supply = sur_tot + hubcap
        frac = np.where(need_tot > 0, np.minimum(1.0, supply / np.maximum(need_tot, 1e-9)), 0.0)
        moved = need_tot * frac
        from_regions = np.minimum(moved, sur_tot)
        from_hub = np.minimum(moved - from_regions, hubcap)
        served = served + need * frac[None, :]
        used_sur = surplus * np.where(sur_tot > 0, from_regions / np.maximum(sur_tot, 1e-9), 0.0)[None, :]
        util_ra = np.where(cap > 0, np.minimum(1.0, (np.minimum(D, cap) + used_sur) / np.maximum(cap, 1e-9)), 0.0)
        hub_util = np.where(hubcap > 0, from_hub / np.maximum(hubcap, 1e-9), 0.0)
        unmet = np.maximum(D - served, 0.0)
        # accounting
        m = self.m
        idle = c.idle_power_frac
        e_hub = (hubcap * self.kw * (idle + (1 - idle) * hub_util) * pue[self.hub_region]).sum() * HOURS * c.energy_price
        e_reg = (cap * self.kw * (idle + (1 - idle) * util_ra) * pue[:, None]).sum() * HOURS * c.energy_price
        m["energy"] += e_reg + e_hub
        m["demand"] += D.sum(); m["served"] += served.sum(); m["unmet"] += unmet.sum()
        m["capacity"] += cap.sum() + hubcap.sum()
        m["penalty"] += (unmet * self.capex * c.penalty_rate).sum()
        m["stranded_sw"] += (self.fleet * (1 - pf[:, None])).sum()
        self.util_r = np.where(cap.sum(axis=1) > 0, (util_ra * cap).sum(axis=1) / np.maximum(cap.sum(axis=1), 1e-9), 0)
        self.last_unmet = unmet
        return D, served, unmet

    def _apply_orders(self, t: int, o: dict) -> None:
        c, m = self.cfg, self.m
        L = self.lead(t)
        L2 = np.maximum(3, np.rint(0.4 * L)).astype(int)
        reg, ex, exp_ = o["reg"], o["exercise"], o["expedite"]
        for q, lead in ((reg, L), (ex, L2), (exp_, np.full_like(L, c.expedite_weeks))):
            np.add.at(self.arr, (t + lead, self.rr, self.aa), q)
        hl = L[self.hub_region, np.arange(self.A)]
        np.add.at(self.arr_hub, (t + hl, np.arange(self.A)), o["hub"])
        m["capex"] += ((reg + ex) * self.capex).sum() + (o["hub"] * self.capex).sum() + (exp_ * self.capex).sum()
        extra = (exp_ * (self.capex * c.expedite_premium + c.freight_per_server)).sum()
        m["expedite_extra"] += extra
        m["expedite_units"] += exp_.sum()
        bought = reg + ex + exp_
        m["servers_bought"] += bought.sum() + o["hub"].sum()
        m["embodied_t"] += (bought * self.emb).sum() + (o["hub"] * self.emb).sum()
        self.held = np.maximum(self.held - ex, 0.0)
        self.held = np.maximum(self.held, o["held_target"])
        m["option_fees"] += (self.held * self.capex).sum() * c.option_fee_rate / 52.0

    def run(self) -> dict:
        c = self.cfg
        self.policy.reset(self)
        for t in range(self.T):
            self.fleet += self.arr[t]
            self.hub += self.arr_hub[t]
            self.fleet = np.maximum(self.fleet - c.retire_rate * self.fleet0, 0.0)
            D, served, unmet = self._serve(t)
            self.policy.observe(t, D)
            self._apply_orders(t, self.policy.decide(self, t))
        m = dict(self.m)
        m["tco"] = m["capex"] + m["energy"] + m["expedite_extra"] + m["option_fees"] + m["penalty"]
        m["sla"] = m["served"] / m["demand"]
        m["idle_rate"] = 1.0 - m["served"] / m["capacity"]
        m["stranded_avg"] = m["stranded_sw"] / self.T
        return m
