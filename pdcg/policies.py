"""Procurement policies: the static safety-stock baseline and P-DCG."""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from .config import BaselineParams, PDCGParams
from .forecast import CreditGate, HoltDamped
from .workload import MAX_L


class BaselinePolicy:
    """Siloed planning: padded team submissions, linear moving average, static 18% safety stock."""
    name = "Static SSP"
    elasticity = 0.0

    def __init__(self, params: BaselineParams = BaselineParams()):
        self.p = params

    def reset(self, sim):
        self.hist = deque(maxlen=self.p.ma_window)

    def observe(self, t, D):
        pass

    def decide(self, sim, t):
        L = sim.lead(t)
        self.hist.append(sim.sc.submission(t, L))
        f = np.mean(self.hist, axis=0)
        target = f * (1 + self.p.safety_stock)
        reg = np.maximum(0.0, target - (sim.fleet + sim.pipeline(t)))
        exp_ = np.maximum(0.0, sim.last_unmet - sim.arrivals_within(t, sim.cfg.expedite_weeks))  # reactive
        z = np.zeros_like(reg)
        return dict(reg=reg, hub=np.zeros(sim.A), exercise=z, expedite=exp_, held_target=z)


class PDCGPolicy:
    """Credit gate + two-tier hub pooling + three-tier PUE-aware procurement."""
    name = "P-DCG"

    def __init__(self, params: PDCGParams = PDCGParams(), use_gate=True, use_pooling=True, use_tiers=True):
        self.p, self.use_gate, self.use_pooling, self.use_tiers = params, use_gate, use_pooling, use_tiers
        self.elasticity = params.elasticity if use_pooling else 0.0

    def reset(self, sim):
        p = self.p
        base = sim.sc.mean_demand[0]
        self.holt = HoltDamped(base, p.holt_alpha, p.holt_beta, p.holt_phi)
        self.gate = CreditGate((sim.R, sim.A), sim.T + MAX_L + 2, p.gate_alpha, p.credit_mape_scale)

    def observe(self, t, D):
        self.holt.update(D)
        self.gate.observe(t, D)

    def decide(self, sim, t):
        p, cfg = self.p, sim.cfg
        L = sim.lead(t)
        sub = sim.sc.submission(t, L)
        self.gate.record_submission(t, L, sub)
        fc = self.holt.forecast(L)
        approved = self.gate.approve(sub, fc) if self.use_gate else sub
        sig = self.holt.sigma(L, p.err_growth)
        pipe = sim.pipeline(t)

        target = approved + p.z_local * sig
        reg = np.maximum(0.0, target - (sim.fleet + pipe))

        hub = np.zeros(sim.A)
        if self.use_pooling:
            pooled = np.sqrt((sig ** 2).sum(axis=0))
            hub_t = p.z_hub * pooled
            hub_pos = sim.hub + sim.hub_pipeline(t)
            hub = np.maximum(0.0, hub_t - hub_pos)

        ex = np.zeros_like(reg)
        exp_ = np.zeros_like(reg)
        held_target = np.zeros_like(reg)
        hub_share = sim.hub.sum() / sim.R if self.use_pooling else 0.0
        h = cfg.expedite_weeks
        if self.use_tiers:
            held_target = p.opt_frac * approved
            L2 = np.maximum(3, np.rint(0.4 * L)).astype(int)
            fc2, sg2 = self.holt.forecast(L2), self.holt.sigma(L2, p.err_growth)
            cap2 = sim.fleet + sim.arrivals_within(t, L2)
            cover2 = np.minimum(hub_share, self.elasticity * fc2)   # hub can only serve up to the WAN elasticity bound
            ex = np.minimum(sim.held, np.maximum(0.0, fc2 + p.z_opt * sg2 - cap2 - cover2))
            fc3, sg3 = self.holt.forecast(np.full_like(L, h)), self.holt.sigma(np.full_like(L, h), p.err_growth)
            cap3 = sim.fleet + sim.arrivals_within(t, h)
            cover3 = np.minimum(hub_share, self.elasticity * fc3)
            exp_ = np.maximum(0.0, fc3 + p.z_opt * sg3 - cap3 - cover3)
        else:  # reactive expedite only, as in the baseline
            exp_ = np.maximum(0.0, sim.last_unmet - sim.arrivals_within(t, h))

        # PUE / power synchronisation: clip new orders to the facility's power headroom.
        pue_plan = sim.pue0 + p.plan_pue_margin
        proj = (sim.fleet + pipe) * sim.kw
        proj_kw = proj.sum(axis=1)
        for a in range(sim.A):
            proj_kw[sim.hub_region[a]] += (sim.hub[a] + sim.hub_pipeline(t)[a]) * sim.kw[a]
        headroom = np.maximum(sim.cap_kw / pue_plan - proj_kw, 0.0)
        new_kw = ((reg + ex + exp_) * sim.kw).sum(axis=1)
        for a in range(sim.A):
            new_kw[sim.hub_region[a]] += hub[a] * sim.kw[a]
        scale = np.where(new_kw > headroom, headroom / np.maximum(new_kw, 1e-9), 1.0)
        reg, ex, exp_ = reg * scale[:, None], ex * scale[:, None], exp_ * scale[:, None]
        hub = hub * scale[sim.hub_region]
        return dict(reg=reg, hub=hub, exercise=ex, expedite=exp_, held_target=held_target)
