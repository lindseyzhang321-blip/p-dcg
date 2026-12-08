import unittest
from dataclasses import replace

import numpy as np

from pdcg.analysis import experiment, bootstrap_ci
from pdcg.config import Config, PDCGParams
from pdcg.forecast import CreditGate, HoltDamped
from pdcg.policies import BaselinePolicy, PDCGPolicy
from pdcg.simulator import Sim
from pdcg.stats import wilcoxon_signed_rank
from pdcg.workload import make_scenario

CFG = Config()


class ConfigTests(unittest.TestCase):
    def test_fleet_totals_and_leads(self):
        self.assertAlmostEqual(CFG.fleet0().sum(), 180_000)
        L = CFG.lead_matrix()
        self.assertTrue(L.min() >= 12 and L.max() <= 24)
        self.assertEqual(CFG.R, 5)
        self.assertEqual(CFG.A, 4)


class ScenarioTests(unittest.TestCase):
    def test_deterministic_and_paired(self):
        a, b = make_scenario(CFG, 7), make_scenario(CFG, 7)
        self.assertTrue(np.array_equal(a.demand, b.demand))
        self.assertFalse(np.array_equal(a.demand, make_scenario(CFG, 8).demand))

    def test_stress_extends_leads_and_spikes_demand(self):
        n, s = make_scenario(CFG, 3), make_scenario(CFG, 3, stress=True)
        self.assertTrue(np.allclose(s.lead_mult, n.lead_mult * CFG.stress_lead_mult))
        self.assertGreater(s.demand[30:50].sum(), 1.3 * n.demand[30:50].sum())


class ForecastTests(unittest.TestCase):
    def test_holt_tracks_linear_trend(self):
        h = HoltDamped(np.array([100.0]), alpha=0.5, beta=0.3, phi=1.0 - 1e-9)
        for t in range(1, 60):
            h.update(np.array([100.0 + 2 * t]))
        self.assertAlmostEqual(float(h.forecast(np.array([5]))[0]), 100 + 2 * 64, delta=6)

    def test_credit_gate_removes_persistent_padding(self):
        g = CreditGate((1, 1), 200, alpha=0.1, mape_scale=0.30)
        stat = np.array([[100.0]])
        for t in range(1, 120):
            actual = np.array([[100.0]])
            g.record_submission(t - 3, np.array([[3]]), actual * 1.30)  # team pads 30%
            g.observe(t, actual)
        approved = g.approve(np.array([[130.0]]), stat)
        self.assertLess(abs(float(approved[0, 0]) - 100.0), 3.0)

    def test_gate_credit_falls_with_noise(self):
        g = CreditGate((1, 1), 200, alpha=0.2, mape_scale=0.30)
        rng = np.random.default_rng(0)
        for t in range(1, 100):
            actual = np.array([[100.0]])
            g.record_submission(t - 3, np.array([[3]]), actual * np.exp(rng.normal(0, 0.4)))
            g.observe(t, actual)
        self.assertLess(float(g.credit[0, 0]), 0.5)


class SimulationTests(unittest.TestCase):
    def test_run_is_deterministic_and_nonnegative(self):
        sc = make_scenario(CFG, 11)
        r1 = Sim(sc, PDCGPolicy()).run()
        r2 = Sim(sc, PDCGPolicy()).run()
        self.assertEqual(r1["tco"], r2["tco"])
        for k in ("capex", "energy", "penalty", "option_fees", "expedite_extra", "servers_bought"):
            self.assertGreaterEqual(r1[k], 0)
        self.assertTrue(0 <= r1["sla"] <= 1 and 0 <= r1["idle_rate"] <= 1)

    def test_tco_is_sum_of_components(self):
        m = Sim(make_scenario(CFG, 2), BaselinePolicy()).run()
        parts = m["capex"] + m["energy"] + m["expedite_extra"] + m["option_fees"] + m["penalty"]
        self.assertAlmostEqual(m["tco"], parts, places=3)

    def test_power_cap_binds_baseline_but_not_pdcg(self):
        tight = replace(CFG, power_headroom=(0.10,) * 5)
        sc = make_scenario(tight, 5)
        b, p = Sim(sc, BaselinePolicy()).run(), Sim(sc, PDCGPolicy()).run()
        self.assertGreater(b["stranded_avg"], 0.0)
        self.assertLess(p["stranded_avg"], b["stranded_avg"])

    def test_wan_elasticity_alone_helps_sla_under_stress(self):
        # Elasticity without the physical hub buffer; the hub's effect is measured by `pdcg ablation`.
        s_on, s_off = [], []
        for seed in range(6):
            sc = make_scenario(CFG, seed, stress=True)
            s_on.append(Sim(sc, PDCGPolicy(PDCGParams(z_hub=0.0))).run()["sla"])
            s_off.append(Sim(sc, PDCGPolicy(use_pooling=False)).run()["sla"])
        self.assertGreaterEqual(np.mean(s_on), np.mean(s_off))

    def test_no_orders_without_demand_growth_pressure(self):
        flat = replace(CFG, growth_range=(0.0, 0.0), season_amp=0.0, surge_prob=0.0, noise_sd=0.0,
                       pad_range=(0.0, 0.0), sub_noise=0.0, base_util=0.60)
        m = Sim(make_scenario(flat, 1), PDCGPolicy()).run()
        self.assertLess(m["servers_bought"], 0.10 * flat.initial_fleet)  # retirements only


class ExperimentTests(unittest.TestCase):
    def test_paired_experiment_small(self):
        r = experiment(6, CFG, seed=100)
        self.assertEqual(r["n"], 6)
        lo, hi = r["tco_reduction_pct"]["ci95"]
        self.assertLessEqual(lo, r["tco_reduction_pct"]["mean"] + 1e-9)
        self.assertGreaterEqual(hi, r["tco_reduction_pct"]["mean"] - 1e-9)
        self.assertEqual(r, experiment(6, CFG, seed=100))

    def test_bootstrap_ci_contains_mean(self):
        x = np.random.default_rng(1).normal(10, 2, 200)
        lo, hi = bootstrap_ci(x)
        self.assertTrue(lo < x.mean() < hi)

    def test_wilcoxon_paired(self):
        self.assertLess(wilcoxon_signed_rank(list(range(10, 30)), list(range(0, 20)))["p"], 0.001)


if __name__ == "__main__":
    unittest.main()
