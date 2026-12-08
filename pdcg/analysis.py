"""Monte Carlo experiment runner, paired statistics, and ablations."""
from __future__ import annotations

import numpy as np

from .config import BaselineParams, Config, PDCGParams
from .policies import BaselinePolicy, PDCGPolicy
from .simulator import Sim
from .stats import wilcoxon_signed_rank
from .workload import make_scenario

KEYS = ("tco", "capex", "energy", "expedite_extra", "option_fees", "penalty", "sla", "idle_rate",
        "servers_bought", "embodied_t", "stranded_avg", "expedite_units")


def run_pair(cfg: Config, seed: int, stress: bool, baseline, challenger) -> tuple:
    sc = make_scenario(cfg, seed, stress)
    return Sim(sc, baseline).run(), Sim(sc, challenger).run()


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def experiment(n: int = 1000, cfg: Config = Config(), seed: int = 0, stress: bool = False,
               challenger_factory=PDCGPolicy, baseline_params: BaselineParams = BaselineParams()) -> dict:
    base = {k: np.empty(n) for k in KEYS}
    chal = {k: np.empty(n) for k in KEYS}
    for i in range(n):
        b, c = run_pair(cfg, seed + i, stress, BaselinePolicy(baseline_params), challenger_factory())
        for k in KEYS:
            base[k][i], chal[k][i] = b[k], c[k]
    red = lambda k: 100.0 * (base[k] - chal[k]) / base[k]
    tco_red = red("tco")
    emb_red = red("embodied_t")
    wx = wilcoxon_signed_rank(base["tco"].tolist(), chal["tco"].tolist())
    return {
        "n": n, "stress": stress, "seed": seed,
        "tco_usd_m": {"baseline": base["tco"].mean() / 1e6, "challenger": chal["tco"].mean() / 1e6},
        "tco_reduction_pct": {"mean": float(tco_red.mean()), "ci95": bootstrap_ci(tco_red)},
        "idle_rate": {"baseline": float(base["idle_rate"].mean()), "challenger": float(chal["idle_rate"].mean())},
        "sla": {"baseline": float(base["sla"].mean()), "challenger": float(chal["sla"].mean()),
                "challenger_min": float(chal["sla"].min())},
        "embodied_co2e_t": {"baseline": float(base["embodied_t"].mean()), "challenger": float(chal["embodied_t"].mean()),
                            "reduction_pct": float(emb_red.mean()),
                            "saved_t": float((base["embodied_t"] - chal["embodied_t"]).mean())},
        "stranded_servers_avg": {"baseline": float(base["stranded_avg"].mean()),
                                 "challenger": float(chal["stranded_avg"].mean())},
        "expedite_units": {"baseline": float(base["expedite_units"].mean()),
                           "challenger": float(chal["expedite_units"].mean())},
        "wilcoxon_tco": wx,
        "note": "Model outputs under stated assumptions; not empirical measurements.",
    }


def ablation(n: int = 200, cfg: Config = Config(), seed: int = 0, stress: bool = False) -> dict:
    variants = {
        "P-DCG (full)": lambda: PDCGPolicy(),
        "- credit gate": lambda: PDCGPolicy(use_gate=False),
        "- hub pooling / WAN elasticity": lambda: PDCGPolicy(use_pooling=False),
        "- three-tier procurement": lambda: PDCGPolicy(use_tiers=False),
    }
    return {name: experiment(n, cfg, seed, stress, f) for name, f in variants.items()}


def fmt_p(p: float) -> str:
    return "<1e-15" if p < 1e-15 else f"{p:.3g}"


def format_experiment(r: dict, label: str = "") -> str:
    t, ci = r["tco_reduction_pct"], r["tco_reduction_pct"]["ci95"]
    e, s, i = r["embodied_co2e_t"], r["sla"], r["idle_rate"]
    w = r["wilcoxon_tco"]
    head = f"== {label or ('Stress test' if r['stress'] else 'Baseline scenario')} (n={r['n']} trajectories) =="
    return "\n".join([
        head,
        f"2-yr TCO (USD M)   : static SSP {r['tco_usd_m']['baseline']:.2f}  ->  P-DCG {r['tco_usd_m']['challenger']:.2f}",
        f"TCO reduction      : {t['mean']:.2f}%  (95% bootstrap CI [{ci[0]:.2f}%, {ci[1]:.2f}%])",
        f"Mean idle rate     : {i['baseline']:.1%}  ->  {i['challenger']:.1%}",
        f"Compute SLA (mean) : {s['baseline']:.2%}  ->  {s['challenger']:.2%}   (P-DCG worst trajectory {s['challenger_min']:.2%})",
        f"Embodied CO2e      : {e['baseline']:,.0f} t -> {e['challenger']:,.0f} t  ({e['reduction_pct']:.2f}% lower, {e['saved_t']:,.0f} t saved)",
        f"Stranded servers   : {r['stranded_servers_avg']['baseline']:,.0f} -> {r['stranded_servers_avg']['challenger']:,.0f} (avg, power-capped)",
        f"Wilcoxon signed-rank on paired TCO: W={w['W']:.0f} z={w['z']:.2f} p={fmt_p(w['p'])} (n={w['n']})",
    ])
