"""CLI: run | stress | ablation | trajectory."""
from __future__ import annotations

import argparse
import json
import sys

from .analysis import ablation, experiment, fmt_p, format_experiment
from .config import Config
from .policies import BaselinePolicy, PDCGPolicy
from .simulator import Sim
from .workload import make_scenario


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pdcg", description="P-DCG governance simulator")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("run", "baseline-scenario Monte Carlo"), ("stress", "50% lead-time + 35% demand spike"),
                      ("ablation", "remove each P-DCG component in turn")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("-n", "--trajectories", type=int, default=1000 if name != "ablation" else 200)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--json", action="store_true")
    t = sub.add_parser("trajectory", help="print one trajectory's cost breakdown for both policies")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--stress", action="store_true")
    a = p.parse_args(argv)
    cfg = Config()

    if a.cmd in ("run", "stress"):
        r = experiment(a.trajectories, cfg, a.seed, stress=(a.cmd == "stress"))
        print(json.dumps(r, indent=2, default=float) if a.json else format_experiment(r))
    elif a.cmd == "ablation":
        res = ablation(a.trajectories, cfg, a.seed)
        if a.json:
            print(json.dumps(res, indent=2, default=float))
        else:
            print(f"{'variant':34} {'TCO red.%':>10} {'SLA':>8} {'idle':>7}")
            for k, r in res.items():
                print(f"{k:34} {r['tco_reduction_pct']['mean']:>10.2f} {r['sla']['challenger']:>8.2%} {r['idle_rate']['challenger']:>7.1%}")
    else:
        sc = make_scenario(cfg, a.seed, a.stress)
        for pol in (BaselinePolicy(), PDCGPolicy()):
            m = Sim(sc, pol).run()
            print(f"{pol.name:11} TCO ${m['tco']/1e6:,.1f}M  capex ${m['capex']/1e6:,.1f}M  energy ${m['energy']/1e6:,.1f}M  "
                  f"expedite ${m['expedite_extra']/1e6:,.2f}M  options ${m['option_fees']/1e6:,.2f}M  "
                  f"penalty ${m['penalty']/1e6:,.2f}M  SLA {m['sla']:.2%}  idle {m['idle_rate']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
