# P-DCG: Predictive Data Center & Supply Chain Governance Framework

Simulation and policy toolkit for governing server capacity planning against long-lead-time
supply chains (12-24 weeks) and non-stationary workloads. Python 3.9+, NumPy only.

Author: Lindsey

## What is modelled

| P-DCG mechanism | Code | Idea |
|---|---|---|
| Forecast-accuracy credit gate | `pdcg/forecast.py::CreditGate` | Tracks each team's realised/submitted ratio and MAPE. Approved demand blends the bias-corrected submission with a statistical forecast by credit, so persistent padding earns no capacity. |
| Two-tier regional hub buffer pooling | `pdcg/policies.py`, `pdcg/simulator.py::_serve` | Tier 1: small regional buffers. Tier 2: a pooled hub buffer per architecture sized by sqrt(sum of variances). Workloads shift over the WAN up to an elasticity bound. |
| Three-tier pre-emptive procurement + PUE | `pdcg/policies.py` | Tier 1 committed orders at full lead time, Tier 2 reserved options exercised at ~40% of the lead time, Tier 3 forecast-triggered expedite. Orders are clipped to each region's power headroom using a planning PUE. |
| Baseline | `BaselinePolicy` | Padded team submissions, 4-week moving average, static 18% safety stock, reactive expedite, no elasticity, no power awareness. |

The world: 5 regions x 4 server architectures, 180,000 initial servers, 104 weekly steps, trend +
seasonality + AR(1) noise + unforeseen demand surges, supply-disruption lead-time multipliers, region
power caps with a utilisation-dependent PUE, retirements, capex / energy / expedite / option-fee /
SLA-penalty cost accounting, and embodied carbon per purchased server. Each Monte Carlo trajectory is
run for both policies on the same scenario, so tests are paired.

## Usage

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v

python -m pdcg run -n 1000            # baseline scenario, paired Monte Carlo
python -m pdcg stress -n 1000         # 50% lead-time extension + 35% demand spike
python -m pdcg ablation -n 200        # remove gate / pooling / tiers one at a time
python -m pdcg trajectory --seed 3    # cost breakdown for one trajectory
python -m pdcg run -n 1000 --json
```

1,000 trajectories take about a minute per scenario on one core.

## Statistics

Per-trajectory TCO is compared with a two-sided Wilcoxon signed-rank test (normal approximation,
`pdcg/stats.py`). The TCO reduction CI is a percentile bootstrap (2,000 resamples) of the mean
paired percentage reduction.

## How to read the results

This is a model, not a measurement. The workload generator is synthetic (it is not fitted to public
cluster traces), and every parameter in `pdcg/config.py` is an assumption. Outputs are computed on
each run, never hard-coded, and depend strongly on assumptions such as team padding (`pad_range`),
the baseline safety stock, initial utilisation, and power headroom. Use the ablation command and
parameter sweeps to see which assumptions drive a result. In particular:

- Under the stress test, check the SLA of both policies. Greater cost efficiency does not imply a
  higher SLA.
- The ablation shows each component's marginal effect, and a component can lower cost or SLA.
- If you cite numbers in a paper, report the seed, the configuration, and the exact outputs, and
  describe them as simulated. To use real traces, replace `make_scenario` in `pdcg/workload.py`.

## Layout

```
pdcg/config.py      assumptions and policy parameters
pdcg/workload.py    scenario generator (demand, disruptions, stress)
pdcg/forecast.py    damped Holt smoother, credit gate
pdcg/policies.py    baseline and P-DCG policies
pdcg/simulator.py   weekly fleet, power, cost, carbon accounting
pdcg/analysis.py    Monte Carlo, bootstrap CI, ablations
pdcg/stats.py       Wilcoxon signed-rank, Mann-Whitney U
tests/              unittest suite
```
