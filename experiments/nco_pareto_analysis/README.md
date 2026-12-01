# NCO Pareto Analysis

Isolated experiment measuring the trade-off between total operating cost and
cross-warehouse inventory utilization balance for the existing supply-chain
model.

This directory does not modify the production objective, the production
solver, or any previous experiment. It reuses the existing data preparation,
LP solver, sparse constraints, and validated analytical gradient.

## Research question

For each demand scenario (`low`, `expected`, `high`) and each regularization
weight `lambda`, how much cross-warehouse utilization variance can be removed
for a given percentage increase in operating cost?

The NCO objective is:

```text
OperatingCost + lambda * mean_t Var_w(utilization[w, t])
```

where

```text
OperatingCost = procurement + inbound transport + outbound transport
                + holding + shortage
utilization[w, t] = sum_p inventory[w, p, t] / capacity[w]
```

`Var_w` is the population variance across warehouses on day `t`; `mean_t`
averages over the 8-day horizon. The variance term is reported separately from
operating cost everywhere.

## Experiment design

- Horizon: 8 days.
- Demand scenarios: `low`, `expected`, `high` from the existing
  `prepare_optimization_data` function.
- LP baseline: existing HiGHS LP, operating cost only.
- NCO: trust-constr on the existing sparse constraint system.
- Warm start: the accepted LP solution for the same scenario.
- Lambda grid:

  `100`, `500`, `1,000`, `2,500`, `5,000`, `10,000`, `25,000`, `50,000`,
  `100,000`, `250,000`, `500,000`, `1,000,000`.

- Solver tolerance: `1e-6`; maximum iterations: `1,000`.
- Every solution must pass independent checks for inventory balance, demand
  balance, warehouse capacity, supplier capacity, non-negativity, procurement
  horizon, finite values, and solver convergence. Feasibility tolerance is
  `1e-6`.
- The analytical gradient is checked against central finite differences before
  the main experiment.
- Rejected solutions are stored separately and never enter the Pareto
  frontier, plots, or recommendations.

## Run

From the project root:

```powershell
.\.venv\Scripts\python.exe experiments\nco_pareto_analysis\run_pareto_experiment.py
```

No arguments are required. The run writes all outputs under
`experiments/nco_pareto_analysis/results/`.

To audit the written results without re-running any optimization:

```powershell
.\.venv\Scripts\python.exe experiments\nco_pareto_analysis\verify_results.py
```

The audit recomputes feasibility margins, cost components, variance from the
daily utilization file, the percentage formulas and Pareto dominance directly
from the output CSVs.

## Outputs

### Raw data

- `results/raw_results/raw_results.csv` — every LP/NCO run, including rejected
  and failed runs.
- `results/raw_results/valid_results.csv` — accepted runs only; this is the
  source for all Pareto calculations and plots.
- `results/raw_results/rejected_runs.csv` — rejected/failed runs with reasons.
- `results/raw_results/warehouse_utilization_daily.csv` — per-warehouse,
  per-day utilization for every accepted run.

### Tables

- `results/tables/scenario_summary.csv`
- `results/tables/pareto_optimal.csv`
- `results/tables/best_configurations.csv`
- `results/tables/lambda_sensitivity.csv` — per-scenario lambda response with
  cost, variance, runtime and Pareto flags.
- `results/tables/lambda_aggregate.csv` — mean and worst-case performance of
  each lambda across the three scenarios.
- `results/tables/cost_for_balance_targets.csv`
- `results/tables/warehouse_utilization.csv`
- `results/tables/gradient_checks.csv`

### Plots

- `results/plots/pareto_low.png`
- `results/plots/pareto_expected.png`
- `results/plots/pareto_high.png`
- `results/plots/pareto_combined.png`
- `results/plots/cost_increase_vs_variance_reduction.png`
- `results/plots/lambda_vs_variance_reduction.png`
- `results/plots/lambda_vs_cost_increase.png`
- `results/plots/utilization_comparison.png`
- `results/plots/scenario_variance_reduction.png`
- `results/plots/cost_components.png`

### Report, metadata, logs

- `results/reports/pareto_report.md` — full research report and findings.
- `results/metadata.json` — input fingerprints, gradient checks, counts,
  selection criteria, Pareto verification.
- `results/logs/*.log` — LP/NCO solver logs, gradient logs, Pareto
  verification log.

## Selection criteria

For each scenario:

- **A** — minimum additional operating cost.
- **B** — maximum warehouse variance reduction.
- **C** — best variance reduction under an operating-cost increase of at most
  `0.1%`.
- **D** — best variance reduction under an operating-cost increase of at most
  `0.5%`.
- **E** — normalized knee point of the combined LP+NCO Pareto frontier,
  minimizing the L1 distance to the utopia point.

Ties are resolved deterministically: lower cost first for cost-oriented
criteria, higher variance reduction first for balance-oriented criteria.

## Interpretation rules

- Operating cost and the regularization penalty are always separate columns.
- A positive variance-reduction percentage means warehouse balance improved.
- NCO is not claimed to be superior to LP in operating cost. LP remains the
  operating-cost optimum for the same linear cost model.
- The combined Pareto plot uses operating-cost increase and variance reduction
  rather than raw costs, because raw costs are not comparable across demand
  scenarios.
- No literature review was performed here; novelty is not claimed.
