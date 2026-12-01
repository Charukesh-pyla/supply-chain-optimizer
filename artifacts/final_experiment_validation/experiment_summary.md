# Final Validation: LP vs NCO Pareto Trade-off

Validation of the completed experiment in
`experiments/nco_pareto_analysis/`. This validation is read-only: it did not
run LP or NCO optimization, did not change the production code, and did not
modify any earlier experiment output. All files in this folder are new.

## 1. Scope and restrictions

- Source experiment: `experiments/nco_pareto_analysis/`.
- Source experiment metadata timestamp:
  2026-12-01T10:33:08.069240+00:00.
- Validation generated: 2026-12-01T11:12:06.390017+00:00.
- New outputs: `artifacts/final_experiment_validation/`.
- Operating cost and the regularized NCO objective are kept separate.
- LP remains the operating-cost optimum of the linear model. NCO is not
  claimed to be superior to LP on operating cost in any scenario.
- No values are imputed or invented. Every number below comes from the
  written CSVs or is recomputed from them.

## 2. Experimental setup

| Item | Value |
|---|---|
| Network | 3 suppliers, 3 warehouses, 4 stores, 8 products |
| Optimization horizon | 8 days |
| Reporting utilization target | 0.45 |
| LP solver | existing HiGHS LP, operating cost only |
| NCO solver | trust-constr on the same sparse constraints |
| NCO warm start | accepted LP solution for the same scenario |
| Solver tolerance | 1e-06 |
| Feasibility tolerance | 1e-06 |
| Maximum iterations | 1000 |
| Lambda grid | 100, 500, 1,000, 2,500, 5,000, 10,000, 25,000, 50,000, 100,000, 250,000, 500,000, 1,000,000 |

The NCO objective is

```text
J = OperatingCost + lambda * mean_t Var_w(utilization[w, t])
```

where `OperatingCost` is procurement + inbound transport + outbound transport
+ holding + shortage, and `utilization[w, t]` is warehouse inventory divided
by warehouse capacity. The column
`regularized_objective_cost_plus_lambda_variance` is `J`; it is not the
operating cost. The column `regularization_penalty` is
`lambda * mean_cross_warehouse_variance`.

## 3. Demand scenarios

| Scenario | Total demand | Fingerprint | LP operating cost | LP variance | LP utilization MAE |
|---|---|---|---|---|---|
| low | 1,916.0088 | `c7c25fb77e2917f2...` | 833.0009 | 1.390680e-03 | 0.129450 |
| expected | 3,617.6155 | `3233d6ee075522b7...` | 2,240.1238 | 1.984803e-04 | 0.244064 |
| high | 6,088.0585 | `7758e886a43f6e12...` | 14,865.5699 | 2.443097e-03 | 0.296589 |

## 4. Validation method

Every run was checked against seven constraint groups: inventory balance,
demand balance, warehouse capacity, supplier capacity, non-negativity,
procurement horizon, and finite variables, plus solver convergence. The
feasibility tolerance is `1e-06`.

Percent changes were recomputed from unrounded values:

```text
Cost increase (%) = (NCO operating cost - LP operating cost) / LP operating cost * 100
Variance reduction (%) = (LP variance - NCO variance) / LP variance * 100
```

The exported `cost_increase_pct` and `variance_reduction_pct` columns are copied
unchanged from the plot-input columns `operating_cost_increase_pct` and
`variance_reduction_pct` in `valid_results.csv`. The columns
`cost_increase_pct_recomputed` and `variance_reduction_pct_recomputed` are the
independent audit calculations from unrounded cost and variance. The
recomputation agrees with the exported plot-input columns for all 39 runs;
maximum absolute differences were `0.000e+00` percentage points for
cost and `0.000e+00` percentage points for variance. CSV exports use
shortest round-trip decimal strings, so the stored doubles recover exactly
with a round-trip parser.

Pareto flags were independently recomputed from the feasible rows with an
explicit pairwise dominance test. Counts: **29** combined
LP+NCO Pareto points and **26** NCO-only Pareto points. There were
no discrepancies with the stored flags.

## 5. Feasibility validation

- Raw runs: **39**
- Feasible runs: **39**
- Invalid runs: **0**
- Accepted LP runs: **3**
- Accepted NCO runs: **36**
- Maximum equality violation: `1.972e-11`
- Maximum inequality violation: `2.842e-14`
- Most negative decision variable: `-6.299e-08` (allowed only within the
  `-1e-06` tolerance)
- Maximum procurement beyond horizon: `0.000e+00`
- Maximum shortage: `1.190e-04`
- Minimum fulfilment rate: `99.999996717%`

`feasibility_validation.csv` exposes every group as a boolean `check_*`
column, including `check_convergence`; all 39 rows have `check_* = True`.

All 39 rows are marked VALID in `feasibility_validation.csv`.
No invalid solution entered any selection or comparison. All 12 selection
rows (11 distinct scenario-run configurations, because expected-demand A and
E coincide) are feasible.

## 6. LP vs NCO comparison

Representative solutions per scenario:

| Scenario | Role | Lambda | Operating cost | Cost increase | Variance | Variance reduction | Regularized objective | Feasible |
|---|---|---|---|---|---|---|---|---|
| low | LP baseline | 0 (LP) | 833.0009 | +0.000000% | 1.390680e-03 | +0.000000% | 833.0009 | yes |
| low | Lowest-cost feasible NCO (A) | 5,000 | 833.0018 | +0.000100% | 1.289602e-03 | +7.2682% | 839.4498 | yes |
| low | Best-balanced feasible NCO (B) | 1,000,000 | 923.0556 | +10.8109% | 5.000223e-06 | +99.6404% | 928.0559 | yes |
| low | Best Pareto trade-off (E, normalized knee) | 50,000 | 859.4566 | +3.1760% | 5.571853e-04 | +59.9343% | 887.3159 | yes |
| expected | LP baseline | 0 (LP) | 2,240.1238 | +0.000000% | 1.984803e-04 | +0.000000% | 2,240.1238 | yes |
| expected | Lowest-cost feasible NCO (A) | 2,500 | 2,240.1241 | +0.000012% | 4.544104e-05 | +77.1055% | 2,240.2377 | yes |
| expected | Best-balanced feasible NCO (B) | 1,000,000 | 2,241.9397 | +0.0811% | 2.888046e-08 | +99.9854% | 2,241.9686 | yes |
| expected | Best Pareto trade-off (E, normalized knee) | 2,500 | 2,240.1241 | +0.000012% | 4.544104e-05 | +77.1055% | 2,240.2377 | yes |
| high | LP baseline | 0 (LP) | 14,865.5699 | +0.000000% | 2.443097e-03 | +0.000000% | 14,865.5699 | yes |
| high | Lowest-cost feasible NCO (A) | 1,000 | 14,865.5713 | +0.000009% | 2.195133e-03 | +10.1496% | 14,867.7664 | yes |
| high | Best-balanced feasible NCO (B) | 1,000,000 | 14,942.5846 | +0.5181% | 2.522377e-06 | +99.8968% | 14,945.1070 | yes |
| high | Best Pareto trade-off (E, normalized knee) | 25,000 | 14,879.3424 | +0.0926% | 8.327667e-04 | +65.9135% | 14,900.1616 | yes |

Selection rules:

- **LP baseline** — the linear cost optimum (`lambda = 0`); variance is not
  penalized.
- **A: lowest-cost feasible NCO** — minimum operating cost among feasible NCO
  runs, ties broken by lower variance, then lower lambda.
- **B: best-balanced feasible NCO** — minimum mean cross-warehouse variance
  among feasible NCO runs, ties broken by lower operating cost, then lower
  lambda.
- **E: best Pareto trade-off** — minimum normalized L1 distance to the utopia
  point on the combined LP+NCO Pareto frontier.

For expected demand, A and E select the same run (lambda = 2,500), so the 12
selection rows correspond to 11 distinct scenario-run configurations. The
following table justifies each choice numerically against the next-best
feasible alternative under the same ordering:

| Scenario | Selection | Metric | Chosen value | Runner-up | Runner-up value | Margin |
|---|---|---|---|---|---|---|
| low | LP | Operating cost | 833.000944 | A: NCO_lambda_5000 | 833.001774 | LP lower by 8.297e-04 |
| low | A | Operating cost | 833.001774 | NCO_lambda_10000 | 833.001805 | A lower by 3.170e-05 |
| low | B | Variance | 5.000223e-06 | NCO_lambda_500000 | 1.555395e-05 | B lower by 1.055373e-05 |
| low | E | Normalized L1 | 0.692268 | NCO_lambda_100000 | 0.705123 | E lower by 0.012855 |
| expected | LP | Operating cost | 2,240.123822 | A: NCO_lambda_2500 | 2,240.124080 | LP lower by 2.581e-04 |
| expected | A | Operating cost | 2,240.124080 | NCO_lambda_1000 | 2,240.124081 | A lower by 3.226e-07 |
| expected | B | Variance | 2.888046e-08 | NCO_lambda_500000 | 1.155138e-07 | B lower by 8.663336e-08 |
| expected | E | Normalized L1 | 0.228975 | NCO_lambda_10000 | 0.229544 | E lower by 0.000569 |
| high | LP | Operating cost | 14,865.569883 | A: NCO_lambda_1000 | 14,865.571274 | LP lower by 0.001392 |
| high | A | Operating cost | 14,865.571274 | NCO_lambda_100 | 14,865.571275 | A lower by 1.001e-06 |
| high | B | Variance | 2.522377e-06 | NCO_lambda_500000 | 8.096209e-06 | B lower by 5.573831e-06 |
| high | E | Normalized L1 | 0.519014 | NCO_lambda_50000 | 0.545949 | E lower by 0.026935 |

For LP the runner-up is the lowest-cost NCO, shown to quantify the
operating-cost gap. For A, B, and E the runner-up is the next-best feasible run
under that rule. "Lower by" means the selected run has the smaller value and
therefore wins the rule. For B the metric is variance; for E it is the
normalized L1 score, where lower is better.

The NCO rows all have a positive operating-cost increase relative to LP. That
is expected: the LP minimizes operating cost, while NCO adds a variance penalty.

## 7. Pareto trade-off findings

| Scenario | Combined Pareto points | NCO-only Pareto points | Maximum variance reduction | Lambda at maximum | Cost increase there |
|---|---|---|---|---|---|
| low | 9 | 8 | +99.6404% | 1,000,000 | +10.8109% |
| expected | 9 | 8 | +99.9854% | 1,000,000 | +0.0811% |
| high | 11 | 10 | +99.8968% | 1,000,000 | +0.5181% |

### Cost required to reach a balance target

For each target, the table gives the cheapest feasible NCO run that reaches at
least that variance reduction.

| Scenario | Target reduction | Achieved | Cheapest lambda | Operating cost increase | Actual reduction |
|---|---|---|---|---|---|
| low | 5% | yes | 5,000 | +0.000100% | 7.27% |
| low | 10% | yes | 50,000 | +3.1760% | 59.93% |
| low | 25% | yes | 50,000 | +3.1760% | 59.93% |
| low | 50% | yes | 50,000 | +3.1760% | 59.93% |
| low | 75% | yes | 100,000 | +6.1435% | 86.00% |
| low | 90% | yes | 250,000 | +8.8296% | 96.90% |
| low | 95% | yes | 250,000 | +8.8296% | 96.90% |
| expected | 5% | yes | 2,500 | +0.000012% | 77.11% |
| expected | 10% | yes | 2,500 | +0.000012% | 77.11% |
| expected | 25% | yes | 2,500 | +0.000012% | 77.11% |
| expected | 50% | yes | 2,500 | +0.000012% | 77.11% |
| expected | 75% | yes | 2,500 | +0.000012% | 77.11% |
| expected | 90% | yes | 50,000 | +0.0455% | 96.42% |
| expected | 95% | yes | 50,000 | +0.0455% | 96.42% |
| high | 5% | yes | 1,000 | +0.000009% | 10.15% |
| high | 10% | yes | 1,000 | +0.000009% | 10.15% |
| high | 25% | yes | 10,000 | +0.0317% | 44.53% |
| high | 50% | yes | 25,000 | +0.0926% | 65.91% |
| high | 75% | yes | 50,000 | +0.1828% | 80.60% |
| high | 90% | yes | 100,000 | +0.3315% | 94.02% |
| high | 95% | yes | 250,000 | +0.4479% | 98.85% |

Numerical observations:

1. NCO reduces cross-warehouse variance in every tested scenario, but the
   operating-cost price is not uniform. Expected demand reaches a large
   reduction at effectively zero added cost; high demand reaches a moderate
   reduction cheaply; low demand requires a multi-percent cost increase for a
   large reduction.
2. The largest reductions are above 99% in all scenarios, but they occur at the
   largest weight (`lambda = 1,000,000`) and at clearly positive cost. Variance
   reduction saturates while cost continues to rise, so the largest lambda is
   not automatically the best operating choice.
3. Dominated configurations exist in every scenario. They are retained in
   `pareto_all_results.csv` with `pareto_optimal = False` and excluded from the
   frontier, but they are not used as representatives.
4. A single lambda is Pareto-optimal in all three scenarios above a threshold:
   lambda=10,000, lambda=25,000, lambda=50,000, lambda=100,000, lambda=250,000, lambda=500,000, lambda=1,000,000. However, the
   same lambda produces different cost and balance outcomes in different
   demand regimes. Pareto membership is not a claim that one lambda is equally
   good everywhere.
5. These results do not show NCO beating LP on operating cost. They quantify
   the cost of moving from the LP cost optimum toward better warehouse balance.

## 8. Representative trade-off scores

Criterion E uses the combined Pareto set, normalized separately for cost and
variance:

| Scenario | Knee lambda | Normalized cost | Normalized variance | L1 score | Cost increase | Variance reduction |
|---|---|---|---|---|---|---|
| low | 50,000 | 0.293774 | 0.398494 | 0.692268 | +3.1760% | +59.9343% |
| expected | 2,500 | 0.000142 | 0.228833 | 0.228975 | +0.000012% | +77.1055% |
| high | 25,000 | 0.178830 | 0.340184 | 0.519014 | +0.0926% | +65.9135% |

## 9. Feasibility evidence

`feasibility_validation.csv` contains one row per run with the seven
constraint checks, solver status, violation margins, and a clear
`feasibility_status`. `selected_solutions_comparison.csv` contains only
feasible selections. No row was excluded for infeasibility, because none was
infeasible.

## 10. Visualization review

The 10 original plots were reviewed without modification. Key points:

- Axis labels and percentage units are correct on the aggregate plots.
- The original Pareto plots distinguish LP (star), Pareto-optimal NCO (red),
  and dominated NCO (light blue).
- The original cost-vs-reduction plot connects all NCO points, including
  dominated ones; that can imply interpolation between untested
  configurations. A marker-only replacement is provided.
- The original Pareto x-axis omits an explicit cost unit; the annotated
  review plots label it as model cost units.
- Lambda annotations are present on every point, but they overlap heavily
  (21, 16, and 4 overlapping pairs on the low/expected/high Pareto plots, and
  60 on the cost-vs-reduction plot), so individual labels are not reliably
  readable. The annotated review plots label Pareto and selected points only.
- The new plots mark A, B, and E explicitly and draw no connecting lines.

See `plot_review.md` for the plot-by-plot assessment and
`plot_point_verification.csv` for the exact-match audit
(33/33 series passed).

## 11. Limitations and observations

- One synthetic network, one 8-day horizon, and three deterministic demand
  columns. Conclusions are conditional on this setup.
- NCO is a local trust-constr solve warm-started at the LP optimum; another
  warm start or solver tolerance could change the local solution.
- The lambda grid is finite and selected in-sample. The tables say nothing
  about untested lambdas between grid points.
- Variance measures cross-warehouse utilization balance only. It is not a
  service-level, fairness, risk, or cost-of-capital metric.
- No out-of-sample, rolling-horizon, or stress-test validation was performed.
- No literature review was part of this experiment; no novelty is claimed.
- Operating cost and the regularized objective must not be compared as if
  they were the same quantity, especially across different lambdas.

## 12. Generated files

- `pareto_all_results.csv` — all 39 plotted/labeled runs with scenario,
  lambda, operating cost, utilization variance, both percentage measures,
  solver status, feasibility status, Pareto flags, and plot membership.
- `selected_solutions_comparison.csv` — the 12 representative rows (LP + A/B/E
  per scenario; 11 distinct scenario-run configurations because expected-
  demand A and E coincide), with operating cost, regularized objective, and
  selection metric.
- `feasibility_validation.csv` — all 39 runs with the seven checks and
  violation margins.
- `plot_point_verification.csv` — exact-match audit of every plotted series.
- `plot_review.md` — plot-by-plot visual review.
- `plots/pareto_low_annotated.png`,
  `plots/pareto_expected_annotated.png`,
  `plots/pareto_high_annotated.png` — annotated Pareto plots with A/B/E.
- `plots/cost_vs_balance_scatter.png` — marker-only cost/balance view.
- `build_final_validation.py` — this reproducible validation script.

Running `python artifacts/final_experiment_validation/build_final_validation.py`
recreates every file in this folder from the read-only source CSVs.
