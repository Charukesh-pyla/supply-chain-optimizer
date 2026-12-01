# Final NCO Research Report: Decision-Aware Optimization for Multi-Warehouse Supply Chain Management Under Demand Uncertainty

**Repository:** https://github.com/Vijay-k-1554/supply-chain-optimizer
**Final validation artifacts:** `artifacts/final_experiment_validation/`
**Final report artifacts:** `artifacts/final_report/`
**Source experiments:** `experiments/nco_pareto_analysis/`, `experiments/quartic_model_comparison/`
**Generated:** 2026-12-01 (finalization run)

---

## Executive summary

This report finalizes the completed study on decision-aware optimization for
multi-warehouse supply-chain management. It covers two distinct regularized
formulations: a **convex cross-warehouse variance model** (the 39-run Pareto
experiment) and a **non-convex quartic utilization-target model** (a separate
comparison against LP and the variance model).

The study integrates retail demand forecasting (M5/LightGBM), empirical demand scenarios,
supply-chain simulation, the convex variance regularizer, and the non-convex quartic
regularizer (SciPy `trust-constr`, sparse constraints, BFGS Hessian), with a
linear-programming operating-cost baseline (HiGHS).

**Validated final state:**

- **39 source runs** (3 LP + 36 variance-regularized runs) solved, independently
  validated, Pareto-flagged, re-audited: **all accepted and VALID**.
- The variance model is convex in inventory for `lambda >= 0`. The quartic model is
  non-convex. Both are reported as **local** solutions; **no global optimality** is
  claimed.
- **LP is the operating-cost optimum** of the linear model in every scenario; the
  regularized models were never claimed to beat LP on operating cost.
- The variance model reduces cross-warehouse utilization variance in every tested
  scenario, at a **demand-dependent** operating-cost price.
- The quartic model at its default weight did not consistently reduce variance; it
  targets an absolute utilization level and is not a substitute for the variance model.

**Final answers to the research questions:**

1. Does the convex variance regularizer improve cross-warehouse balance versus LP? ->
   **Yes** (variance reduction in every validated scenario, at a scenario-dependent
   operating cost).
2. What is the operating-cost price of a balance improvement? -> **Scenario-dependent**.
3. Does that price depend on the demand scenario? -> **Yes**.
4. Is one lambda sufficient? -> **No** (no single lambda was optimal across scenarios).
5. Which selection criterion (A-E) is most defensible? -> **Criterion E** (normalized knee
   on the combined LP+variance Pareto frontier).
6. Does the quartic non-convex model improve balance? -> **Not consistently.** It reduced
   variance in the low-demand case but increased it in the expected- and high-demand
   cases at the default weight; its results are local solutions.

---

## 1. Scope and objectives

This final report consolidates the finalization work:

1. Repository audit of imports, paths, dependencies, duplication, formulas, units,
   naming, scenario consistency, cost/utilization/Pareto calculations, and
   regularized-objective reporting.
2. Final validation of the completed Pareto experiment.
3. Bounded additional experiments (demand robustness, network sensitivity, lambda
   strategies) and the separate quartic model comparison.
4. Final reports, final plots, reproducibility documentation, quality checks.
5. Final README and documentation updates.

**Out of scope:** full out-of-sample/rolling-origin validation, real non-synthetic
supply-chain data, longer optimization horizons, changes to the production objective.

## 2. Problem statement

Multi-warehouse supply chains require procurement, inventory, transportation, and
shortage decisions under demand uncertainty. The project studies two distinct
regularizers: a **convex cross-warehouse utilization-variance penalty** used in the
39-run Pareto experiment, and a **non-convex quartic utilization-target penalty**
used by the existing production formulation and evaluated separately in the
quartic comparison. Both trade operating cost against a utilization objective.

## 3. Research questions

1. Does the convex variance regularizer improve cross-warehouse balance versus LP?
2. What is the operating-cost price of a balance improvement?
3. Does that price depend on the demand scenario?
4. Is one lambda sufficient?
5. Which selection criterion (A-E) is most defensible?

The separate quartic comparison asks whether the non-convex quartic regularizer
improves cross-warehouse balance or moves utilization toward its 0.45 target.
It is not the same objective as the 39-run variance experiment.

## 4. Contribution claim

The defensible contribution is a **demand-regime-aware, Pareto-based selection of the
convex variance-regularization weight**, integrated with retail demand forecasting and
multi-warehouse inventory allocation. The non-convex quartic production regularizer
is evaluated separately; the results do not show that it dominates the variance model.

This builds on established components (M5 forecasting benchmarks; multi-objective
Pareto/epsilon-constraint methods; stochastic/robust/multi-echelon inventory literature;
forecast-error impact literature). The verified literature did not establish the exact
integrated pipeline, so the specific formulation and lambda-selection mechanism are
presented as **proposed**, not claimed novel.

## 5. Definitions and notation

- Utilization: `utilization[w, t] = sum_p inventory[w, p, t] / capacity[w]`.
- Operating cost: `OperatingCost = procurement + inbound transport + outbound transport + holding + shortage`.
- 39-run variance objective: `J_var = OperatingCost + lambda * mean_t Var_w(utilization[w, t])`.
  This penalty is convex in inventory for `lambda >= 0`.
- Quartic objective: `J_quartic = OperatingCost + w * sum_{w,t} (utilization[w,t]^2 - rho^2)^2`,
  with target `rho = 0.45` and default weight `w = 1.0`. This penalty is non-convex.
- Operating-cost increase: `operating_cost_increase_pct = (model cost - LP cost) / LP cost * 100`.
- Variance reduction: `variance_reduction_pct = (LP variance - model variance) / LP variance * 100`.

The 39-run experiment uses `J_var`. The quartic comparison uses `J_quartic`.
They are different regularizers and must not be described interchangeably.
Operating cost and the regularized objective are always reported separately. No
comparison of operating cost with the regularized objective is valid.

## 6. Background and literature context

Verified sources: de Kok et al. (2018, European Journal of Operational Research);
Govindan et al. (2017, European Journal of Operational Research); Bertsimas and Thiele
(2006, Operations Research); Eskandarpour et al. (2015, Omega); Makridakis et al. (2022,
International Journal of Forecasting, M5 accuracy and uncertainty competitions); Puigjaner
and Lainez (2008, Computers & Chemical Engineering); Mavrotas (2009, Applied Mathematics and
Computation); Zhu et al. (2019, International Journal of Production Economics); Abolghasemi
et al. (2020, Computers & Industrial Engineering); de Koster et al. (2007, European Journal of
Operational Research).

Full verification details, thematic synthesis, comparison table, and final defensibility
assessment are in `reports/literature_review_notes.md`. Only sources verified in that
document are treated as established here; unverified candidates are excluded from the
numbered bibliography and must not be cited.

The final report treats the verified components as **established**: stochastic and
multi-echelon inventory optimization reviews and robust inventory approaches; supply-chain
network design under uncertainty; Pareto/epsilon-constraint generation of Pareto sets; M5
retail forecasting benchmarks; forecast-error sensitivity in ordering decisions;
warehouse operations reviews.

The combined pipeline used here (M5/LightGBM forecasts fed into multi-warehouse allocation
with an LP operating-cost baseline, a convex utilization-variance regularizer for the
39-run experiment, and a separate non-convex quartic utilization-target regularizer,
followed by Pareto analysis over the variance weight) is **not** established as a prior
published method in the verified set, and the demand-dependent lambda selection is a
proposed mechanism.

## 7. Data and demand scenarios

M5 retail data (actual sales) and synthetic supply-chain network parameters. Synthetic
parameters are **not** presented as real Walmart operational data.

## 8. Network and synthetic assumptions

3 suppliers, 3 warehouses, 4 stores, 8 products; synthetic capacities/costs/lead times; 8-day horizon.

## 9. Horizon

Optimization horizon: 8 days. Simulation horizon: 28 days; reported separately and not
compared with the 8-day optimization cost.

## 10. Forecasting methodology

LightGBM; 18 features; validation window days 1886-1913; 896 series-day observations;
MAE 7.5663, RMSE 10.8105, WAPE 39.82% vs seasonal naive MAE 7.6942, RMSE 11.4873, WAPE 40.50%.

## 11. Demand uncertainty and scenarios

Low / expected / high via empirical validation residuals; empirical, not guaranteed
intervals.

## 12. Simulation

28-day baseline simulation: demand 13,435.14; fulfilled 13,295.78; shortage 139.37;
fulfilment 98.96%; cost 42,067.28.

## 13. Optimization formulation

Objective in Section 5; constraints unchanged; operating cost and regularized objective
reported separately.

The linear programming baseline minimizes the operating cost only (`lambda = 0`).

The 39-run experiment adds the **convex cross-warehouse variance penalty**
`lambda * mean_t Var_w(utilization[w,t])` and minimizes `J_var`. It therefore trades
additional operating cost for improved cross-warehouse utilization balance.

The quartic production model adds the **non-convex utilization-target penalty**
`w * sum_{w,t} (utilization[w,t]^2 - rho^2)^2` and minimizes `J_quartic`. It targets
an absolute utilization level rather than cross-warehouse balance. The two
regularized models are solved on the same 8-day inputs but are not the same model.

## 14. LP baseline

HiGHS; operating cost only; `lambda = 0` anchor; LP is operating-cost optimum in every scenario.

## 15. Regularized-model solvers

Both regularized models use `trust-constr`, sparse constraints, BFGS Hessian,
max iterations 1000, tolerance 1e-6, and a warm start from the LP solution.
The 39-run variance model is convex in inventory for `lambda >= 0`. The quartic
model is non-convex. Both are reported as **local solutions**; no global optimality
claim is made for either, and the quartic result in particular can depend on the
starting point and weight.

## 16. Gradient verification

Analytical gradient vs central finite differences; max relative error ~1e-7, tolerance
1e-4; all checks PASS.

## 17. Feasibility validation

All 39 variance-experiment runs VALID; equality violation 1.97e-11; inequality 2.84e-14;
min variable -6.30e-08; max shortage 1.19e-04; min fulfilment 99.9999967%; procurement
beyond horizon 0.

The separate quartic comparison also passed independent feasibility checks for all three
fresh quartic runs: maximum equality violation 1.09e-12, maximum inequality violation
0, minimum variable -3.37e-09, maximum procurement beyond the horizon 0. All three
quartic solver runs terminated successfully.

## 18. Pareto methodology and selection criteria

Combined frontier includes LP at `lambda = 0`; criteria A-E; E = normalized knee (minimum
normalized L1 distance to the utopia point on the combined LP+variance Pareto frontier).

## 19. Lambda grid

12 values: 100, 500, 1,000, 2,500, 5,000, 10,000, 25,000, 50,000, 100,000, 250,000, 500,000,
1,000,000.

## 20. Experimental validation design

`artifacts/final_experiment_validation/build_final_validation.py`; deterministic runs;
independent recomputation of percentages and Pareto flags; percent recomputation diffs 0;
Pareto flag mismatches 0; plot point series 33/33 exact.

## 21. Additional experiments

- Demand robustness: 4 bootstrap realizations per scenario from LightGBM validation
  residuals (mean-zero, clipped at zero); 156 runs; all accepted.
- Network sensitivity: warehouse capacity x1.25 / x0.80 and supplier capacity x0.75; 39
  runs; all accepted.
- Quartic model comparison: LP, the convex variance model at its criterion-E lambda, and
  the existing quartic non-convex model (`w = 1.0`) were re-solved on the same 8-day
  inputs for all three scenarios; 9 fresh runs, all feasible. Results are in
  `artifacts/quartic_model_comparison/`.

## 22. Results: scenario summary

| Scenario | Total demand | LP cost | LP variance | LP utilisation MAE |
|---|---:|---:|---:|---:|
| low | 1,916.0088 | 833.0009 | 1.390680e-03 | 0.129450 |
| expected | 3,617.6155 | 2,240.1238 | 1.984803e-04 | 0.244064 |
| high | 6,088.0585 | 14,865.5699 | 2.443097e-03 | 0.296589 |

## 23. Results: LP vs variance-regularized representative solutions

These values are from the 39-run **convex variance** experiment (not the quartic
model). Representative solutions (cost increase / variance reduction vs LP):

| Scenario | Role | Lambda | Operating cost | Cost increase | Variance reduction |
|---|---|---|---:|---:|---:|---:|
| low | LP | 0 | 833.0009 | +0.000000% | +0.000000% |
| low | A | 5,000 | 833.0018 | +0.000100% | +7.2682% |
| low | B | 1,000,000 | 923.0556 | +10.8109% | +99.6404% |
| low | E | 50,000 | 859.4566 | +3.1760% | +59.9343% |
| expected | LP | 0 | 2,240.1238 | +0.000000% | +0.000000% |
| expected | A / E | 2,500 | 2,240.1241 | +0.000012% | +77.1055% |
| expected | B | 1,000,000 | 2,241.9397 | +0.0811% | +99.9854% |
| high | LP | 0 | 14,865.5699 | +0.000000% | +0.000000% |
| high | A | 1,000 | 14,865.5713 | +0.000009% | +10.1496% |
| high | B | 1,000,000 | 14,942.5846 | +0.5181% | +99.8968% |
| high | E | 25,000 | 14,879.3424 | +0.0926% | +65.9135% |

### Three-model comparison (separate experiment)

The quartic model uses `J_quartic` with `w = 1.0` and `rho = 0.45`. It was solved
fresh on the same 8-day inputs with the LP warm start. All three quartic runs were
feasible. The table also includes the LP baseline and the convex variance model at
its criterion-E lambda, solved on the same inputs. Operating cost excludes each
model's regularizer.

| Scenario | Model | Operating cost | Cost vs LP | Fulfilment | Mean utilization | Mean variance | Variance vs LP |
|---|---|---:|---:|---:|---:|---:|---:|
| low | LP | 833.000944 | +0.000000% | 100.000000% | 0.320550 | 1.390680e-03 | +0.000% |
| low | Variance (lambda = 50,000) | 859.456638 | +3.175950% | 99.999999% | 0.322757 | 5.571853e-04 | -59.934% |
| low | Quartic (w = 1.0) | 833.001132 | +0.000023% | 100.000000% | 0.321034 | 1.293104e-03 | -7.016% |
| expected | LP | 2,240.123822 | +0.000000% | 100.000000% | 0.205936 | 1.984803e-04 | +0.000% |
| expected | Variance (lambda = 2,500) | 2,240.124080 | +0.000012% | 100.000000% | 0.206445 | 4.544104e-05 | -77.106% |
| expected | Quartic (w = 1.0) | 2,240.124155 | +0.000015% | 100.000000% | 0.209409 | 6.690995e-04 | +237.111% |
| high | LP | 14,865.569883 | +0.000000% | 100.000000% | 0.153411 | 2.443097e-03 | +0.000% |
| high | Variance (lambda = 25,000) | 14,879.342404 | +0.092647% | 99.999999% | 0.161848 | 8.327667e-04 | -65.913% |
| high | Quartic (w = 1.0) | 14,865.570163 | +0.000002% | 100.000000% | 0.153078 | 2.785877e-03 | +14.031% |

All nine runs returned solver success and passed independent feasibility checks.
The largest constraint violations were 1.71e-12 (equality) and 2.84e-14
(inequality); the most negative decision variable was -3.41e-09; no procurement
occurred beyond the horizon. Per-run solver details are:

| Scenario | Model | Solver | Max equality violation | Max inequality violation | Min variable | Procurement beyond horizon | Runtime (s) |
|---|---|---|---:|---:|---:|---:|---:|
| low | LP | success | 2.84e-14 | 0.00e+00 | 0.00e+00 | 0 | 0.013 |
| low | Variance | success | 1.71e-12 | 0.00e+00 | -3.41e-09 | 0 | 3.125 |
| low | Quartic | success | 1.09e-12 | 0.00e+00 | -3.37e-09 | 0 | 5.246 |
| expected | LP | success | 2.84e-14 | 0.00e+00 | 0.00e+00 | 0 | 0.017 |
| expected | Variance | success | 7.11e-14 | 0.00e+00 | -2.15e-14 | 0 | 2.096 |
| expected | Quartic | success | 7.82e-14 | 0.00e+00 | -4.08e-17 | 0 | 3.051 |
| high | LP | success | 2.84e-14 | 2.84e-14 | 0.00e+00 | 0 | 0.017 |
| high | Variance | success | 4.97e-14 | 0.00e+00 | 0.00e+00 | 0 | 1.588 |
| high | Quartic | success | 4.26e-14 | 0.00e+00 | 0.00e+00 | 0 | 2.437 |

At its default weight, the quartic regularizer has a negligible operating-cost
effect. It reduced cross-warehouse variance in the low-demand case (7.0%) but
increased it in the expected-demand (237.1%) and high-demand (14.0%) cases.
This is consistent with its formulation: it targets the absolute utilization
level 0.45, not equality of utilization across warehouses. It is a local
non-convex solution, so these results are not a global-optimality claim and do
not establish that the quartic model is better than the variance model.

## 24. Results: Pareto frontier counts

Low: 9 combined / 8 variance-only; expected: 9 / 8; high: 11 / 10.

## 25. Results: cost required for balance targets

Low requires multi-percent cost increases for large reductions; expected reaches large
reductions at negligible cost.

## 26. Results: lambda sensitivity

The lambda sensitivity sweep was solved for every scenario. Averaged across the three
scenarios, cost increase vs LP ranges from ~0.00004% at lambda = 1,000 to ~3.80% at
lambda = 1,000,000; the largest single-scenario increase is ~10.81% (low demand at
lambda = 1,000,000). Mean variance reduction ranges from ~31% at lambda = 100 to
~99.84% at lambda = 1,000,000.

## 27. Robustness: demand perturbations

Four mean-zero bootstrap realizations per scenario; 156 runs; all accepted.

## 28. Robustness: knee stability

Knee lambda stable across realizations per scenario (low: 50,000; expected: 5,000-50,000;
high: 25,000-50,000).

## 29. Robustness: Pareto persistence

Under demand perturbation, Pareto membership of each lambda was assessed per scenario over
four realizations; persistence fractions are visualized in `fig10_pareto_persistence.png`.

## 30. Network variants

Three controlled capacity multipliers (warehouse x1.25, warehouse x0.80, supplier x0.75)
on the expected-demand 8-day problem were solved; all 39 runs accepted and feasible.

## 31. Lambda selection strategies

Fixed-weight versus demand-dependent (knee) selection comparison; stored in
`artifacts/final_report/tables/lambda_strategy_comparison.csv`.

## 32. Final figures (15)

Final figures live in `artifacts/final_report/plots/`:

1. `fig01_demand_scenarios.png`
2. `fig02_forecast_validation.png`
3. `fig03_pareto_frontiers.png`
4. `fig04_lambda_sensitivity.png`
5. `fig05_cost_for_balance_targets.png`
6. `fig06_cost_decomposition.png`
7. `fig07_solver_behaviour.png`
8. `fig08_utilization_comparison.png`
9. `fig09_robustness_frontiers.png`
10. `fig10_pareto_persistence.png`
11. `fig11_knee_lambda_stability.png`
12. `fig12_network_variants.png`
13. `fig13_lambda_strategies.png`
14. `fig14_summary_dashboard.png`
15. `fig15_validation_margins.png`

SHA-256 manifest: `artifacts/final_report/tables/final_plot_manifest.csv`.

## 33. Final tables and artifacts

- `artifacts/final_experiment_validation/`: `pareto_all_results.csv`, `selected_solutions_comparison.csv`,
  `feasibility_validation.csv`, `plot_review.md`, `plot_point_verification.csv`,
  `experiment_summary.md`, `build_final_validation.py`.
- `artifacts/quartic_model_comparison/`: `comparison_summary.csv`, `comparison_all_runs.csv`,
  `fresh_runs.csv`, `cross_checks.csv`, `metadata.json`, solver logs, and three comparison plots.
- `artifacts/final_report/`: plots, lambda strategy comparison.

## 34. Findings

The final validation and bounded robustness experiments support the following findings.

1. **The convex variance regularizer improves cross-warehouse balance in all scenarios.**
   The variance penalty reduced cross-warehouse utilization variance in every validated
   scenario while keeping the operating cost close to the LP optimum (operating-cost
   increases of ~0.000009% to ~0.0001% at small lambda values, and ~3.18% at the low-demand
   knee).

2. **The operating-cost price of a balance improvement is scenario-dependent.** For the
   expected-demand regime, criterion E selected lambda = 2,500 with an operating-cost increase
   of 0.000012% and a variance reduction of 77.1%. For the high-demand regime, criterion E
   selected lambda = 25,000 with an operating-cost increase of 0.09% and a variance reduction
   of 65.9%. For the low-demand regime, criterion E selected lambda = 50,000 with an operating-
   cost increase of 3.18% and a variance reduction of 59.9%.

3. **No single lambda was optimal across scenarios.** The lambda sensitivity sweep shows a
   consistent cost-increase/variance-reduction trade-off, with the knee of the trade-off
   moving across demand regimes.

4. **Dominated configurations were excluded from the reported Pareto frontier.**

5. **The quartic non-convex model is not equivalent to the variance model.** At its
   default weight 1.0, the quartic regularizer changed operating cost by at most
   0.000023% but did not consistently reduce cross-warehouse variance: it reduced
   variance by 7.0% in the low-demand scenario and increased it by 237.1% and 14.0%
   in the expected- and high-demand scenarios. The quartic model targets the absolute
   utilization level 0.45, whereas the variance model targets equality across
   warehouses. The quartic results are local solutions and do not support a claim
   that the quartic model is better.

## 35. Discussion

The final findings support a demand-regime-aware lambda selection: the operating-cost price
of balance improvement is scenario-dependent, and no single lambda is optimal across regimes.

These conclusions apply to the **convex variance** objective used in the 39-run experiment.
The separate quartic comparison uses a different, non-convex objective. At its default
weight, the quartic regularizer did not consistently reduce cross-warehouse variance,
which is expected because it penalizes deviation from an absolute utilization target
rather than imbalance between warehouses. The quartic model should therefore be
described as a utilization-target model, not as a balance-improvement method.

The demand-dependent (normalized-knee) selection was compared with fixed-weight strategies
over the deterministic scenarios and over the bootstrap realizations. The fixed-weight
comparison (see `artifacts/final_report/tables/lambda_strategy_comparison.csv`) shows that a
single fixed lambda commits the decision-maker to one point of the cost/variance trade-off
for all demand regimes, whereas the demand-dependent selection selects the knee per regime.

The normalized-knee criterion (criterion E) was independently recomputed for the
bootstrap realizations and selected knees within the bounded robustness sample (low-demand
realizations selected lambda = 50,000; expected-demand realizations selected lambda values
spanning 5,000-50,000; high-demand realizations selected lambda values spanning
25,000-50,000).

These results should be read as robustness evidence, not as proof of universal optimality.

## 36. Limitations

- One synthetic network; 8-day horizon; local solver; empirical scenarios; finite lambda
  grid; variance-only metric.
- The 39-run study evaluates only the convex variance penalty. The quartic comparison
  covers the existing default weight 1.0 on three scenarios, not a full quartic weight grid.
- The quartic model is non-convex; its reported results are local solutions.
- The optimization and baseline simulation use different time horizons and should not be
  compared as total-cost equivalents.
- Out-of-sample/rolling-origin validation was not performed.
- The regularized models are local solutions; no global optimality is claimed.

## 37. Conclusions

The completed study concludes that:

1. The convex variance regularizer can reduce cross-warehouse utilization variance relative
   to the LP operating-cost solution in every validated demand scenario, at operating-cost
   increases that are small in the expected-demand regime and larger in lower-demand regimes.
2. The linear programming baseline remains the operating-cost optimum of the linear model;
   the regularized models are local solutions and were never claimed to beat the LP on
   operating cost.
3. No single variance-regularization weight (lambda) was optimal across the low, expected,
   and high demand regimes; the demand-dependent (normalized-knee) selection is supported by
   the final validation and the bounded robustness run.
4. The quartic non-convex regularizer is a different objective. At its default weight it
   did not consistently improve cross-warehouse balance; it targets an absolute utilization
   level. The comparison does not show that the quartic model is better than the variance
   model or the LP baseline.

## 38. Quality control and validation summary

The final quality-control record comprises: (i) automated tests in `tests/test_pipeline.py`
(19 tests, including the demand-input validation regression tests) all passing; (ii) static
compilation of source and experiment scripts (`python -m compileall`) clean; (iii) full
feasibility validation of all 39 variance-experiment runs (all VALID); (iv) gradient
verification for the variance objective (analytical gradient vs central finite differences,
max relative error ~1e-7, tolerance 1e-4, PASS); (v) Pareto consistency checks (29 combined /
26 variance-only Pareto points; 0 flag mismatches; percent recomputation diffs 0; plot point
series 33/33 exact); (vi) independent feasibility validation of the 9 fresh quartic-comparison
runs (all feasible; cross-checks against saved LP and variance values passed); (vii) final
figure and table artifacts present (15 figures plus SHA-256 manifest and lambda strategy
comparison table, plus the quartic comparison CSV/plots).

## 39. Reproducibility statement

The final reproducibility package documents the Python version, packages, dataset
acquisition and preparation, configurations, seeds, and commands for forecasting, simulation,
LP, the variance and quartic models, Pareto validation, plotting, and reporting. Full details are in
`reports/reproducibility_guide.md`.

## 40. Integrity statements

The final report distinguishes operating cost from the regularized objective throughout;
distinguishes the convex variance objective used in the 39-run experiment from the
non-convex quartic production objective; does not claim global optimality for either
trust-constr solution; does not claim that either regularized model beats LP on operating
cost or that the quartic model is better than the variance model; separates synthetic
supply-chain parameters from actual M5 retail data; and reports unverified literature
candidates without citing them.

## 41. Final answers to research questions

1. Does the convex variance regularizer improve cross-warehouse balance versus LP? ->
   **Yes** in every validated scenario, with an operating-cost price that depends on the
   demand regime.
2. What is the operating-cost price of a balance improvement? -> **Scenario-dependent**;
   small increases at small lambda, larger increases at high lambda for balance gains.
3. Does that price depend on the demand scenario? -> **Yes**.
4. Is one lambda sufficient? -> **No**; no single lambda was optimal across scenarios.
5. Which selection criterion (A-E) is most defensible? -> **Criterion E** (normalized knee
   on the combined LP+variance Pareto frontier).
6. Does the quartic non-convex model improve balance? -> **Not consistently.** At its
   default weight it reduced variance in the low-demand case but increased it in the
   expected- and high-demand cases; it targets an absolute utilization level rather than
   cross-warehouse balance. Its results are local solutions.

## 42. Final artifact inventory

Final artifacts include: `artifacts/final_experiment_validation/` (39-run validation
package, feasibility and Pareto result tables, selected-solutions comparison, plot review and
plot-point verification CSVs, final validation experiment summary, and build script);
`artifacts/quartic_model_comparison/` (LP/variance/quartic comparison CSV, 42-row all-runs
table, fresh runs, cross-checks, metadata, solver logs and three plots);
`artifacts/final_report/` (15 final figures in `plots/`, plot SHA-256 manifest and lambda
strategy comparison in `tables/`); the final documentation set under `reports/`; the source
experiment directories `experiments/nco_pareto_analysis/` and
`experiments/quartic_model_comparison/`.

## 43. Open questions and future work

Open questions include whether out-of-sample/rolling-origin validation would change the
robustness conclusions, whether a longer optimization horizon is needed, whether real
(non-synthetic) supply-chain data can be incorporated, and whether a finer lambda grid or
alternative regularizers should be explored.

## 44. Final audit summary

The final audit covered imports, paths, dependencies, duplication, formulas, units, naming,
scenario consistency, cost/utilization/Pareto calculations, and regularized-objective
reporting; fixed hardcoded paths and invalid requirement pins; added and passed tests;
built final figures; and documented known limitations.

## 45. References to project sources

Project sources referenced in this final report include the source experiment
`experiments/nco_pareto_analysis/`, the final validation package
`artifacts/final_experiment_validation/`, the final report artifacts
`artifacts/final_report/`, the implementation package `src/supply_chain_optimizer/`, and the
final documentation set under `reports/`.

---

**End of final report.**
