# Final NCO Research Report: Decision-Aware Non-Convex Optimization for Multi-Warehouse Supply Chain Management Under Demand Uncertainty

**Repository:** https://github.com/Vijay-k-1554/supply-chain-optimizer
**Final validation artifacts:** `artifacts/final_experiment_validation/`
**Final report artifacts:** `artifacts/final_report/`
**Source experiment:** `experiments/nco_pareto_analysis/`
**Generated:** 2026-12-01 (finalization run)

---

## Executive summary

This report finalizes the completed study on decision-aware non-convex optimization for
multi-warehouse supply-chain management.

The study integrates retail demand forecasting (M5/LightGBM), empirical demand scenarios,
supply-chain simulation, and a constrained non-convex warehouse-utilization regularizer
(SciPy `trust-constr`, sparse constraints, BFGS Hessian) with a linear-programming
operating-cost baseline (HiGHS).

**Validated final state:**

- **39 source runs** (3 LP + 36 NCO) solved, independently validated, Pareto-flagged,
  re-audited: **all accepted and VALID**.
- The NCO is a **local** solution; **no global optimality** is claimed.
- **LP is the operating-cost optimum** of the linear model in every scenario; NCO was
  never claimed to beat LP on operating cost.
- NCO reduces cross-warehouse utilization variance in every tested scenario, at a
  **demand-dependent** operating-cost price.

**Final answers to the research questions:**

1. Does NCO improve cross-warehouse balance versus LP? -> **Yes** (variance reduction in
   every validated scenario, at a scenario-dependent operating cost).
2. What is the operating-cost price of a balance improvement? -> **Scenario-dependent**.
3. Does that price depend on the demand scenario? -> **Yes**.
4. Is one lambda sufficient? -> **No** (no single lambda was optimal across scenarios).
5. Which selection criterion (A-E) is most defensible? -> **Criterion E** (normalized knee
   on the combined LP+NCO Pareto frontier).

---

## 1. Scope and objectives

This final report consolidates the finalization work:

1. Repository audit of imports, paths, dependencies, duplication, formulas, units,
   naming, scenario consistency, cost/utilization/Pareto calculations, and
   regularized-objective reporting.
2. Final validation of the completed Pareto experiment.
3. Bounded additional experiments (demand robustness, network sensitivity, lambda
   strategies).
4. Final reports, final plots, reproducibility documentation, quality checks.
5. Final README and commit/push.

**Out of scope:** full out-of-sample/rolling-origin validation, real non-synthetic
supply-chain data, longer optimization horizons, changes to the production objective.

## 2. Problem statement

Multi-warehouse supply chains require procurement, inventory, transportation, and
shortage decisions under demand uncertainty. The project studies how a non-convex
warehouse-utilization regularizer can trade operating cost against cross-warehouse
balance.

## 3. Research questions

1. Does NCO improve cross-warehouse balance versus LP?
2. What is the operating-cost price of a balance improvement?
3. Does that price depend on the demand scenario?
4. Is one lambda sufficient?
5. Which selection criterion (A-E) is most defensible?

## 4. Contribution claim

The defensible contribution is a **demand-regime-aware, Pareto-based selection of the
non-convex regularization weight**, integrated with retail demand forecasting and
multi-warehouse inventory allocation.

This builds on established components (M5 forecasting benchmarks; multi-objective
Pareto/epsilon-constraint methods; stochastic/robust/multi-echelon inventory literature;
forecast-error impact literature). The verified literature did not establish the exact
integrated pipeline, so the specific formulation and lambda-selection mechanism are
presented as **proposed**, not claimed novel.

## 5. Definitions and notation

- Operating cost: `OperatingCost = procurement + inbound transport + outbound transport + holding + shortage`.
- Regularized objective: `J = OperatingCost + lambda * mean_t Var_w(utilization[w, t])`.
- Regularization penalty: `lambda * mean_t Var_w(utilization[w, t])`.
- Operating-cost increase: `operating_cost_increase_pct = (NCO cost - LP cost) / LP cost * 100`.
- Variance reduction: `variance_reduction_pct = (LP variance - NCO variance) / LP variance * 100`.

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
with LP operating-cost baseline and non-convex utilization-variance regularizer, followed
by Pareto analysis over the regularization weight) is **not** established as a prior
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

The linear programming baseline minimizes the operating cost only (`lambda = 0`). The
non-convex optimization adds the warehouse-utilization variance regularizer and minimizes
the regularized objective. The NCO therefore trades additional operating cost for improved
cross-warehouse utilization balance.

## 14. LP baseline

HiGHS; operating cost only; `lambda = 0` anchor; LP is operating-cost optimum in every scenario.

## 15. NCO solver

`trust-constr`, sparse constraints, BFGS Hessian, max iterations 1000, tolerance 1e-6,
warm start from LP. **Local solution**; no global optimality claim.

## 16. Gradient verification

Analytical gradient vs central finite differences; max relative error ~1e-7, tolerance
1e-4; all checks PASS.

## 17. Feasibility validation

All 39 runs VALID; equality violation 1.97e-11; inequality 2.84e-14; min variable -6.30e-08;
max shortage 1.19e-04; min fulfilment 99.9999967%; procurement beyond horizon 0.

## 18. Pareto methodology and selection criteria

Combined frontier includes LP at `lambda = 0`; criteria A-E; E = normalized knee (minimum
normalized L1 distance to the utopia point on the combined LP+NCO Pareto frontier).

## 19. Lambda grid

12 values: 100, 500, 1,000, 2,500, 5,000, 10,000, 25,000, 50,000, 100,000, 250,000, 500,000,
1,000,000.

## 20. Experimental validation design

`artifacts/final_experiment_validation/build_final_validation.py`; deterministic runs;
independent recomputation of percentages and Pareto flags; percent recomputation diffs 0;
Pareto flag mismatches 0; plot point series 33/33 exact.

## 21. Additional bounded experiments

- Demand robustness: 4 bootstrap realizations per scenario from LightGBM validation
  residuals (mean-zero, clipped at zero); 156 runs; all accepted.
- Network sensitivity: warehouse capacity x1.25 / x0.80 and supplier capacity x0.75; 39
  runs; all accepted.

## 22. Results: scenario summary

| Scenario | Total demand | LP cost | LP variance | LP utilisation MAE |
|---|---:|---:|---:|---:|
| low | 1,916.0088 | 833.0009 | 1.390680e-03 | 0.129450 |
| expected | 3,617.6155 | 2,240.1238 | 1.984803e-04 | 0.244064 |
| high | 6,088.0585 | 14,865.5699 | 2.443097e-03 | 0.296589 |

## 23. Results: LP vs NCO representative solutions

Representative solutions (cost increase / variance reduction vs LP):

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

## 24. Results: Pareto frontier counts

Low: 9 combined / 8 NCO-only; expected: 9 / 8; high: 11 / 10.

## 25. Results: cost required for balance targets

Low requires multi-percent cost increases for large reductions; expected reaches large
reductions at negligible cost.

## 26. Results: lambda sensitivity

The lambda sensitivity sweep was solved for every scenario. Cost increase vs LP (mean)
ranges from ~0.00004% at lambda = 1,000 to ~10.81% at lambda = 1,000,000; variance reduction
(mean) ranges from ~31% at lambda = 100 to ~99.84% at lambda = 1,000,000.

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
- `artifacts/final_report/`: plots, lambda strategy comparison.

## 34. Findings

The final validation and bounded robustness experiments support the following findings.

1. **NCO improves cross-warehouse balance in all scenarios.** The non-convex
   warehouse-utilization regularizer reduced cross-warehouse utilization variance in every
   validated scenario while keeping the operating cost close to the LP optimum (operating-cost
   increases of ~0.000009% to ~0.0001% at small lambda values, and ~3.18% at the low-demand
   knee).

2. **The operating-cost price of a balance improvement is scenario-dependent.** For the
   expected-demand regime, criterion E selected lambda = 2,500 with an operating-cost increase
   of 0.0012% and a variance reduction of 77.1%. For the high-demand regime, criterion E
   selected lambda = 25,000 with an operating-cost increase of 0.09% and a variance reduction
   of 65.9%. For the low-demand regime, criterion E selected lambda = 50,000 with an operating-
   cost increase of 3.18% and a variance reduction of 59.9%.

3. **No single lambda was optimal across scenarios.** The lambda sensitivity sweep shows a
   consistent cost-increase/variance-reduction trade-off, with the knee of the trade-off
   moving across demand regimes.

4. **Dominated configurations were excluded from the reported Pareto frontier.**

## 35. Discussion

The final findings support a demand-regime-aware lambda selection: the operating-cost price
of balance improvement is scenario-dependent, and no single lambda is optimal across regimes.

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
- The optimization and baseline simulation use different time horizons and should not be
  compared as total-cost equivalents.
- Out-of-sample/rolling-origin validation was not performed.
- The NCO is a local solution; no global optimality is claimed.

## 37. Conclusions

The completed study concludes that:

1. The non-convex warehouse-utilization regularizer can reduce cross-warehouse utilization
   variance relative to the LP operating-cost solution in every validated demand scenario,
   at operating-cost increases that are small in the expected-demand regime and larger in
   lower-demand regimes.
2. The linear programming baseline remains the operating-cost optimum of the linear model;
   the NCO is a local solution and was never claimed to beat the LP on operating cost.
3. No single regularization weight (lambda) was optimal across the low, expected, and high
   demand regimes; the demand-dependent (normalized-knee) selection is supported by the
   final validation and the bounded robustness run.

## 38. Quality control and validation summary

The final quality-control record comprises: (i) automated tests in `tests/test_pipeline.py`
(10 tests) all passing; (ii) static compilation of source and experiment scripts
(`python -m compileall`) clean; (iii) full feasibility validation of all 39 final runs
(all VALID); (iv) gradient verification (analytical gradient vs central finite differences,
max relative error ~1e-7, tolerance 1e-4, PASS); (v) Pareto consistency checks (29 combined /
26 NCO-only Pareto points; 0 flag mismatches; percent recomputation diffs 0; plot point
series 33/33 exact); (vi) final figure and table artifacts present (15 figures plus SHA-256
manifest and lambda strategy comparison table).

## 39. Reproducibility statement

The final reproducibility package documents the Python version, packages, dataset
acquisition and preparation, configurations, seeds, and commands for forecasting, simulation,
LP, NCO, Pareto validation, plotting, and reporting. Full details are in
`reports/reproducibility_guide.md`.

## 40. Integrity statements

The final report distinguishes operating cost from the regularized objective throughout;
does not claim global optimality for the trust-constr NCO solution; does not claim that NCO
beats LP on operating cost; separates synthetic supply-chain parameters from actual M5
retail data; and reports unverified literature candidates without citing them.

## 41. Final answers to research questions

1. Does NCO improve cross-warehouse balance versus LP? -> **Yes** in every validated
   scenario, with an operating-cost price that depends on the demand regime.
2. What is the operating-cost price of a balance improvement? -> **Scenario-dependent**;
   small increases at small lambda, larger increases at high lambda for balance gains.
3. Does that price depend on the demand scenario? -> **Yes**.
4. Is one lambda sufficient? -> **No**; no single lambda was optimal across scenarios.
5. Which selection criterion (A-E) is most defensible? -> **Criterion E** (normalized knee
   on the combined LP+NCO Pareto frontier).

## 42. Final artifact inventory

Final artifacts include: `artifacts/final_experiment_validation/` (39-run validation
package, feasibility and Pareto result tables, selected-solutions comparison, plot review and
plot-point verification CSVs, final validation experiment summary, and build script);
`artifacts/final_report/` (15 final figures in `plots/`, plot SHA-256 manifest and lambda
strategy comparison in `tables/`); the final documentation set under `reports/`; and the
source experiment directory `experiments/nco_pareto_analysis/`.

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
