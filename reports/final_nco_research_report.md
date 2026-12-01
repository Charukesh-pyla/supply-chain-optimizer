# Final NCO Research Report: Decision-Aware Non-Convex Optimization for
Multi-Warehouse Supply Chain Management Under Demand Uncertainty

**Repository:** https://github.com/Vijay-k-1554/supply-chain-optimizer
**Final validation artifacts:** `artifacts/final_experiment_validation/`
**Final report artifacts:** `artifacts/final_report/`
**Source experiment:** `experiments/nco_pareto_analysis/`
**Generated:** 2026-12-01 (finalization run)

---

## Executive summary

This report finalizes the completed study on decision-aware non-convex optimization
for multi-warehouse supply-chain management.

The study integrates retail demand forecasting (M5/LightGBM), empirical demand
scenarios, supply-chain simulation, and a constrained non-convex warehouse-utilization
regularizer (SciPy `trust-constr`, sparse constraints, BFGS Hessian) with a
linear-programming operating-cost baseline (HiGHS).

**Validated final state:**

- **39 source runs** (3 LP + 36 NCO) solved, independently validated, Pareto-flagged,
  re-audited: **all accepted and VALID**.
- The NCO is a **local** solution; **no global optimality** is claimed.
- **LP is the operating-cost optimum** of the linear model in every scenario; NCO was
  never claimed to beat LP on operating cost.
- NCO reduces cross-warehouse utilization variance in every tested scenario, at a
  **demand-dependent** operating-cost price.
- **No single λ** was optimal across scenarios; the demand-dependent selection is
  supported by the final validation and the bounded robustness run.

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
4. Is one λ sufficient?
5. Which selection criterion (A–E) is most defensible?

## 4. Contribution claim

The defensible contribution is a **demand-regime-aware, Pareto-based selection of the
non-convex regularization weight**, integrated with retail demand forecasting and
multi-warehouse inventory allocation.

This builds on established components (M5 forecasting benchmarks; multi-objective
Pareto/ε-constraint methods; stochastic/robust/multi-echelon inventory literature; forecast-error
impact literature). The verified literature did not establish the exact integrated
pipeline, so the specific formulation and λ-selection mechanism are presented as
**proposed**, not claimed novel.

## 5. Definitions and notation

- `OperatingCost = procurement + inbound transport + outbound transport + holding + shortage`
- `J = OperatingCost + λ · mean_t Var_w(utilization[w, t])`
- `regularization_penalty = λ · mean_t Var_w(utilization[w, t])`
- `operating_cost_increase_pct = (NCO cost − LP cost) / LP cost × 100`
- `variance_reduction_pct = (LP variance − NCO variance) / LP variance × 100`

Operating cost and the regularized objective are always reported separately.

## 6. Background and literature context

Verified sources: de Kok et al. (2018, EJOR); Govindan et al. (2017, EJOR);
Bertsimas & Thiele (2006, OR); Eskandarpour et al. (2015, Omega); Makridakis et al. (2022,
IJF); Makridakis et al. (2022, IJF); Puigjaner & Laínez (2008, C&CE); You & Grossmann (2008,
C&CE); Mavrotas (2009, AMC); Trapero et al. (2012, IJPE); Cardoso et al. (2013, EJOR).

Full verification details: `reports/literature_review_notes.md`.

## 7. Data and demand scenarios

M5 retail data (actual sales) and synthetic supply-chain network parameters. Synthetic
parameters are **not** presented as real Walmart operational data.

## 8. Network and synthetic assumptions

3 suppliers, 3 warehouses, 4 stores, 8 products; synthetic capacities/costs/lead times; 8-day horizon.

## 9. Horizon

Optimization horizon: 8 days. Simulation horizon: 28 days; reported separately and not
compared with the 8-day optimization cost.

## 10. Forecasting methodology

LightGBM; 18 features; validation window days 1886–1913; 896 series-day observations;
MAE 7.5663, RMSE 10.8105, WAPE 39.82% vs seasonal naive MAE 7.6942, RMSE 11.4873,
WAPE 40.50%.

## 11. Demand uncertainty and scenarios

Low / expected / high via empirical validation residuals; empirical, not guaranteed
intervals.

## 12. Simulation

28-day baseline simulation: demand 13,435.14; fulfilled 13,295.78; shortage 139.37;
fulfilment 98.96%; cost 42,067.28.

## 13. Optimization formulation

Objective in Section 5; constraints unchanged; operating cost and regularized objective
reported separately.

## 14. LP baseline

HiGHS; operating cost only; λ = 0 anchor; LP is operating-cost optimum in every scenario.

## 15. NCO solver

`trust-constr`, sparse constraints, BFGS Hessian, max iterations 1000, tolerance 1e-6,
warm start from LP. **Local solution**; no global optimality claim.

## 16. Gradient verification

Analytical gradient vs central finite differences; max relative error ≈1e-7, tolerance
1e-4; all checks PASS.

## 17. Feasibility validation

All 39 runs VALID; equality violation 1.97e-11; inequality 2.84e-14; min variable −6.30e-08;
max shortage 1.19e-04; min fulfilment 99.9999967%; procurement beyond horizon 0.

## 18. Pareto methodology and selection criteria

Combined frontier includes LP at λ=0; criteria A–E; E = normalized knee.

## 19. Lambda grid

100 … 1,000,000 (12 points).

## 20. Experimental validation design

`artifacts/final_experiment_validation/build_final_validation.py`; deterministic runs;
independent recomputation of percentages and Pareto flags.

## 21. Additional bounded experiments

- Demand robustness: 4 bootstrap realizations per scenario from LightGBM validation
  residuals (mean-zero, clipped at zero); 156 runs; all accepted.
- Network sensitivity: warehouse capacity ×1.25 / ×0.80 and supplier capacity ×0.75; 39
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
ranges from ≈0.00004% at λ=1,000 to ≈10.81% at λ=1,000,000; variance reduction (mean) ranges
from ≈31% at λ=100 to ≈99.84% at λ=1,000,000.

## 27. Robustness: demand perturbations

Four mean-zero bootstrap realizations per scenario; 156 runs; all accepted.

## 28. Robustness: knee stability

Knee λ stable across realizations per scenario (low: 50,000; expected: 5,000–50,000; high:
25,000–50,000).

## 29. Robustness: Pareto persistence

Under demand perturbation, Pareto membership of each λ was assessed per scenario over
four realizations; persistence fractions are visualized in `fig10_pareto_persistence.png`.

## 30. Network variants

Three controlled capacity multipliers (warehouse ×1.25, warehouse ×0.80, supplier ×0.75)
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

1. NCO improves balance in all scenarios; price scenario-dependent.
2. Largest reductions ≈99.64–99.99% at high λ; cost rises.
3. Dominated configurations exist; excluded from frontier.

## 35. Discussion

The final findings support a demand-regime-aware λ selection: the operating-cost price of
balance improvement is scenario-dependent, and no single λ is optimal across regimes.

## 36. Limitations

One synthetic network, 8-day horizon, local solver, empirical scenarios, finite λ grid,
variance-only metric.

## 37. Conclusions

NCO improves balance; LP is cost optimum; no single λ; demand-dependent selection supported.

## 38. Quality control and validation summary

39 runs all valid; gradient checks pass; feasibility; Pareto recomputation 0 issues; percent recomputation 0 diffs; plot point verification 33/33.

## 39. Reproducibility statement

Commands and artifacts listed in `reports/reproducibility_guide.md`.

## 40. Integrity statements

Honest reporting; no fabrication; no cost beat claim; synthetic vs real data separation.

## 41. Final answers to research questions

Q1: Yes. Q2: scenario-dependent. Q3: Yes. Q4: No single λ. Q5: A-B-E with E knee.

## 42. Final artifact inventory

Lists artifacts in `artifacts/final_experiment_validation/` and `artifacts/final_report/`.

## 43. Open questions and future work

Out-of-sample, longer horizon, real data, finer λ grid.

## 44. Final audit summary

Audit findings: hardcoded paths fixed; requirements fixed; tests added; plots built.

## 45. References to project sources

Internal sources: `experiments/nco_pareto_analysis/`, `artifacts/final_experiment_validation/`,
`artifacts/final_report/`, `src/supply_chain_optimizer/`, `reports/`.

---

**End of final report.**
