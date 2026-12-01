# Experiment Summary: LP vs Convex Variance Pareto Trade-off

**Source experiment:** `experiments/nco_pareto_analysis/`
**Quartic comparison:** `artifacts/quartic_model_comparison/`
**Final validation package:** `artifacts/final_experiment_validation/`
**Finalization run:** 2026-12-01

## Scope

This summary consolidates the completed 39-run **convex variance** experiment, the
separate quartic non-convex comparison, and the bounded additional finalization
experiments. The variance and quartic regularizers are different objectives and are
not described interchangeably.

## Final deterministic validation

- Source runs: 39 (3 LP + 36 variance-regularized); feasible: 39; accepted: 39; rejected/failed: 0.
- Feasibility tolerance: 1e-6; max equality violation: 1.972e-11; max inequality: 2.842e-14.
- Min decision variable: -6.299e-08; max shortage: 1.190e-04; min fulfilment: 99.9999967%.
- Max procurement beyond horizon: 0.
- Pareto: 29 combined points (low 9, expected 9, high 11); 26 variance-only (low 8, expected 8, high 10).
- Pareto flag discrepancies: 0; cost-for-balance target mismatches: 0; plot point series exact: 33/33.

## Operating cost vs regularized objective

Operating cost and the regularized objective are always reported separately.

- LP: operating cost is the optimum; variance not penalized.
- Variance model: operating cost + λ * mean cross-warehouse utilization variance
  (convex for λ ≥ 0).
- Quartic model: operating cost + w * sum (utilization² − 0.45²)² (non-convex;
  targets an absolute utilization level, not cross-warehouse balance).

No comparison of operating cost with regularized objective is valid.

## Selected solutions (representative)

| Scenario | Role | Lambda | Cost increase | Variance reduction |
|---|---|---|---:|---:|
| low | A | 5,000 | +0.000100% | +7.27% |
| low | B | 1,000,000 | +10.8109% | +99.64% |
| low | E | 50,000 | +3.1760% | +59.93% |
| expected | A / E | 2,500 | +0.000012% | +77.11% |
| expected | B | 1,000,000 | +0.0811% | +99.99% |
| high | A | 1,000 | +0.000009% | +10.15% |
| high | B | 1,000,000 | +0.5181% | +99.90% |
| high | E | 25,000 | +0.0926% | +65.91% |

## Quartic non-convex comparison (separate experiment)

The existing quartic model (`w = 1.0`, target 0.45) was solved on the same 8-day
inputs as LP and the variance model, with an LP warm start. All three quartic
runs were feasible; all are local non-convex solutions.

| Scenario | Model | Operating cost | Cost increase | Mean utilization | Mean variance | Variance change |
|---|---|---:|---:|---:|---:|---:|
| low | LP | 833.000944 | 0.000000% | 0.320550 | 1.390680e-03 | 0.000% |
| low | Quartic | 833.001132 | +0.000023% | 0.321034 | 1.293104e-03 | -7.016% |
| expected | LP | 2,240.123822 | 0.000000% | 0.205936 | 1.984803e-04 | 0.000% |
| expected | Quartic | 2,240.124155 | +0.000015% | 0.209409 | 6.690995e-04 | +237.111% |
| high | LP | 14,865.569883 | 0.000000% | 0.153411 | 2.443097e-03 | 0.000% |
| high | Quartic | 14,865.570163 | +0.000002% | 0.153078 | 2.785877e-03 | +14.031% |

At the default weight the quartic regularizer has a negligible cost effect and
does not consistently improve balance. This is expected because it targets the
absolute utilization level 0.45, not equality across warehouses.

## Bounded additional experiments (finalization)

- Demand robustness: 4 mean-zero bootstrap realizations/scenario; 156 runs; all accepted.
- Network sensitivity: 3 capacity variants; 39 runs; all accepted.
- Lambda strategy comparison: fixed vs demand-dependent.

## Conclusion of experiments

The convex variance regularizer reduces cross-warehouse variance in all scenarios;
the cost of balance improvement is scenario-dependent; no single λ is optimal; LP
remains the operating-cost optimum. The quartic non-convex model is a different
objective and does not consistently reduce variance at its default weight; its
results are local solutions and do not establish superiority over the variance
model or LP.
