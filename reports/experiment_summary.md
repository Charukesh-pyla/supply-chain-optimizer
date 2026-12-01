# Experiment Summary: LP vs NCO Pareto Trade-off

**Source experiment:** `experiments/nco_pareto_analysis/`
**Final validation package:** `artifacts/final_experiment_validation/`
**Finalization run:** 2026-12-01

## Scope

This summary consolidates the completed, validated experiment and the bounded
additional finalization experiments. It does not rerun any optimization.

## Final deterministic validation

- Source runs: 39 (3 LP + 36 NCO); feasible: 39; accepted: 39; rejected/failed: 0.
- Feasibility tolerance: 1e-6; max equality violation: 1.972e-11; max inequality: 2.842e-14.
- Min decision variable: -6.299e-08; max shortage: 1.190e-04; min fulfilment: 99.9999967%.
- Max procurement beyond horizon: 0.
- Pareto: 29 combined points (low 9, expected 9, high 11); 26 NCO-only (low 8, expected 8, high 10).
- Pareto flag discrepancies: 0; cost-for-balance target mismatches: 0; plot point series exact: 33/33.

## Operating cost vs regularized objective

Operating cost and the regularized objective are always reported separately.

- LP: operating cost is the optimum; variance not penalized.
- NCO: operating cost + λ * mean cross-warehouse utilization variance.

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

## Bounded additional experiments (finalization)

- Demand robustness: 4 mean-zero bootstrap realizations/scenario; 156 runs; all accepted.
- Network sensitivity: 3 capacity variants; 39 runs; all accepted.
- Lambda strategy comparison: fixed vs demand-dependent.

## Conclusion of experiments

NCO reduces variance in all scenarios; cost of balance improvement is scenario-dependent;
no single λ optimal; LP remains operating-cost optimum.
