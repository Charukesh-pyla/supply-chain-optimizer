# High-Demand NCO Experiment Report

## 1. Dataset

- Demand scenario: `high`
- Optimization horizon: 8 days
- Total high-demand units in the horizon: 6,088.0585
- Demand tensor shape: (8, 4, 8)
- Network: 3 suppliers, 3 warehouses, 4 stores, 8 products

The `demand_high` column is generated from the LightGBM point forecast plus
the empirical validation residual 90th percentile (+4.9046 units), clipped at
zero. For comparison, the expected scenario uses the residual mean (-4.8564)
and the low scenario uses the residual 10th percentile (-17.0091). The 28-day
high-demand total is 22,063.16 units; the first 8 days used here total
6,088.0585 units.

## 2. Previous high-demand NCO failure

- Script: `scripts/run_high_demand_comparison.py`
- LP warm start: **not used**
- Maximum iterations: 500
- Solver success: **False**
- Solver message: The maximum number of function evaluations is exceeded.
- Constraint violation: 3,518.0000
- Recorded shortage: -2,668.9060
- Recorded operating cost: -35,582.2869

The previous high-demand NCO run started from the trivial zero-procurement initial solution, which is infeasible when high demand must be met, and it used only 500 iterations. It then reported the non-converged point as an NCO result. The result contained large constraint violations and negative shortage/cost values, so it was invalid.

## 3. Method

1. Solve the high-demand problem with the existing HiGHS LP solver.
2. Validate the LP solution independently.
3. Use the feasible LP solution as the initial solution for NCO.
4. Run the existing trust-constr NCO solver with regularization weights
   0.1, 1.0 and 10.0.
5. Use target utilization 0.45, maximum 1000 iterations and solver tolerance
   1e-6.
6. Reject any run that fails convergence or any feasibility check.
7. Compare only valid LP and NCO solutions.

Validation tolerance is 1e-06. The checks are: finite
variables, non-negative variables, inventory balance, demand balance,
warehouse capacity, supplier capacity, and procurement within the lead-time
horizon.

## 4. Valid comparison

| Run | Weight | Operating cost | Shortage | Fulfilment % | Util. MAE vs 45% | Reg. penalty | Runtime (s) | Iterations |
|---|---|---|---|---|---|---|---|---|
| LP baseline | 0 | 14,865.5699 | 0.000000 | 100.0000 | 0.296589 | 0.000000 | 0.02 | 754 |
| NCO w=0.1 | 0.1 | 14,865.5702 | 0.000018 | 100.0000 | 0.297062 | 0.068660 | 2.49 | 52 |
| NCO w=1 | 1 | 14,865.5702 | 0.000018 | 100.0000 | 0.296922 | 0.685890 | 2.51 | 59 |
| NCO w=10 | 10 | 14,865.5713 | 0.000092 | 100.0000 | 0.296934 | 6.858590 | 6.74 | 63 |

## 5. Validation diagnostics (`0.0` means no violation)

| Run | Max eq. violation | Max ineq. violation | Min variable | Inventory balance | Demand balance | Warehouse capacity | Supplier capacity |
|---|---|---|---|---|---|---|---|
| LP baseline | 2.842e-14 | 2.842e-14 | 0.000e+00 | 2.842e-14 | 0.000e+00 | 0.000e+00 | 2.842e-14 |
| NCO w=0.1 | 6.395e-14 | 0.000e+00 | 0.000e+00 | 6.395e-14 | 1.421e-14 | 0.000e+00 | 0.000e+00 |
| NCO w=1 | 4.263e-14 | 0.000e+00 | 0.000e+00 | 4.263e-14 | 1.421e-14 | 0.000e+00 | 0.000e+00 |
| NCO w=10 | 4.263e-14 | 0.000e+00 | 0.000e+00 | 4.263e-14 | 2.842e-14 | 0.000e+00 | 0.000e+00 |

## 6. Rejected or failed runs

None of the three new NCO runs was rejected or failed. Every new run converged and passed all validation checks.

## 7. Conclusion

The best valid NCO configuration by operating cost and total objective is **NCO w=0.1** (weight 0.1), with operating cost 14,865.5702, shortage 0.000018, fulfilment 100.0000%, utilization MAE 0.297062, and regularization penalty 0.068660. The best utilization fit is NCO w=1 (MAE 0.296922), but its total objective is higher. The LP baseline operating cost is 14,865.5699, so all valid NCO runs reproduce LP operating economics to within a negligible margin; the regularizer does not materially improve the high-demand plan.
