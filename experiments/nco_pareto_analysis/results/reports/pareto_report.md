# Pareto Frontier Analysis: Warehouse Balance versus Operating Cost

## A. Experimental setup

### Dataset and demand scenarios

The experiment uses the existing 8-day optimization data and the three
pre-computed demand columns (`demand_low`, `demand_expected`, `demand_high`).
LP and every NCO configuration within a scenario receive the same `data`
object. The fingerprints below hash demand, initial inventory, lead times,
capacities, cost parameters and dates.

| Scenario | Total demand (units) | Data fingerprint |
|---|---|---|
| low | 1,916.0088 | `c7c25fb77e2917f2...` |
| expected | 3,617.6155 | `3233d6ee075522b7...` |
| high | 6,088.0585 | `7758e886a43f6e12...` |

### Network and horizon

| Suppliers | Warehouses | Stores | Products | Days |
|---|---|---|---|---|
| 3 | 3 | 4 | 8 | 8 |

- Optimization horizon: 8 days.
- Utilization target for reporting only: 0.45.
- All scenarios use the same network and cost configuration.

### Mathematical formulation

For decision variables (procurement, shipments, inventory, shortage), the
experimental objective is:

`OperatingCost + lambda * mean_t Var_w(utilization[w, t])`

where

- `OperatingCost = procurement + inbound transport + outbound transport + holding + shortage`,
- `utilization[w, t] = sum_p inventory[w, p, t] / capacity[w]`,
- `Var_w` is the population variance across warehouses on day `t`,
- `mean_t` averages the daily variance over the horizon.

All original constraints are unchanged. The production objective is not
modified.

### Lambda grid

100, 500, 1,000, 2,500, 5,000, 10,000, 25,000, 50,000, 100,000, 250,000, 500,000, 1,000,000

### Solver configuration

- LP baseline: existing HiGHS implementation, operating cost only.
- NCO: existing trust-constr constraint system and validated analytical
  gradient, warm-started from the feasible LP solution.
- Maximum iterations: 1000.
- Solver tolerance: 1e-06.
- Feasibility tolerance: 1e-06.
- Acceptance requires convergence plus independent checking of inventory
  balance, demand balance, warehouse capacity, supplier capacity,
  non-negativity and procurement horizon.

### Gradient verification

The analytical gradient was checked against central finite differences at
the LP solution and at a perturbed point, for every scenario and lambda,
before the main runs.

| Scenario | Lambda | Checks | Max rel. error | Tolerance | Result |
|---|---|---|---|---|---|
| low | 100 | 40 | 1.180e-07 | 1.0e-04 | PASS |
| low | 500 | 40 | 1.126e-07 | 1.0e-04 | PASS |
| low | 1,000 | 40 | 1.150e-07 | 1.0e-04 | PASS |
| low | 2,500 | 40 | 1.125e-07 | 1.0e-04 | PASS |
| low | 5,000 | 40 | 8.729e-08 | 1.0e-04 | PASS |
| low | 10,000 | 40 | 9.953e-08 | 1.0e-04 | PASS |
| low | 25,000 | 40 | 1.295e-07 | 1.0e-04 | PASS |
| low | 50,000 | 40 | 1.063e-07 | 1.0e-04 | PASS |
| low | 100,000 | 40 | 1.518e-07 | 1.0e-04 | PASS |
| low | 250,000 | 40 | 1.640e-07 | 1.0e-04 | PASS |
| low | 500,000 | 40 | 1.587e-07 | 1.0e-04 | PASS |
| low | 1,000,000 | 40 | 2.176e-07 | 1.0e-04 | PASS |
| expected | 100 | 40 | 4.216e-07 | 1.0e-04 | PASS |
| expected | 500 | 40 | 3.052e-07 | 1.0e-04 | PASS |
| expected | 1,000 | 40 | 3.595e-07 | 1.0e-04 | PASS |
| expected | 2,500 | 40 | 3.190e-07 | 1.0e-04 | PASS |
| expected | 5,000 | 40 | 2.693e-07 | 1.0e-04 | PASS |
| expected | 10,000 | 40 | 1.955e-07 | 1.0e-04 | PASS |
| expected | 25,000 | 40 | 2.770e-07 | 1.0e-04 | PASS |
| expected | 50,000 | 40 | 3.216e-07 | 1.0e-04 | PASS |
| expected | 100,000 | 40 | 1.955e-07 | 1.0e-04 | PASS |
| expected | 250,000 | 40 | 3.262e-07 | 1.0e-04 | PASS |
| expected | 500,000 | 40 | 3.352e-07 | 1.0e-04 | PASS |
| expected | 1,000,000 | 40 | 3.913e-07 | 1.0e-04 | PASS |
| high | 100 | 40 | 8.124e-07 | 1.0e-04 | PASS |
| high | 500 | 40 | 8.279e-07 | 1.0e-04 | PASS |
| high | 1,000 | 40 | 7.637e-07 | 1.0e-04 | PASS |
| high | 2,500 | 40 | 9.904e-07 | 1.0e-04 | PASS |
| high | 5,000 | 40 | 9.608e-07 | 1.0e-04 | PASS |
| high | 10,000 | 40 | 6.556e-07 | 1.0e-04 | PASS |
| high | 25,000 | 40 | 6.556e-07 | 1.0e-04 | PASS |
| high | 50,000 | 40 | 7.219e-07 | 1.0e-04 | PASS |
| high | 100,000 | 40 | 9.937e-07 | 1.0e-04 | PASS |
| high | 250,000 | 40 | 1.113e-06 | 1.0e-04 | PASS |
| high | 500,000 | 40 | 7.224e-07 | 1.0e-04 | PASS |
| high | 1,000,000 | 40 | 1.753e-06 | 1.0e-04 | PASS |

## B. Results

### B.1 Scenario summary

| Scenario | LP op. cost | LP variance | Valid NCO | Max reduction | Knee cost increase | Knee reduction |
|---|---|---|---|---|---|---|
| low | 833.0009 | 0.001391 | 12 | +99.64% | +3.1760% | +59.93% |
| expected | 2,240.1238 | 0.000198 | 12 | +99.99% | +0.000012% | +77.11% |
| high | 14,865.5699 | 0.002443 | 12 | +99.90% | +0.0926% | +65.91% |

### B.2 Full valid results

### Low demand

| Run | Op. cost | Cost vs LP | Variance | Variance reduction | MAE vs 45% | Shortage | Fulfilment | Iter | Time (s) | Pareto | NCO Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LP | 833.0009 | +0.000000% | 0.001391 | +0.00% | 0.129450 | 0.000000 | 100.0000% | 198 | 0.01 | yes | no |
| NCO_lambda_100 | 833.0018 | +0.000105% | 0.001290 | +7.26% | 0.129053 | 0.000012 | 100.0000% | 63 | 1.77 | no | no |
| NCO_lambda_500 | 833.0019 | +0.000110% | 0.001290 | +7.27% | 0.129049 | 0.000013 | 100.0000% | 63 | 1.99 | no | no |
| NCO_lambda_1000 | 833.0018 | +0.000104% | 0.001290 | +7.27% | 0.129049 | 0.000012 | 100.0000% | 61 | 1.76 | no | no |
| NCO_lambda_2500 | 833.0018 | +0.000107% | 0.001290 | +7.27% | 0.129049 | 0.000012 | 100.0000% | 62 | 1.78 | no | no |
| NCO_lambda_5000 | 833.0018 | +0.000100% | 0.001290 | +7.27% | 0.129049 | 0.000012 | 100.0000% | 61 | 1.76 | yes | yes |
| NCO_lambda_10000 | 833.0018 | +0.000103% | 0.001290 | +7.27% | 0.129049 | 0.000012 | 100.0000% | 63 | 1.86 | yes | yes |
| NCO_lambda_25000 | 833.0085 | +0.000901% | 0.001289 | +7.28% | 0.129048 | 0.000063 | 100.0000% | 59 | 1.83 | yes | yes |
| NCO_lambda_50000 | 859.4566 | +3.1760% | 0.000557 | +59.93% | 0.127243 | 0.000013 | 100.0000% | 99 | 2.77 | yes | yes |
| NCO_lambda_100000 | 884.1763 | +6.1435% | 0.000195 | +86.00% | 0.125946 | 0.000003 | 100.0000% | 81 | 2.50 | yes | yes |
| NCO_lambda_250000 | 906.5519 | +8.8296% | 0.000043 | +96.90% | 0.125168 | 0.000003 | 100.0000% | 80 | 2.49 | yes | yes |
| NCO_lambda_500000 | 915.9127 | +9.9534% | 0.000016 | +98.88% | 0.124909 | 0.000005 | 100.0000% | 101 | 2.63 | yes | yes |
| NCO_lambda_1000000 | 923.0556 | +10.8109% | 0.000005 | +99.64% | 0.124779 | 0.000003 | 100.0000% | 154 | 4.13 | yes | yes |

### Expected demand

| Run | Op. cost | Cost vs LP | Variance | Variance reduction | MAE vs 45% | Shortage | Fulfilment | Iter | Time (s) | Pareto | NCO Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LP | 2,240.1238 | +0.000000% | 0.000198 | +0.00% | 0.244064 | 0.000000 | 100.0000% | 490 | 0.01 | yes | no |
| NCO_lambda_100 | 2,240.1251 | +0.000057% | 0.000046 | +76.99% | 0.243560 | 0.000062 | 100.0000% | 93 | 2.36 | no | no |
| NCO_lambda_500 | 2,240.1241 | +0.000012% | 0.000045 | +77.10% | 0.243556 | 0.000013 | 100.0000% | 78 | 2.09 | no | no |
| NCO_lambda_1000 | 2,240.1241 | +0.000012% | 0.000045 | +77.10% | 0.243555 | 0.000012 | 100.0000% | 107 | 2.59 | no | no |
| NCO_lambda_2500 | 2,240.1241 | +0.000012% | 0.000045 | +77.11% | 0.243555 | 0.000012 | 100.0000% | 74 | 2.05 | yes | yes |
| NCO_lambda_5000 | 2,240.1251 | +0.000058% | 0.000045 | +77.11% | 0.243555 | 0.000062 | 100.0000% | 70 | 1.90 | no | no |
| NCO_lambda_10000 | 2,240.1251 | +0.000058% | 0.000045 | +77.11% | 0.243555 | 0.000062 | 100.0000% | 76 | 2.05 | yes | yes |
| NCO_lambda_25000 | 2,240.5663 | +0.0198% | 0.000024 | +87.69% | 0.243093 | 0.000062 | 100.0000% | 68 | 1.92 | yes | yes |
| NCO_lambda_50000 | 2,241.1437 | +0.0455% | 0.000007 | +96.42% | 0.242488 | 0.000062 | 100.0000% | 59 | 1.77 | yes | yes |
| NCO_lambda_100000 | 2,241.4315 | +0.0584% | 0.000003 | +98.60% | 0.242185 | 0.000013 | 100.0000% | 66 | 2.17 | yes | yes |
| NCO_lambda_250000 | 2,241.7663 | +0.0733% | 0.000000 | +99.77% | 0.241835 | 0.000022 | 100.0000% | 169 | 4.70 | yes | yes |
| NCO_lambda_500000 | 2,241.8819 | +0.0785% | 0.000000 | +99.94% | 0.241714 | 0.000021 | 100.0000% | 182 | 4.97 | yes | yes |
| NCO_lambda_1000000 | 2,241.9397 | +0.0811% | 0.000000 | +99.99% | 0.241653 | 0.000024 | 100.0000% | 269 | 6.68 | yes | yes |

### High demand

| Run | Op. cost | Cost vs LP | Variance | Variance reduction | MAE vs 45% | Shortage | Fulfilment | Iter | Time (s) | Pareto | NCO Pareto |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LP | 14,865.5699 | +0.000000% | 0.002443 | +0.00% | 0.296589 | 0.000000 | 100.0000% | 754 | 0.02 | yes | no |
| NCO_lambda_100 | 14,865.5713 | +0.000009% | 0.002196 | +10.12% | 0.296084 | 0.000090 | 100.0000% | 56 | 1.69 | no | no |
| NCO_lambda_500 | 14,865.5717 | +0.000012% | 0.002195 | +10.15% | 0.296078 | 0.000119 | 100.0000% | 53 | 1.54 | no | no |
| NCO_lambda_1000 | 14,865.5713 | +0.000009% | 0.002195 | +10.15% | 0.296076 | 0.000090 | 100.0000% | 53 | 1.51 | yes | yes |
| NCO_lambda_2500 | 14,865.7320 | +0.0011% | 0.002095 | +14.24% | 0.295561 | 0.000091 | 100.0000% | 52 | 1.44 | yes | yes |
| NCO_lambda_5000 | 14,866.5942 | +0.0069% | 0.001908 | +21.90% | 0.294662 | 0.000090 | 100.0000% | 54 | 1.52 | yes | yes |
| NCO_lambda_10000 | 14,870.2870 | +0.0317% | 0.001355 | +44.53% | 0.290816 | 0.000090 | 100.0000% | 48 | 1.31 | yes | yes |
| NCO_lambda_25000 | 14,879.3424 | +0.0926% | 0.000833 | +65.91% | 0.288152 | 0.000091 | 100.0000% | 58 | 1.71 | yes | yes |
| NCO_lambda_50000 | 14,892.7431 | +0.1828% | 0.000474 | +80.60% | 0.287566 | 0.000090 | 100.0000% | 77 | 2.19 | yes | yes |
| NCO_lambda_100000 | 14,914.8543 | +0.3315% | 0.000146 | +94.02% | 0.285912 | 0.000090 | 100.0000% | 97 | 2.76 | yes | yes |
| NCO_lambda_250000 | 14,932.1459 | +0.4479% | 0.000028 | +98.85% | 0.286214 | 0.000091 | 100.0000% | 137 | 4.66 | yes | yes |
| NCO_lambda_500000 | 14,938.8354 | +0.4929% | 0.000008 | +99.67% | 0.286458 | 0.000018 | 100.0000% | 141 | 4.79 | yes | yes |
| NCO_lambda_1000000 | 14,942.5846 | +0.5181% | 0.000003 | +99.90% | 0.286653 | 0.000091 | 100.0000% | 186 | 7.76 | yes | yes |

### B.3 Pareto-optimal configurations

The combined frontier includes LP as the `lambda = 0` anchor. `Combined
Pareto` marks non-dominated points among all valid LP+NCO solutions;
`NCO-only Pareto` ignores LP. Lower operating cost and lower variance are
both better.

| Scenario | Run | Lambda | Op. cost | Cost vs LP | Variance | Variance reduction | Combined Pareto | NCO-only Pareto |
|---|---|---|---|---|---|---|---|---|
| expected | LP | 0 | 2,240.1238 | +0.000000% | 0.000198 | +0.00% | yes | no |
| expected | NCO_lambda_2500 | 2,500 | 2,240.1241 | +0.000012% | 0.000045 | +77.11% | yes | yes |
| expected | NCO_lambda_1000 | 1,000 | 2,240.1241 | +0.000012% | 0.000045 | +77.10% | no | no |
| expected | NCO_lambda_500 | 500 | 2,240.1241 | +0.000012% | 0.000045 | +77.10% | no | no |
| expected | NCO_lambda_100 | 100 | 2,240.1251 | +0.000057% | 0.000046 | +76.99% | no | no |
| expected | NCO_lambda_5000 | 5,000 | 2,240.1251 | +0.000058% | 0.000045 | +77.11% | no | no |
| expected | NCO_lambda_10000 | 10,000 | 2,240.1251 | +0.000058% | 0.000045 | +77.11% | yes | yes |
| expected | NCO_lambda_25000 | 25,000 | 2,240.5663 | +0.0198% | 0.000024 | +87.69% | yes | yes |
| expected | NCO_lambda_50000 | 50,000 | 2,241.1437 | +0.0455% | 0.000007 | +96.42% | yes | yes |
| expected | NCO_lambda_100000 | 100,000 | 2,241.4315 | +0.0584% | 0.000003 | +98.60% | yes | yes |
| expected | NCO_lambda_250000 | 250,000 | 2,241.7663 | +0.0733% | 0.000000 | +99.77% | yes | yes |
| expected | NCO_lambda_500000 | 500,000 | 2,241.8819 | +0.0785% | 0.000000 | +99.94% | yes | yes |
| expected | NCO_lambda_1000000 | 1,000,000 | 2,241.9397 | +0.0811% | 0.000000 | +99.99% | yes | yes |
| high | LP | 0 | 14,865.5699 | +0.000000% | 0.002443 | +0.00% | yes | no |
| high | NCO_lambda_1000 | 1,000 | 14,865.5713 | +0.000009% | 0.002195 | +10.15% | yes | yes |
| high | NCO_lambda_100 | 100 | 14,865.5713 | +0.000009% | 0.002196 | +10.12% | no | no |
| high | NCO_lambda_500 | 500 | 14,865.5717 | +0.000012% | 0.002195 | +10.15% | no | no |
| high | NCO_lambda_2500 | 2,500 | 14,865.7320 | +0.0011% | 0.002095 | +14.24% | yes | yes |
| high | NCO_lambda_5000 | 5,000 | 14,866.5942 | +0.0069% | 0.001908 | +21.90% | yes | yes |
| high | NCO_lambda_10000 | 10,000 | 14,870.2870 | +0.0317% | 0.001355 | +44.53% | yes | yes |
| high | NCO_lambda_25000 | 25,000 | 14,879.3424 | +0.0926% | 0.000833 | +65.91% | yes | yes |
| high | NCO_lambda_50000 | 50,000 | 14,892.7431 | +0.1828% | 0.000474 | +80.60% | yes | yes |
| high | NCO_lambda_100000 | 100,000 | 14,914.8543 | +0.3315% | 0.000146 | +94.02% | yes | yes |
| high | NCO_lambda_250000 | 250,000 | 14,932.1459 | +0.4479% | 0.000028 | +98.85% | yes | yes |
| high | NCO_lambda_500000 | 500,000 | 14,938.8354 | +0.4929% | 0.000008 | +99.67% | yes | yes |
| high | NCO_lambda_1000000 | 1,000,000 | 14,942.5846 | +0.5181% | 0.000003 | +99.90% | yes | yes |
| low | LP | 0 | 833.0009 | +0.000000% | 0.001391 | +0.00% | yes | no |
| low | NCO_lambda_5000 | 5,000 | 833.0018 | +0.000100% | 0.001290 | +7.27% | yes | yes |
| low | NCO_lambda_10000 | 10,000 | 833.0018 | +0.000103% | 0.001290 | +7.27% | yes | yes |
| low | NCO_lambda_1000 | 1,000 | 833.0018 | +0.000104% | 0.001290 | +7.27% | no | no |
| low | NCO_lambda_100 | 100 | 833.0018 | +0.000105% | 0.001290 | +7.26% | no | no |
| low | NCO_lambda_2500 | 2,500 | 833.0018 | +0.000107% | 0.001290 | +7.27% | no | no |
| low | NCO_lambda_500 | 500 | 833.0019 | +0.000110% | 0.001290 | +7.27% | no | no |
| low | NCO_lambda_25000 | 25,000 | 833.0085 | +0.000901% | 0.001289 | +7.28% | yes | yes |
| low | NCO_lambda_50000 | 50,000 | 859.4566 | +3.1760% | 0.000557 | +59.93% | yes | yes |
| low | NCO_lambda_100000 | 100,000 | 884.1763 | +6.1435% | 0.000195 | +86.00% | yes | yes |
| low | NCO_lambda_250000 | 250,000 | 906.5519 | +8.8296% | 0.000043 | +96.90% | yes | yes |
| low | NCO_lambda_500000 | 500,000 | 915.9127 | +9.9534% | 0.000016 | +98.88% | yes | yes |
| low | NCO_lambda_1000000 | 1,000,000 | 923.0556 | +10.8109% | 0.000005 | +99.64% | yes | yes |

**Dominated configurations.** A configuration is dominated when another
accepted configuration has no worse operating cost and no worse variance,
with at least one strict improvement. The `Dominated by` column names one
such dominator.

| Scenario | Dominated run | Lambda | Cost vs LP | Variance reduction | Dominated by |
|---|---|---|---|---|---|
| expected | NCO_lambda_1000 | 1,000 | +0.000012% | +77.10% | NCO_lambda_2500 |
| expected | NCO_lambda_500 | 500 | +0.000012% | +77.10% | NCO_lambda_1000 |
| expected | NCO_lambda_100 | 100 | +0.000057% | +76.99% | NCO_lambda_500 |
| expected | NCO_lambda_5000 | 5,000 | +0.000058% | +77.11% | NCO_lambda_2500 |
| high | NCO_lambda_100 | 100 | +0.000009% | +10.12% | NCO_lambda_1000 |
| high | NCO_lambda_500 | 500 | +0.000012% | +10.15% | NCO_lambda_1000 |
| low | NCO_lambda_1000 | 1,000 | +0.000104% | +7.27% | NCO_lambda_5000 |
| low | NCO_lambda_100 | 100 | +0.000105% | +7.26% | NCO_lambda_1000 |
| low | NCO_lambda_2500 | 2,500 | +0.000107% | +7.27% | NCO_lambda_5000 |
| low | NCO_lambda_500 | 500 | +0.000110% | +7.27% | NCO_lambda_1000 |

### B.4 Best lambda by selection criterion

| Scenario | Criterion | Selected run | Lambda | Cost vs LP | Variance reduction |
|---|---|---|---|---|---|
| low | A. Minimum additional operating cost | NCO_lambda_5000 | 5,000 | +0.000100% | +7.27% |
| low | B. Maximum warehouse variance reduction | NCO_lambda_1000000 | 1,000,000 | +10.8109% | +99.64% |
| low | C. Best balance with cost increase <= 0.1% | NCO_lambda_25000 | 25,000 | +0.000901% | +7.28% |
| low | D. Best balance with cost increase <= 0.5% | NCO_lambda_25000 | 25,000 | +0.000901% | +7.28% |
| low | E. Best overall Pareto trade-off (normalized knee) | NCO_lambda_50000 | 50,000 | +3.1760% | +59.93% |
| expected | A. Minimum additional operating cost | NCO_lambda_2500 | 2,500 | +0.000012% | +77.11% |
| expected | B. Maximum warehouse variance reduction | NCO_lambda_1000000 | 1,000,000 | +0.0811% | +99.99% |
| expected | C. Best balance with cost increase <= 0.1% | NCO_lambda_1000000 | 1,000,000 | +0.0811% | +99.99% |
| expected | D. Best balance with cost increase <= 0.5% | NCO_lambda_1000000 | 1,000,000 | +0.0811% | +99.99% |
| expected | E. Best overall Pareto trade-off (normalized knee) | NCO_lambda_2500 | 2,500 | +0.000012% | +77.11% |
| high | A. Minimum additional operating cost | NCO_lambda_1000 | 1,000 | +0.000009% | +10.15% |
| high | B. Maximum warehouse variance reduction | NCO_lambda_1000000 | 1,000,000 | +0.5181% | +99.90% |
| high | C. Best balance with cost increase <= 0.1% | NCO_lambda_25000 | 25,000 | +0.0926% | +65.91% |
| high | D. Best balance with cost increase <= 0.5% | NCO_lambda_500000 | 500,000 | +0.4929% | +99.67% |
| high | E. Best overall Pareto trade-off (normalized knee) | NCO_lambda_25000 | 25,000 | +0.0926% | +65.91% |

### B.5 Cost required to reach a balance target

This is the central result. For each scenario and target variance reduction,
the table gives the cheapest valid NCO configuration that reaches at least
that reduction. "Not achieved" means the 12-point lambda grid never reached
the target.

| Scenario | Target reduction | Achieved | Cheapest lambda | Required cost increase | Actual reduction |
|---|---|---|---|---|---|
| low | 5% | yes | 5,000 | +0.000100% | +7.27% |
| low | 10% | yes | 50,000 | +3.1760% | +59.93% |
| low | 25% | yes | 50,000 | +3.1760% | +59.93% |
| low | 50% | yes | 50,000 | +3.1760% | +59.93% |
| low | 75% | yes | 100,000 | +6.1435% | +86.00% |
| low | 90% | yes | 250,000 | +8.8296% | +96.90% |
| low | 95% | yes | 250,000 | +8.8296% | +96.90% |
| expected | 5% | yes | 2,500 | +0.000012% | +77.11% |
| expected | 10% | yes | 2,500 | +0.000012% | +77.11% |
| expected | 25% | yes | 2,500 | +0.000012% | +77.11% |
| expected | 50% | yes | 2,500 | +0.000012% | +77.11% |
| expected | 75% | yes | 2,500 | +0.000012% | +77.11% |
| expected | 90% | yes | 50,000 | +0.0455% | +96.42% |
| expected | 95% | yes | 50,000 | +0.0455% | +96.42% |
| high | 5% | yes | 1,000 | +0.000009% | +10.15% |
| high | 10% | yes | 1,000 | +0.000009% | +10.15% |
| high | 25% | yes | 10,000 | +0.0317% | +44.53% |
| high | 50% | yes | 25,000 | +0.0926% | +65.91% |
| high | 75% | yes | 50,000 | +0.1828% | +80.60% |
| high | 90% | yes | 100,000 | +0.3315% | +94.02% |
| high | 95% | yes | 250,000 | +0.4479% | +98.85% |

### B.6 Lambda performance across scenarios

| Lambda | Valid scenarios | Mean cost increase | Worst cost increase | Mean variance reduction | Worst variance reduction | Mean iterations | Mean time (s) |
|---|---|---|---|---|---|---|---|
| 100 | 3 | +0.000057% | +0.000105% | +31.46% | +7.26% | 71 | 1.94 |
| 500 | 3 | +0.000045% | +0.000110% | +31.51% | +7.27% | 65 | 1.87 |
| 1,000 | 3 | +0.000042% | +0.000104% | +31.51% | +7.27% | 74 | 1.95 |
| 2,500 | 3 | +0.000403% | +0.0011% | +32.87% | +7.27% | 63 | 1.76 |
| 5,000 | 3 | +0.0023% | +0.0069% | +35.43% | +7.27% | 62 | 1.73 |
| 10,000 | 3 | +0.0106% | +0.0317% | +42.97% | +7.27% | 62 | 1.74 |
| 25,000 | 3 | +0.0378% | +0.0926% | +53.63% | +7.28% | 62 | 1.82 |
| 50,000 | 3 | +1.1348% | +3.1760% | +78.99% | +59.93% | 78 | 2.24 |
| 100,000 | 3 | +2.1778% | +6.1435% | +92.88% | +86.00% | 81 | 2.48 |
| 250,000 | 3 | +3.1169% | +8.8296% | +98.51% | +96.90% | 129 | 3.95 |
| 500,000 | 3 | +3.5082% | +9.9534% | +99.50% | +98.88% | 141 | 4.13 |
| 1,000,000 | 3 | +3.8033% | +10.8109% | +99.84% | +99.64% | 203 | 6.19 |

### B.7 Feasibility and convergence

No run was rejected or failed. All 39 runs (36 NCO configurations and 3 LP baselines) converged and passed independent validation.

## C. Research findings

1. **Does NCO consistently improve warehouse balance?** NCO improves warehouse balance in every tested scenario, but not consistently at negligible cost. The best variance reductions are low +99.64%, expected +99.99%, and high +99.90%. In low demand the improvement is negligible at small cost and only becomes large when operating cost rises materially. So the direction is consistent; the cheap-improvement claim is not.

2. **Under which demand scenario is the improvement strongest?** The strongest balance improvement is in **expected demand**, where the grid reaches +99.99% variance reduction. This is a statement about the achievable reduction, not about it being cheap in that scenario.

3. **Under which scenario is balancing expensive?** Balancing is most expensive in **low demand**. Under the 0.1% cost cap, low demand achieves only +7.28%, while expected and high demand achieve +99.99% and +65.91% respectively. In low demand, large reductions require cost increases in the multi-percent range.

4. **Can substantial balancing improvement be achieved with negligible
   additional operating cost?** Yes for expected and high demand, no for low demand. Using the 0.1% operating-cost cap as 'negligible', expected demand reaches +99.99% and high demand reaches +65.91%. Low demand reaches only +7.28%. This difference is the central result of the study.

5. **Which lambda provides the best cost-balance trade-off?** The best trade-off is demand-dependent. The normalized-knee selection gives low: lambda 50,000 (+59.93% reduction for +3.1760% cost); expected: lambda 2,500 (+77.11% reduction for +0.000012% cost); high: lambda 25,000 (+65.91% reduction for +0.0926% cost). No single lambda is optimal by this criterion.

6. **Does one lambda work across all demand scenarios?** The following lambdas are on the NCO-only Pareto frontier in all three scenarios: 10,000, 25,000, 50,000, 100,000, 250,000, 500,000, 1,000,000. However, Pareto membership does not imply the same cost/balance outcome, so a single lambda is not equally good everywhere.

7. **What happens when lambda becomes excessively large?** As lambda becomes excessively large (lambda = 1,000,000), variance approaches zero but operating cost rises and marginal returns fall. At that lambda, cost increases are low +10.8109%, expected +0.0811%, high +0.5181%, while variance reduction is already near saturation. Iteration counts also tend to rise at the largest weights.

8. **Does the result justify a demand-dependent optimization strategy?**
   Yes, the results justify testing a demand-dependent strategy. The cost of a given balance improvement differs by an order of magnitude across scenarios, and the preferred lambda under the 0.1% cost cap is not the same everywhere (low 25,000, expected 1,000,000, high 25,000). That supports selecting lambda per demand regime (or per forecast uncertainty regime) as a hypothesis, but it does not prove that such a policy is optimal out of sample.

## D. Limitations

- One network configuration; conclusions may not transfer to other
  topologies, capacities or cost structures.
- An eight-day optimization horizon; longer horizons may change both the
  cost and the balance trade-off.
- Synthetic/constructed supply-chain assumptions and deterministic demand
  columns.
- Demand scenarios are derived from point forecasts plus residual
  quantiles, not from a full stochastic or scenario-tree model.
- NCO is a local trust-constr solve warm-started at the LP optimum; results
  may depend on the warm start and on solver tolerances.
- The lambda grid is finite and selected in-sample; finer grids or
  out-of-sample tuning could shift the recommended weights.
- Cross-warehouse utilization variance measures balance, not service
  fairness, customer welfare or risk.
- No out-of-sample, rolling-horizon or stress-test validation was performed.
- No literature review was conducted as part of this experiment.

## E. Research contribution

The defensible contribution is a **demand-regime-aware, Pareto-based selection of the variance regularization weight**. The experiment quantifies the operating-cost price of a given warehouse-balance improvement and shows that the price is strongly scenario-dependent: cheap in expected/high demand and expensive in low demand. This is a characterization of a trade-off, not a claim that NCO beats LP on cost. No literature review was performed in this experiment, so novelty relative to published work is not claimed.

### Reproducibility note

All points in every plot come from `valid_results.csv`; rejected runs never
enter the Pareto computation or the plots. The Pareto flags were
independently recomputed during the run; the verification reported
0 discrepancy/discrepancies.

## F. Output files

- `raw_results/raw_results.csv`, `raw_results/valid_results.csv`,
  `raw_results/rejected_runs.csv`
- `raw_results/warehouse_utilization_daily.csv`
- `tables/scenario_summary.csv`, `tables/pareto_optimal.csv`,
  `tables/best_configurations.csv`, `tables/lambda_sensitivity.csv`,
  `tables/lambda_aggregate.csv`, `tables/cost_for_balance_targets.csv`,
  `tables/warehouse_utilization.csv`, `tables/gradient_checks.csv`
- `plots/*.png`
- `metadata.json`, `logs/*.log`
