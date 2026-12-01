# Part 1: High-Demand Lambda Sensitivity

## Setup

- Demand scenario: `high`
- Horizon: 8 days
- Total high-demand units: 6,088.0585
- Target utilization: 0.45
- Maximum iterations: 1000
- Solver tolerance: 1e-06
- NCO warm start: feasible LP solution
- Lambda values: 10, 100, 1000, 10000

The existing objective is unchanged: operating costs plus
`lambda * sum((utilization^2 - target^2)^2)`.

## Results (valid runs only)

| Run | Regularizer | Weight | Operating cost | Shortage | Fulfilment % | Util. MAE vs 45% | Reg. penalty | Runtime (s) | Iterations |
|---|---|---|---|---|---|---|---|---|---|
| LP baseline | none (LP) | 0 | 14,865.5699 | 0.000000 | 100.0000 | 0.296589 | 0.000000 | 0.03 | 754 |
| NCO target-dev w=10 | target_deviation | 10 | 14,865.5713 | 0.000092 | 100.0000 | 0.296934 | 6.858590 | 7.07 | 63 |
| NCO target-dev w=100 | target_deviation | 100 | 14,865.5779 | 0.000511 | 100.0000 | 0.296934 | 68.585385 | 5.87 | 60 |
| NCO target-dev w=1000 | target_deviation | 1000 | 14,903.6614 | 0.000467 | 100.0000 | 0.269711 | 601.214913 | 6.11 | 72 |
| NCO target-dev w=10000 | target_deviation | 10000 | 15,484.8756 | 70.178068 | 98.8473 | 0.203953 | 4,324.456196 | 9.50 | 179 |

## Improvement test

A run is counted as a meaningful improvement if it is valid and either:

- reduces operating cost by at least 0.1% versus LP, or
- reduces utilization MAE by at least 10% versus LP while increasing
  operating cost by no more than 0.1%.

| Run | Weight | Operating cost change % | Util. MAE change % | Regularizer penalty | Meaningful? |
|---|---|---|---|---|---|
| NCO target-dev w=10 | 10 | +0.000010 | +0.116461 | 6.858590 | no |
| NCO target-dev w=100 | 100 | +0.000054 | +0.116490 | 68.585385 | no |
| NCO target-dev w=1000 | 1000 | +0.256240 | -9.062369 | 601.214913 | no |
| NCO target-dev w=10000 | 10000 | +4.166041 | -31.233869 | 4,324.456196 | no |

## Decision

No existing-objective NCO run met the pre-defined meaningful-improvement threshold. The existing objective is therefore not a meaningful improvement over LP in this high-demand setting, so the alternative load-balancing objective is justified for a separate test.

## Rejected or failed runs

None of the lambda runs was rejected or failed.

## Output files

- `lambda_sensitivity_all.csv`
- `lambda_sensitivity_valid.csv`
- `warehouse_utilization.csv`
- `lambda_sensitivity_metadata.json`
- `lambda_sensitivity_report.md`
- `nco_lambda_*_solver.log`
