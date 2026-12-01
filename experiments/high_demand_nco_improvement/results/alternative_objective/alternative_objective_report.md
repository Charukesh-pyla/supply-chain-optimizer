# Part 2: Alternative Warehouse Load-Balancing Objective

## Setup

- Demand scenario: `high`
- Horizon: 8 days
- Total high-demand units: 6,088.0585
- Target utilization for reporting: 0.45
- Maximum iterations: 1000
- Solver tolerance: 1e-06
- NCO warm start: feasible LP solution
- Alternative weights: 1000, 10000, 100000, 1e+06

The existing objective was **not** replaced. The production objective remains
`operating costs + lambda * sum((utilization^2 - 0.45^2)^2)`.

The experimental alternative objective is:

`operating costs + weight * mean_t Var_w(utilization[w, t])`

where `utilization[w, t] = sum_p inventory[w, p, t] / capacity[w]`.
It penalizes imbalance across warehouses, not deviation from 0.45.

The weights were chosen after measuring the LP variance scale: the LP mean
daily cross-warehouse variance is about
0.002443, so the four weights
correspond to penalties of roughly 2.4, 24.4, 244 and 2443 units.

## Combined comparison (valid runs)

| Run | Regularizer | Weight | Operating cost | Shortage | Fulfilment % | Util. MAE vs 45% | Reg. penalty | Runtime (s) | Iterations |
|---|---|---|---|---|---|---|---|---|---|
| LP baseline | none (LP) | 0 | 14,865.5699 | 0.000000 | 100.0000 | 0.296589 | 0.000000 | 0.02 | 754 |
| NCO target-dev w=10 | target_deviation | 10 | 14,865.5713 | 0.000092 | 100.0000 | 0.296934 | 6.858590 | 7.07 | 63 |
| NCO target-dev w=100 | target_deviation | 100 | 14,865.5779 | 0.000511 | 100.0000 | 0.296934 | 68.585385 | 5.87 | 60 |
| NCO target-dev w=1000 | target_deviation | 1000 | 14,903.6614 | 0.000467 | 100.0000 | 0.269711 | 601.214913 | 6.11 | 72 |
| NCO target-dev w=10000 | target_deviation | 10000 | 15,484.8756 | 70.178068 | 98.8473 | 0.203953 | 4,324.456196 | 9.50 | 179 |
| NCO load-balance w=1000 | cross_warehouse_variance | 1000 | 14,865.5713 | 0.000090 | 100.0000 | 0.296076 | 2.195133 | 1.39 | 53 |
| NCO load-balance w=10000 | cross_warehouse_variance | 10000 | 14,870.2870 | 0.000090 | 100.0000 | 0.290816 | 13.550768 | 1.48 | 48 |
| NCO load-balance w=100000 | cross_warehouse_variance | 100000 | 14,914.8543 | 0.000090 | 100.0000 | 0.285912 | 14.600016 | 2.87 | 97 |
| NCO load-balance w=1e+06 | cross_warehouse_variance | 1e+06 | 14,942.5846 | 0.000091 | 100.0000 | 0.286653 | 2.522377 | 7.99 | 186 |

## Trade-off versus LP

A run is marked as a meaningful improvement only if it is valid and either:

- reduces operating cost by at least 0.1% versus LP, or
- reduces cross-warehouse variance by at least 10% versus LP while increasing
  operating cost by no more than 0.1% and without material shortage.

| Run | Weight | Operating cost change % | Util. MAE change % | Variance change % | Shortage change | Meaningful? |
|---|---|---|---|---|---|---|
| NCO load-balance w=1000 | 1000 | +0.000009 | -0.172948 | -10.149570 | +0.000090 | yes |
| NCO load-balance w=10000 | 10000 | +0.031732 | -1.946552 | -44.534455 | +0.000090 | yes |
| NCO load-balance w=100000 | 100000 | +0.331534 | -3.600018 | -94.023971 | +0.000090 | no |
| NCO load-balance w=1e+06 | 1e+06 | +0.518074 | -3.350072 | -99.896755 | +0.000091 | no |

## Rejected or failed alternative runs

None of the alternative-objective runs was rejected or failed.

## Conclusion

The best alternative-objective run by operating cost is **NCO load-balance w=1000** (weight 1000). It has operating cost 14,865.5713, shortage 0.000090, utilization MAE 0.296076, mean cross-warehouse variance 0.002195, and regularization penalty 2.195133. The LP baseline operating cost is 14,865.5699 and its mean cross-warehouse variance is 0.002443. The measured trade-off is reported above; no claim of NCO superiority is made unless it is directly supported by these numbers.
