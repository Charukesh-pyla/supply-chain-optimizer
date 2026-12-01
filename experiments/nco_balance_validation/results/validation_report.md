# Cross-Scenario Validation of Warehouse Load-Balancing NCO

## 1. Purpose and setup

This experiment tests the claim: **improving warehouse load balance while keeping the operating-cost increase very small**. It does not test whether NCO beats LP on operating cost.

- Demand scenarios: low, expected, high
- Optimization horizon: 8 days for every scenario
- NCO objective: operating cost + weight × mean cross-warehouse utilization variance
- Weights: 1000, 10000, 100000, 1e+06
- Warm start: feasible LP solution for every NCO run
- Target utilization for reporting only: 0.45
- Maximum iterations: 1000; tolerance: 1e-06
- Acceptance requires solver convergence and independent validation of finite/non-negative variables, inventory balance, demand balance, warehouse capacity, supplier capacity and procurement horizon.

The same `data` object is passed to LP and all NCO runs within a scenario. The fingerprints below hash demand, initial inventory, lead times, warehouse capacities, supplier capacities and dates, so identical hashes confirm identical demand, constraints and horizon within a scenario.

| Scenario | Total demand | Data fingerprint | Horizon |
|---|---|---|---|
| low | 1,916.0088 | `1600e5e1f15849f2...` | 8 |
| expected | 3,617.6155 | `679cdb0577375b57...` | 8 |
| high | 6,088.0585 | `375b04f44677e290...` | 8 |

## 2. Objective gradient verification

The analytical gradient was checked against central finite differences at the LP solution for every scenario and every weight. Each check samples every decision-variable array.

| Scenario | Weight | Checks | Max rel. error | Tolerance | Result |
|---|---|---|---|---|---|
| low | 1000 | 20 | 7.709e-08 | 1.0e-04 | PASS |
| low | 10000 | 20 | 6.928e-08 | 1.0e-04 | PASS |
| low | 100000 | 20 | 6.512e-08 | 1.0e-04 | PASS |
| low | 1e+06 | 20 | 2.539e-07 | 1.0e-04 | PASS |
| expected | 1000 | 20 | 2.126e-07 | 1.0e-04 | PASS |
| expected | 10000 | 20 | 1.706e-07 | 1.0e-04 | PASS |
| expected | 100000 | 20 | 1.515e-07 | 1.0e-04 | PASS |
| expected | 1e+06 | 20 | 2.008e-07 | 1.0e-04 | PASS |
| high | 1000 | 20 | 7.637e-07 | 1.0e-04 | PASS |
| high | 10000 | 20 | 6.190e-07 | 1.0e-04 | PASS |
| high | 100000 | 20 | 8.878e-07 | 1.0e-04 | PASS |
| high | 1e+06 | 20 | 1.480e-06 | 1.0e-04 | PASS |

## 3.1 Scenario: low

| Run | Status | Operating cost | Cost vs LP | Variance | Variance reduction | Util. MAE vs 45% | Shortage | Fulfilment | Iter | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| LP baseline | accepted | 833.0009 | +0.0000% | 0.001391 | +0.00% | 0.129450 | 0.000000 | 100.0000% | 198 | 0.01 |
| NCO balance w=1000 | accepted | 833.0018 | +0.0001% | 0.001290 | +7.27% | 0.129049 | 0.000012 | 100.0000% | 61 | 1.95 |
| NCO balance w=10000 | accepted | 833.0018 | +0.0001% | 0.001290 | +7.27% | 0.129049 | 0.000012 | 100.0000% | 63 | 2.07 |
| NCO balance w=100000 | accepted | 884.1763 | +6.1435% | 0.000195 | +86.00% | 0.125946 | 0.000003 | 100.0000% | 81 | 2.77 |
| NCO balance w=1e+06 | accepted | 923.0556 | +10.8109% | 0.000005 | +99.64% | 0.124779 | 0.000003 | 100.0000% | 154 | 4.69 |

Rejected or failed runs: None.

## 3.2 Scenario: expected

| Run | Status | Operating cost | Cost vs LP | Variance | Variance reduction | Util. MAE vs 45% | Shortage | Fulfilment | Iter | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| LP baseline | accepted | 2,240.1238 | +0.0000% | 0.000198 | +0.00% | 0.244064 | 0.000000 | 100.0000% | 490 | 0.01 |
| NCO balance w=1000 | accepted | 2,240.1241 | +0.0000% | 0.000045 | +77.10% | 0.243555 | 0.000012 | 100.0000% | 107 | 2.93 |
| NCO balance w=10000 | accepted | 2,240.1251 | +0.0001% | 0.000045 | +77.11% | 0.243555 | 0.000062 | 100.0000% | 76 | 2.29 |
| NCO balance w=100000 | accepted | 2,241.4315 | +0.0584% | 0.000003 | +98.60% | 0.242185 | 0.000013 | 100.0000% | 66 | 2.39 |
| NCO balance w=1e+06 | accepted | 2,241.9397 | +0.0811% | 0.000000 | +99.99% | 0.241653 | 0.000024 | 100.0000% | 269 | 7.38 |

Rejected or failed runs: None.

## 3.3 Scenario: high

| Run | Status | Operating cost | Cost vs LP | Variance | Variance reduction | Util. MAE vs 45% | Shortage | Fulfilment | Iter | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| LP baseline | accepted | 14,865.5699 | +0.0000% | 0.002443 | +0.00% | 0.296589 | 0.000000 | 100.0000% | 754 | 0.02 |
| NCO balance w=1000 | accepted | 14,865.5713 | +0.0000% | 0.002195 | +10.15% | 0.296076 | 0.000090 | 100.0000% | 53 | 1.74 |
| NCO balance w=10000 | accepted | 14,870.2870 | +0.0317% | 0.001355 | +44.53% | 0.290816 | 0.000090 | 100.0000% | 48 | 1.48 |
| NCO balance w=100000 | accepted | 14,914.8543 | +0.3315% | 0.000146 | +94.02% | 0.285912 | 0.000090 | 100.0000% | 97 | 3.19 |
| NCO balance w=1e+06 | accepted | 14,942.5846 | +0.5181% | 0.000003 | +99.90% | 0.286653 | 0.000091 | 100.0000% | 186 | 8.52 |

Rejected or failed runs: None.

## 4. Individual warehouse utilization

Values are averages over the eight days. The last column measures spread from the daily cross-warehouse mean; the penalty targets this quantity.

| Scenario | Run | Warehouse | Mean util. | Min util. | Max util. | MAE vs 45% | Cross-warehouse MAE |
|---|---|---|---|---|---|---|---|
| low | LP baseline | WH_A | 0.348736 | 0.238290 | 0.432942 | 0.101264 | 0.028186 |
| low | LP baseline | WH_B | 0.336187 | 0.222548 | 0.429626 | 0.113813 | 0.016019 |
| low | LP baseline | WH_C | 0.276728 | 0.093876 | 0.412824 | 0.173272 | 0.043822 |
| low | NCO balance w=1000 | WH_A | 0.348736 | 0.238290 | 0.432942 | 0.101264 | 0.027785 |
| low | NCO balance w=1000 | WH_B | 0.331376 | 0.222548 | 0.421836 | 0.118624 | 0.014373 |
| low | NCO balance w=1000 | WH_C | 0.282741 | 0.093876 | 0.422561 | 0.167259 | 0.038210 |
| low | NCO balance w=10000 | WH_A | 0.348736 | 0.238290 | 0.432942 | 0.101264 | 0.027785 |
| low | NCO balance w=10000 | WH_B | 0.331374 | 0.222548 | 0.421804 | 0.118626 | 0.014375 |
| low | NCO balance w=10000 | WH_C | 0.282744 | 0.093876 | 0.422602 | 0.167256 | 0.038207 |
| low | NCO balance w=100000 | WH_A | 0.332904 | 0.218865 | 0.426472 | 0.117096 | 0.008850 |
| low | NCO balance w=100000 | WH_B | 0.325804 | 0.203424 | 0.426472 | 0.124196 | 0.003617 |
| low | NCO balance w=100000 | WH_C | 0.313454 | 0.146918 | 0.426472 | 0.136546 | 0.010600 |
| low | NCO balance w=1e+06 | WH_A | 0.326106 | 0.200390 | 0.426472 | 0.123894 | 0.000885 |
| low | NCO balance w=1e+06 | WH_B | 0.325396 | 0.195028 | 0.426472 | 0.124604 | 0.000203 |
| low | NCO balance w=1e+06 | WH_C | 0.324161 | 0.185125 | 0.426472 | 0.125839 | 0.001060 |
| expected | LP baseline | WH_A | 0.217216 | 0.000000 | 0.397304 | 0.232784 | 0.012880 |
| expected | LP baseline | WH_B | 0.197023 | 0.000000 | 0.397349 | 0.252977 | 0.009330 |
| expected | LP baseline | WH_C | 0.203571 | 0.000000 | 0.407215 | 0.246429 | 0.008938 |
| expected | NCO balance w=1000 | WH_A | 0.208574 | 0.000000 | 0.399991 | 0.241426 | 0.002145 |
| expected | NCO balance w=1000 | WH_B | 0.208209 | 0.000000 | 0.399956 | 0.241791 | 0.001773 |
| expected | NCO balance w=1000 | WH_C | 0.202550 | 0.000000 | 0.399926 | 0.247450 | 0.003912 |
| expected | NCO balance w=10000 | WH_A | 0.208568 | 0.000000 | 0.399959 | 0.241432 | 0.002125 |
| expected | NCO balance w=10000 | WH_B | 0.208215 | 0.000000 | 0.399965 | 0.241785 | 0.001770 |
| expected | NCO balance w=10000 | WH_C | 0.202553 | 0.000000 | 0.399962 | 0.247447 | 0.003893 |
| expected | NCO balance w=100000 | WH_A | 0.208456 | 0.000000 | 0.399962 | 0.241544 | 0.000641 |
| expected | NCO balance w=100000 | WH_B | 0.208349 | 0.000000 | 0.399962 | 0.241651 | 0.000534 |
| expected | NCO balance w=100000 | WH_C | 0.206639 | 0.000000 | 0.399962 | 0.243361 | 0.001175 |
| expected | NCO balance w=1e+06 | WH_A | 0.208412 | 0.000000 | 0.399962 | 0.241588 | 0.000065 |
| expected | NCO balance w=1e+06 | WH_B | 0.208401 | 0.000000 | 0.399962 | 0.241599 | 0.000055 |
| expected | NCO balance w=1e+06 | WH_C | 0.208227 | 0.000000 | 0.399962 | 0.241773 | 0.000120 |
| high | LP baseline | WH_A | 0.189328 | 0.000000 | 0.380667 | 0.260672 | 0.035917 |
| high | LP baseline | WH_B | 0.174257 | 0.000000 | 0.370730 | 0.275743 | 0.021210 |
| high | LP baseline | WH_C | 0.096648 | 0.000000 | 0.314094 | 0.353352 | 0.056763 |
| high | NCO balance w=1000 | WH_A | 0.186786 | 0.000000 | 0.376895 | 0.263214 | 0.032862 |
| high | NCO balance w=1000 | WH_B | 0.173187 | 0.000000 | 0.373480 | 0.276813 | 0.020529 |
| high | NCO balance w=1000 | WH_C | 0.101800 | 0.000000 | 0.316314 | 0.348200 | 0.052125 |
| high | NCO balance w=10000 | WH_A | 0.186786 | 0.000000 | 0.376967 | 0.263214 | 0.027601 |
| high | NCO balance w=10000 | WH_B | 0.173183 | 0.000000 | 0.373394 | 0.276817 | 0.015270 |
| high | NCO balance w=10000 | WH_C | 0.117584 | 0.000000 | 0.316315 | 0.332416 | 0.041600 |
| high | NCO balance w=100000 | WH_A | 0.175426 | 0.000000 | 0.361780 | 0.274574 | 0.011338 |
| high | NCO balance w=100000 | WH_B | 0.162287 | 0.000000 | 0.360370 | 0.287713 | 0.003286 |
| high | NCO balance w=100000 | WH_C | 0.154552 | 0.000000 | 0.355376 | 0.295448 | 0.009536 |
| high | NCO balance w=1e+06 | WH_A | 0.164439 | 0.000000 | 0.359904 | 0.285561 | 0.001248 |
| high | NCO balance w=1e+06 | WH_B | 0.163327 | 0.000000 | 0.359842 | 0.286673 | 0.000358 |
| high | NCO balance w=1e+06 | WH_C | 0.162275 | 0.000000 | 0.358849 | 0.287725 | 0.001072 |

## 5. Convergence and independent constraint validation

All violation figures are from independently recomputed residuals. Values near 1e-14 are floating-point noise, not constraint breaches.

| Scenario | Run | Converged | Max eq. violation | Max ineq. violation | Min variable | Solver feasibility | Status |
|---|---|---|---|---|---|---|---|
| low | LP baseline | PASS | 2.842e-14 | 0.000e+00 | 0.000e+00 | N/A | accepted |
| low | NCO balance w=1000 | PASS | 1.608e-11 | 0.000e+00 | -5.318e-08 | PASS | accepted |
| low | NCO balance w=10000 | PASS | 1.647e-11 | 0.000e+00 | -5.185e-08 | PASS | accepted |
| low | NCO balance w=100000 | PASS | 7.105e-14 | 0.000e+00 | -1.889e-13 | PASS | accepted |
| low | NCO balance w=1e+06 | PASS | 1.243e-13 | 0.000e+00 | -2.801e-16 | PASS | accepted |
| expected | LP baseline | PASS | 2.842e-14 | 0.000e+00 | 0.000e+00 | N/A | accepted |
| expected | NCO balance w=1000 | PASS | 4.263e-14 | 0.000e+00 | -5.217e-14 | PASS | accepted |
| expected | NCO balance w=10000 | PASS | 5.684e-14 | 0.000e+00 | -7.986e-14 | PASS | accepted |
| expected | NCO balance w=100000 | PASS | 5.684e-14 | 0.000e+00 | -6.326e-15 | PASS | accepted |
| expected | NCO balance w=1e+06 | PASS | 2.061e-13 | 0.000e+00 | -4.909e-19 | PASS | accepted |
| high | LP baseline | PASS | 2.842e-14 | 2.842e-14 | 0.000e+00 | N/A | accepted |
| high | NCO balance w=1000 | PASS | 4.974e-14 | 0.000e+00 | 0.000e+00 | PASS | accepted |
| high | NCO balance w=10000 | PASS | 4.263e-14 | 0.000e+00 | 0.000e+00 | PASS | accepted |
| high | NCO balance w=100000 | PASS | 4.974e-14 | 0.000e+00 | 0.000e+00 | PASS | accepted |
| high | NCO balance w=1e+06 | PASS | 4.263e-14 | 0.000e+00 | 0.000e+00 | PASS | accepted |

## 6. Cost-versus-balance trade-off by scenario

Qualifying threshold: variance reduction ≥ 10% with operating-cost increase ≤ 0.1% and no material extra shortage (≤ 0.001 units).

| Scenario | Weight | Cost vs LP | Variance reduction | Util. MAE change | Shortage | Qualifies |
|---|---|---|---|---|---|---|
| low | 1000 | +0.0001% | +7.27% | -0.31% | 0.000012 | no |
| low | 10000 | +0.0001% | +7.27% | -0.31% | 0.000012 | no |
| low | 100000 | +6.1435% | +86.00% | -2.71% | 0.000003 | no |
| low | 1e+06 | +10.8109% | +99.64% | -3.61% | 0.000003 | no |
| expected | 1000 | +0.0000% | +77.10% | -0.21% | 0.000012 | yes |
| expected | 10000 | +0.0001% | +77.11% | -0.21% | 0.000062 | yes |
| expected | 100000 | +0.0584% | +98.60% | -0.77% | 0.000013 | yes |
| expected | 1e+06 | +0.0811% | +99.99% | -0.99% | 0.000024 | yes |
| high | 1000 | +0.0000% | +10.15% | -0.17% | 0.000090 | yes |
| high | 10000 | +0.0317% | +44.53% | -1.95% | 0.000090 | yes |
| high | 100000 | +0.3315% | +94.02% | -3.60% | 0.000090 | no |
| high | 1e+06 | +0.5181% | +99.90% | -3.35% | 0.000091 | no |

### Robustness across scenarios

| Weight | Scenarios run | Scenarios qualifying | Mean cost increase | Worst cost increase | Mean variance reduction |
|---|---|---|---|---|---|
| 1000 | 3 | 2 | +0.0000% | +0.0001% | +31.51% |
| 10000 | 3 | 2 | +0.0106% | +0.0317% | +42.97% |
| 100000 | 3 | 1 | +2.1778% | +6.1435% | +92.88% |
| 1e+06 | 3 | 1 | +3.8033% | +10.8109% | +99.84% |

## 7. Final analysis

**1. Does NCO consistently improve warehouse balance across all three scenarios?** Partially. Every scenario has at least one valid run with lower cross-warehouse variance than LP, but the improvement is not large enough at an acceptable cost in every scenario: low (0 qualifying weights), expected (4 qualifying weights), high (2 qualifying weights). The direction is consistent; the magnitude is not.

**2. Which weight gives the best cost/balance trade-off?** Weight 10000 gives the best measured balance between operating cost and variance among weights that stay under the 0.1% cost cap in every scenario. Its mean operating-cost increase is +0.0106% (worst case +0.0317%), with mean variance reduction +42.97%. It meets the ≥10% reduction threshold in 2 of 3 scenarios. Lower weights are cheaper but deliver less balance; higher weights breach the cost cap in at least one scenario. This is a trade-off choice, not a universal optimum.

**3. Is the improvement meaningful compared with LP?** The improvement is meaningful only in the balance dimension. Across all valid NCO runs the operating cost change ranges from +0.000009% to +10.810875% versus LP; no run lowered operating cost below LP, which is expected because LP is optimal for the unchanged linear cost model. The claim that NCO is 'better than LP' overall is not supported. The narrower claim about warehouse balance must be judged per scenario using the threshold table.

**4. Does this support a credible research contribution?** The evidence supports only a conditional contribution. The direction of the balance effect is consistent, but the pre-defined magnitude/cost threshold is not met in every scenario. Any claim should be explicitly scoped to the scenarios where the threshold is met, with the trade-off reported rather than hidden.

**5. Limitations.** Limitations: one fixed network and cost configuration; an 8-day optimization horizon; a single deterministic realization per demand scenario; LP-derived local warm starts; no out-of-sample or rolling-horizon test; in-sample weight selection over a coarse grid; the variance metric measures cross-warehouse spread, not service fairness or downstream customer impact; reported fulfilment rates are rounded to 100% in some runs despite sub-0.01-unit numerical shortage residue; and solver termination tolerances may leave small optimality gaps.

No conclusion here should be read as an overall superiority claim for NCO over LP. The evaluated quantity is a cost-versus-balance trade-off on a secondary objective.

## 8. Output files

- `validation_results_all.csv`, `validation_results_valid.csv`
- `scenario_summary.csv`
- `warehouse_utilization.csv`
- `validation_metadata.json`
- `<scenario>/all_runs.csv`, `<scenario>/valid_runs.csv`, `<scenario>/warehouse_utilization.csv`
- `<scenario>/lp_solver.log`, `<scenario>/nco_w*_solver.log`, `<scenario>/gradient_checks.log`
