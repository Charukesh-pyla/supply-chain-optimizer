# Non-Convex Optimization for Multi-Warehouse Supply Chain Management

**Primary NCO experiment:** multi-weight quartic target-utilization study  
**Artifacts:** `artifacts/quartic_study/`  
**Source script:** `experiments/quartic_study/run_quartic_study.py`  
**Report generator:** `experiments/quartic_study/build_report.py`  
**Separate convex benchmark:** the 39-run Pareto experiment in `experiments/nco_pareto_analysis/`  
**Reproducibility:** `reports/reproducibility_guide.md`

> All numerical tables below are generated from the CSV/JSON artifacts. The quartic model is solved with a local non-convex solver. No result in this report is a global-optimality claim.

## 1. Introduction and motivation

Multi-warehouse supply chains must trade off operating cost against how intensively each warehouse is used. Three models are studied on identical inputs:

1. **Linear programming (LP):** minimises operating cost with no utilization regularizer and provides the cost benchmark.
2. **Convex variance model:** adds `lambda * mean_t Var_w(utilization[w, t])` and encourages warehouses to share utilization evenly.
3. **Quartic model:** adds `w * sum_{w,t} (utilization[w, t]^2 - tau^2)^2` with target `tau = 0.45`. It penalizes deviation from an absolute utilization level rather than imbalance between warehouses.

The quartic objective is the central NCO contribution because it is genuinely non-convex. The convex variance model is retained as a separately labeled benchmark. The existing 39-run convex Pareto experiment is preserved unchanged and is not mixed with the quartic weight sweep.

## 2. Mathematical formulation

The decision variables are procurement `q[s,w,p,t]`, shipments `x[w,r,p,t]`, warehouse inventory `I[w,p,t]`, and shortage `s[r,p,t]` over an 8-day horizon.

The operating cost is

\[
C(q,x,I,s) = \text{procurement} + \text{inbound transport} + \text{outbound transport} + \text{holding} + \text{shortage}.
\]

The constraints are unchanged from the production model:

- Inventory balance: `I[w,p,t] = I[w,p,t-1] + arrivals[w,p,t] - sum_r x[w,r,p,t]`.
- Demand balance: `sum_w x[w,r,p,t] + s[r,p,t] = demand[t,r,p]`.
- Warehouse capacity: `sum_p I[w,p,t] <= capacity[w]`.
- Supplier daily capacity: `sum_{w,p} q[s,w,p,t] <= supplier_capacity[s]`.
- Non-negativity of all decision variables.
- Procurement that cannot arrive within the horizon is fixed to zero.

Warehouse utilization is

\[
u_{w,t} = \frac{\sum_p I_{w,p,t}}{\text{capacity}_w}.
\]

The quartic regularizer and the quartic objective are

\[
R(u) = (u^2 - \tau^2)^2, \qquad \tau = 0.45,
\]

\[
J_w(q,x,I,s) = C(q,x,I,s) + w \sum_{w,t} R(u_{w,t}).
\]

The convex variance benchmark instead uses

\[
J_\lambda = C(q,x,I,s) + \lambda \, \text{mean}_t \text{Var}_w(u_{w,t}).
\]

## 3. Non-convexity derivation

The first and second derivatives of the quartic penalty are

\[
R'(u) = 4u(u^2 - \tau^2),
\]

\[
R''(u) = 12u^2 - 4\tau^2.
\]

`R''(u) < 0` when

\[
0 \leq u < \frac{\tau}{\sqrt{3}}.
\]

For `tau = 0.45`, the non-convex interval ends at approximately `0.259808`. The Hessian of the sum of quartic terms is indefinite on that interval, so the quartic objective is genuinely non-convex over part of the feasible utilization domain. By contrast, the variance penalty is convex for `lambda >= 0` because it is a sum of squared deviations from a daily mean.

## 4. Experimental setup and datasets

The experiment uses the project's bundled M5-derived demand forecasts and synthetic network parameters (3 suppliers, 3 warehouses, 4 stores, 8 products, 8-day horizon). The network parameters are synthetic assumptions, not real Walmart data.

| Scenario | Demand column | Total demand | Fingerprint |
|---|---|---|---|
| low | `demand_low` | 1,916.008847 | `c7c25fb77e2917f2...` |
| expected | `demand_expected` | 3,617.615455 | `3233d6ee075522b7...` |
| high | `demand_high` | 6,088.058549 | `7758e886a43f6e12...` |

All three models use the same scenario inputs. The input fingerprints match the existing 39-run experiment, and the fresh LP and selected-variance solves reproduce the saved 39-run values (`cross-checks all pass: True`).

## 5. Demand scenarios and weight selection

The three demand scenarios are low, expected, and high. The quartic weight grid is

`1, 10, 100, 1000, 10000, 100000`.

At weight 1 the summed quartic penalty is O(1), which is below 0.1% of the 833-14,866 operating-cost range, so the regularizer is negligible. At weight 100,000 it is large enough to dominate operating cost. The decade grid 1, 10, 100, 1,000, 10,000, 100,000 spans this transition.

The grid is applied to every scenario and to both starting points. The observed aggregate behavior is:

| Weight | Runs | Feasible | Converged | Accepted | Mean accepted operating cost | Mean accepted target MAE |
|---|---|---|---|---|---|---|
| 1 | 6 | 5 | 5 | 5 | 4,202.364 | 0.207236 |
| 10 | 6 | 5 | 4 | 4 | 1,536.563 | 0.184779 |
| 100 | 6 | 6 | 3 | 3 | 1,771.083 | 0.203378 |
| 1000 | 6 | 6 | 4 | 4 | 5,063.129 | 0.211112 |
| 10000 | 6 | 6 | 6 | 6 | 6,345.191 | 0.178110 |
| 100000 | 6 | 3 | 2 | 2 | 17,125.997 | 0.016043 |

## 6. Initialization strategies

Every quartic solve is repeated from two independently constructed feasible starting points:

- **LP warm start:** the LP optimum, which is feasible for the shared constraints.
- **Greedy feasible start:** built by `create_initial_solution`, which orders nothing, ships from initial inventory, and records shortage for unmet demand. It satisfies inventory balance, demand balance, warehouse capacity, and supplier capacity before optimization. It is not a copy of the LP solution.

| Scenario | Initialization | Feasible before optimization | Initial objective at weight 1 |
|---|---|---|---|
| low | Greedy feasible start | yes | 833.288 |
| low | LP warm start | yes | 833.268 |
| expected | Greedy feasible start | yes | 3,677.121 |
| expected | LP warm start | yes | 2,240.673 |
| high | Greedy feasible start | yes | 28,339.469 |
| high | LP warm start | yes | 14,866.258 |

## 7. Solver and convergence criteria

- Solver: SciPy `trust-constr` with a BFGS Hessian approximation, `gtol = xtol = 1e-06`, and `maxiter = 1000`.
- Feasibility tolerance: `1e-06` for equality residuals, inequality residuals, and non-negativity.
- Independent first-order optimality threshold: `0.0001`. The residual is computed by projecting the objective gradient onto the null space of the active constraint Jacobian.
- Active-set tolerance for the optimality check: `0.001`.

A run is **feasible** only when every independent constraint check passes. A run is **converged** only when the solver reports success and the independent first-order residual is within the documented threshold. A feasible but unconverged run is not reported as converged. Failed and unconverged runs are preserved.

## 8. Multi-weight experiment results

The table reports, for each scenario and weight, the counts of feasible, converged, and accepted runs and the best accepted run's metrics. The best run is the accepted run with the lowest total objective; if no run is accepted, the best feasible run is used.

| Scenario | Weight | Runs | Feasible | Converged | Accepted | Best init | Operating cost | Total objective | Target MAE | Variance |
|---|---|---|---|---|---|---|---|---|---|---|
| low | 1 | 2 | 2 | 2 | 2 | lp_warm_start | 833.001 | 833.266 | 0.128966 | 1.293104e-03 |
| low | 10 | 2 | 2 | 2 | 2 | lp_warm_start | 833.001 | 835.653 | 0.128973 | 1.292584e-03 |
| low | 100 | 2 | 2 | 1 | 1 | greedy_feasible | 833.002 | 859.525 | 0.128974 | 1.292526e-03 |
| low | 1000 | 2 | 2 | 1 | 1 | lp_warm_start | 833.002 | 1,098.229 | 0.128974 | 1.292506e-03 |
| low | 10000 | 2 | 2 | 2 | 2 | greedy_feasible | 1,094.391 | 3,316.083 | 0.116220 | 4.884143e-03 |
| low | 100000 | 2 | 1 | 1 | 1 | lp_warm_start | 5,408.902 | 5,910.473 | 0.010463 | 7.809582e-06 |
| expected | 1 | 2 | 2 | 2 | 2 | lp_warm_start | 2,240.124 | 2,240.665 | 0.240591 | 6.690995e-04 |
| expected | 10 | 2 | 2 | 2 | 2 | lp_warm_start | 2,240.124 | 2,245.536 | 0.240582 | 6.884013e-04 |
| expected | 100 | 2 | 2 | 2 | 2 | lp_warm_start | 2,240.124 | 2,294.239 | 0.240580 | 6.893035e-04 |
| expected | 1000 | 2 | 2 | 2 | 2 | lp_warm_start | 2,257.929 | 2,754.093 | 0.222881 | 1.905056e-03 |
| expected | 10000 | 2 | 2 | 2 | 2 | lp_warm_start | 2,456.307 | 7,050.779 | 0.214159 | 5.632503e-03 |
| expected | 100000 | 2 | 0 | 0 | 0 | lp_warm_start | 11,149.551 | 12,656.339 | 0.020194 | 3.060742e-05 |
| high | 1 | 2 | 1 | 1 | 1 | lp_warm_start | 14,865.570 | 14,866.256 | 0.296922 | 2.785877e-03 |
| high | 10 | 2 | 1 | 0 | 0 | lp_warm_start | 14,865.571 | 14,872.430 | 0.296934 | 2.789293e-03 |
| high | 100 | 2 | 2 | 0 | 0 | lp_warm_start | 14,865.578 | 14,934.163 | 0.296934 | 2.789690e-03 |
| high | 1000 | 2 | 2 | 1 | 1 | greedy_feasible | 14,903.655 | 15,504.870 | 0.269711 | 7.983221e-03 |
| high | 10000 | 2 | 2 | 2 | 2 | lp_warm_start | 15,484.876 | 19,809.332 | 0.203953 | 8.941612e-03 |
| high | 100000 | 2 | 2 | 1 | 1 | greedy_feasible | 28,843.091 | 30,152.832 | 0.021622 | 2.417571e-05 |

## 9. Multiple-initialization comparison

The two starting points are compared below by total objective. Different local solutions are possible because the quartic objective is non-convex.

| Scenario | Weight | LP-start total objective | Greedy-start total objective | Absolute gap | LP start accepted | Greedy start accepted |
|---|---|---|---|---|---|---|
| low | 1 | 833.266 | 833.266 | 2.934e-06 | yes | yes |
| low | 10 | 835.653 | 835.654 | 7.142e-04 | yes | yes |
| low | 100 | 859.525 | 859.525 | 8.584e-07 | no | yes |
| low | 1000 | 1,098.229 | 1,098.232 | 3.646e-03 | yes | no |
| low | 10000 | 3,316.083 | 3,316.083 | 1.651e-06 | yes | yes |
| low | 100000 | 5,910.473 | 5,877.058 | 3.342e+01 | yes | no |
| expected | 1 | 2,240.665 | 2,240.665 | 2.423e-05 | yes | yes |
| expected | 10 | 2,245.536 | 2,245.536 | 1.770e-05 | yes | yes |
| expected | 100 | 2,294.239 | 2,294.239 | 1.485e-06 | yes | yes |
| expected | 1000 | 2,754.093 | 2,754.093 | 1.155e-06 | yes | yes |
| expected | 10000 | 7,050.779 | 7,050.779 | 3.760e-05 | yes | yes |
| expected | 100000 | 12,656.339 | 12,651.691 | 4.648e+00 | no | no |
| high | 1 | 14,866.256 | -29,773.507 | 4.464e+04 | yes | no |
| high | 10 | 14,872.430 | -29,139.100 | 4.401e+04 | no | no |
| high | 100 | 14,934.163 | 14,934.167 | 4.127e-03 | no | no |
| high | 1000 | 15,504.876 | 15,504.870 | 6.203e-03 | no | yes |
| high | 10000 | 19,809.332 | 19,809.333 | 1.171e-03 | yes | yes |
| high | 100000 | 30,152.833 | 30,152.832 | 1.098e-03 | no | yes |

Across all scenario-weight combinations, the largest observed absolute objective gap between the two starts is `4.463976e+04`. Acceptance can differ between starts when one start reaches a feasible and converged local solution and the other does not.

## 10. LP, convex variance, and quartic comparison

The selected quartic row is the accepted run with the lowest mean absolute deviation from the 0.45 target. It is a selection from tested runs, not a global optimum.

| Scenario | Model | Weight | Operating cost | Cost vs LP | Fulfilment % | Mean utilization | Variance | Target MAE | Feasible | Converged |
|---|---|---|---|---|---|---|---|---|---|---|
| low | LP |  | 833.001 | 0.000000% | 100.000000 | 0.320550 | 1.390680e-03 | 0.129450 | yes | yes |
| low | Variance |  | 859.457 | 3.175950% | 99.999999 | 0.322757 | 5.571853e-04 | 0.127243 | yes | yes |
| low | Quartic | 100000 | 5,408.902 | 549.327233% | 100.000000 | 0.439537 | 7.809582e-06 | 0.010463 | yes | yes |
| expected | LP |  | 2,240.124 | 0.000000% | 100.000000 | 0.205936 | 1.984803e-04 | 0.244064 | yes | yes |
| expected | Variance |  | 2,240.124 | 0.000012% | 100.000000 | 0.206445 | 4.544104e-05 | 0.243555 | yes | yes |
| expected | Quartic | 10000 | 2,456.306 | 9.650464% | 100.000000 | 0.235841 | 5.632513e-03 | 0.214159 | yes | yes |
| high | LP |  | 14,865.570 | 0.000000% | 100.000000 | 0.153411 | 2.443097e-03 | 0.296589 | yes | yes |
| high | Variance |  | 14,879.342 | 0.092647% | 99.999999 | 0.161848 | 8.327667e-04 | 0.288152 | yes | yes |
| high | Quartic | 100000 | 28,843.091 | 94.026139% | 77.711648 | 0.428663 | 2.417571e-05 | 0.021622 | yes | yes |

The convex variance model minimizes differences in utilization between warehouses; the quartic model penalizes deviations from the absolute 0.45 target. They therefore reward different outcomes. The LP model minimizes operating cost and is the cost benchmark. The results do not establish that the quartic model is superior to the variance model or to LP; the appropriate conclusion depends on whether the decision maker values target-level utilization, cross-warehouse balance, or operating cost.

The full quartic weight comparison is:

| Scenario | Weight | Best init | Operating cost | Fulfilment % | Mean utilization | Variance | Target MAE | Max target deviation | Feasible | Converged |
|---|---|---|---|---|---|---|---|---|---|---|
| low | 1 | lp_warm_start | 833.001 | 100.000000 | 0.321034 | 1.293104e-03 | 0.128966 | 0.356124 | yes | yes |
| low | 10 | lp_warm_start | 833.001 | 100.000000 | 0.321027 | 1.292584e-03 | 0.128973 | 0.356124 | yes | yes |
| low | 100 | greedy_feasible | 833.002 | 99.999999 | 0.321026 | 1.292526e-03 | 0.128974 | 0.356124 | yes | yes |
| low | 1000 | lp_warm_start | 833.002 | 99.999999 | 0.321026 | 1.292506e-03 | 0.128974 | 0.356124 | yes | yes |
| low | 10000 | greedy_feasible | 1,094.391 | 100.000000 | 0.333780 | 4.884143e-03 | 0.116220 | 0.399359 | yes | yes |
| low | 100000 | lp_warm_start | 5,408.902 | 100.000000 | 0.439537 | 7.809582e-06 | 0.010463 | 0.041671 | yes | yes |
| expected | 1 | lp_warm_start | 2,240.124 | 100.000000 | 0.209409 | 6.690995e-04 | 0.240591 | 0.450000 | yes | yes |
| expected | 10 | lp_warm_start | 2,240.124 | 100.000000 | 0.209418 | 6.884013e-04 | 0.240582 | 0.450000 | yes | yes |
| expected | 100 | lp_warm_start | 2,240.124 | 100.000000 | 0.209420 | 6.893035e-04 | 0.240580 | 0.450000 | yes | yes |
| expected | 1000 | lp_warm_start | 2,257.929 | 100.000000 | 0.227119 | 1.905056e-03 | 0.222881 | 0.450000 | yes | yes |
| expected | 10000 | lp_warm_start | 2,456.307 | 100.000000 | 0.235841 | 5.632503e-03 | 0.214159 | 0.450000 | yes | yes |
| expected | 100000 | lp_warm_start | 11,149.551 | 96.883483 | 0.429806 | 3.060742e-05 | 0.020194 | 0.061008 | no | no |
| high | 1 | lp_warm_start | 14,865.570 | 100.000000 | 0.153078 | 2.785877e-03 | 0.296922 | 0.450000 | yes | yes |
| high | 10 | lp_warm_start | 14,865.571 | 99.999998 | 0.153066 | 2.789293e-03 | 0.296934 | 0.450000 | no | no |
| high | 100 | lp_warm_start | 14,865.578 | 99.999992 | 0.153066 | 2.789690e-03 | 0.296934 | 0.450000 | no | no |
| high | 1000 | greedy_feasible | 14,903.655 | 99.999999 | 0.180289 | 7.983221e-03 | 0.269711 | 0.450000 | yes | yes |
| high | 10000 | lp_warm_start | 15,484.876 | 98.847283 | 0.246047 | 8.941612e-03 | 0.203953 | 0.450000 | yes | yes |
| high | 100000 | greedy_feasible | 28,843.091 | 77.711648 | 0.428663 | 2.417571e-05 | 0.021622 | 0.065767 | yes | yes |

## 11. Solver convergence and feasibility analysis

Across all 36 quartic runs, 31 were feasible, 24 were converged, and 24 were accepted. The maximum equality violation was `2.932670e+00`, the maximum inequality violation was `1.218760e+03`, the minimum decision variable was `-3.111994e+03`, and the maximum procurement beyond the horizon was `0.000000e+00`.

| Scenario | Weight | Runs | Solver success | Feasible | Converged | Accepted | Max independent residual | Max equality violation | Max inequality violation |
|---|---|---|---|---|---|---|---|---|---|
| low | 1 | 2 | 2 | 2 | 2 | 2 | 7.325234e-06 | 2.702825e-12 | 0.000000e+00 |
| low | 10 | 2 | 2 | 2 | 2 | 2 | 6.854643e-05 | 6.366579e-12 | 0.000000e+00 |
| low | 100 | 2 | 2 | 2 | 1 | 1 | 2.187534e-04 | 1.144684e-11 | 0.000000e+00 |
| low | 1000 | 2 | 2 | 2 | 1 | 1 | 2.130254e-04 | 1.240963e-11 | 0.000000e+00 |
| low | 10000 | 2 | 2 | 2 | 2 | 2 | 2.456797e-06 | 8.526513e-14 | 0.000000e+00 |
| low | 100000 | 2 | 1 | 1 | 1 | 1 | 2.280144e+00 | 2.765792e-02 | 0.000000e+00 |
| expected | 1 | 2 | 2 | 2 | 2 | 2 | 9.116752e-06 | 1.634248e-13 | 0.000000e+00 |
| expected | 10 | 2 | 2 | 2 | 2 | 2 | 7.338309e-05 | 5.684342e-14 | 0.000000e+00 |
| expected | 100 | 2 | 2 | 2 | 2 | 2 | 8.409818e-05 | 1.136868e-13 | 0.000000e+00 |
| expected | 1000 | 2 | 2 | 2 | 2 | 2 | 4.081814e-05 | 9.237056e-14 | 0.000000e+00 |
| expected | 10000 | 2 | 2 | 2 | 2 | 2 | 1.169979e-06 | 7.105427e-14 | 0.000000e+00 |
| expected | 100000 | 2 | 0 | 0 | 0 | 0 | 4.963099e+00 | 1.839417e-01 | 2.886527e-02 |
| high | 1 | 2 | 1 | 1 | 1 | 1 | 4.376684e+00 | 2.866412e+00 | 1.205801e+03 |
| high | 10 | 2 | 1 | 1 | 0 | 0 | 4.506135e+00 | 2.932670e+00 | 1.218760e+03 |
| high | 100 | 2 | 2 | 2 | 0 | 0 | 6.418335e-03 | 4.973799e-14 | 0.000000e+00 |
| high | 1000 | 2 | 2 | 2 | 1 | 1 | 4.303748e-03 | 6.039613e-14 | 0.000000e+00 |
| high | 10000 | 2 | 2 | 2 | 2 | 2 | 5.559445e-05 | 5.684342e-14 | 0.000000e+00 |
| high | 100000 | 2 | 2 | 2 | 1 | 1 | 1.245162e-04 | 2.771117e-13 | 0.000000e+00 |

There were 5 runs where the solver did not report success. There were 7 runs where the solver reported a `gtol` termination but the independent first-order residual exceeded the documented threshold. Those runs are reported as feasible-but-unconverged when their constraint checks pass, and they are not counted as converged.

Failed or unconverged runs:

| Scenario | Weight | Initialization | Solver termination | Feasible | Converged | Independent residual | Reason |
|---|---|---|---|---|---|---|---|
| low | 100 | lp_warm_start | `gtol` termination condition is satisfied. | yes | no | 2.187534e-04 | first-order residual 2.188e-04 > 1.0e-04 |
| low | 1000 | greedy_feasible | `gtol` termination condition is satisfied. | yes | no | 2.130254e-04 | first-order residual 2.130e-04 > 1.0e-04 |
| low | 100000 | greedy_feasible | The maximum number of function evaluations is exceeded. | no | no | 2.280144e+00 | solver did not converge: The maximum number of function evaluations is exceeded. | infeasible: eq=2.766e-02, ineq=0.000e+00, min=-3.624e+01 | first-order residual 2.280e+00 > 1.0e-04 |
| expected | 100000 | greedy_feasible | The maximum number of function evaluations is exceeded. | no | no | 4.963099e+00 | solver did not converge: The maximum number of function evaluations is exceeded. | infeasible: eq=7.524e-02, ineq=2.887e-02, min=-3.941e+00 | first-order residual 4.963e+00 > 1.0e-04 |
| expected | 100000 | lp_warm_start | The maximum number of function evaluations is exceeded. | no | no | 3.880238e+00 | solver did not converge: The maximum number of function evaluations is exceeded. | infeasible: eq=1.839e-01, ineq=1.018e-02, min=-3.167e+00 | first-order residual 3.880e+00 > 1.0e-04 |
| high | 1 | greedy_feasible | The maximum number of function evaluations is exceeded. | no | no | 4.376684e+00 | solver did not converge: The maximum number of function evaluations is exceeded. | infeasible: eq=2.866e+00, ineq=1.206e+03, min=-3.112e+03 | first-order residual 4.377e+00 > 1.0e-04 |
| high | 10 | greedy_feasible | The maximum number of function evaluations is exceeded. | no | no | 4.506135e+00 | solver did not converge: The maximum number of function evaluations is exceeded. | infeasible: eq=2.933e+00, ineq=1.219e+03, min=-2.912e+03 | first-order residual 4.506e+00 > 1.0e-04 |
| high | 10 | lp_warm_start | `gtol` termination condition is satisfied. | yes | no | 1.712223e-04 | first-order residual 1.712e-04 > 1.0e-04 |
| high | 100 | greedy_feasible | `gtol` termination condition is satisfied. | yes | no | 6.418335e-03 | first-order residual 6.418e-03 > 1.0e-04 |
| high | 100 | lp_warm_start | `gtol` termination condition is satisfied. | yes | no | 4.329707e-03 | first-order residual 4.330e-03 > 1.0e-04 |
| high | 1000 | lp_warm_start | `gtol` termination condition is satisfied. | yes | no | 4.303748e-03 | first-order residual 4.304e-03 > 1.0e-04 |
| high | 100000 | lp_warm_start | `gtol` termination condition is satisfied. | yes | no | 1.245162e-04 | first-order residual 1.245e-04 > 1.0e-04 |

## 12. Limitations

- The quartic objective is non-convex. The solver returns local solutions; no global optimality is claimed.
- The study uses one 8-day horizon and synthetic network parameters.
- The weight grid is documented and justified but finite. Behavior at untested weights is not claimed.
- Two starting points are used per scenario and weight. More starts could find different local solutions.
- The convex variance model is represented in the three-model comparison by the criterion-E lambda from the existing 39-run experiment; the full variance grid is preserved in the separate benchmark.
- The independent optimality check is a first-order stationarity residual. It is not a second-order or global certificate.

## 13. Conclusion

The quartic model is a genuinely non-convex target-utilization objective: its second derivative is negative below `tau/sqrt(3) = 0.259808`. The multi-weight experiment shows how the quartic weight changes operating cost, target deviation, and cross-warehouse variance. The convex variance model remains a useful warehouse-balancing benchmark, and LP remains the operating-cost benchmark. The results support a trade-off interpretation, not a claim that the quartic model is universally better.

## 14. Separate 39-run convex Pareto benchmark

The existing convex Pareto experiment is preserved unchanged as a separate benchmark. It contains 3 LP baselines and 36 convex variance runs over 12 lambdas (100, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1e+06). It is a convex variance study and is not a quartic weight sweep.

| Scenario | LP operating cost | Selected lambda (criterion E) | Variance operating cost | Variance at selected lambda |
|---|---|---|---|---|
| low | 833.001 | 50000 | 859.457 | 5.571853e-04 |
| expected | 2,240.124 | 2500 | 2,240.124 | 4.544104e-05 |
| high | 14,865.570 | 25000 | 14,879.342 | 8.327667e-04 |

## 15. Reproducibility

Run the quartic study, rebuild this report, and verify the project:

```bash
python experiments/quartic_study/run_quartic_study.py
python experiments/quartic_study/build_report.py
python -m pytest tests -q
python -m compileall -q src experiments scripts tests app.py
```

Outputs are written to `artifacts/quartic_study/`. The full project reproducibility notes, including the ETL command and the Windows Hadoop prerequisite, are in `reports/reproducibility_guide.md`.

## Appendix: cross-checks against the saved 39-run results

| Scenario | Check | Saved run | Operating-cost delta | Variance delta | Pass |
|---|---|---|---|---|---|
| low | LP fresh vs 39-run LP | `LP` | 0.000e+00 | 2.450e-17 | yes |
| low | Variance fresh vs 39-run selected run | `NCO_lambda_50000` | 0.000e+00 | 5.248e-17 | yes |
| expected | LP fresh vs 39-run LP | `LP` | 0.000e+00 | 4.177e-17 | yes |
| expected | Variance fresh vs 39-run selected run | `NCO_lambda_2500` | 0.000e+00 | -6.776e-21 | yes |
| high | LP fresh vs 39-run LP | `LP` | 0.000e+00 | 4.901e-17 | yes |
| high | Variance fresh vs 39-run selected run | `NCO_lambda_25000` | 0.000e+00 | 8.381e-17 | yes |
