# Research Gap Analysis: Demand Forecasting, Multi-Warehouse Allocation, and
Non-Convex Cost-Balance Regularization

## 1. Purpose

This analysis assesses the defensible research gap addressed by the final NCO study,
based on the verification-first literature review in `reports/literature_review_notes.md`.

## 2. Established components (supported by verified literature)

- Multi-echelon stochastic inventory modeling: de Kok et al. (2018, EJOR).
- Supply-chain network design under uncertainty: Govindan et al. (2017, EJOR).
- Robust optimization for inventory: Bertsimas & Thiele (2006, OR).
- Sustainable SCN design: Eskandarpour et al. (2015, Omega).
- Multi-objective Pareto generation (ε-constraint): Mavrotas (2009, AMC).
- M5 retail forecasting benchmarks: Makridakis et al. (2022, IJF).
- Forecast-error impact on ordering: Trapero et al. (2012, IJPE).

## 3. Potential gaps

- Exact integrated pipeline (M5/LightGBM forecasts → multi-warehouse allocation with
  non-convex utilization-variance regularizer) was not established in the verified set.
- Cross-warehouse utilization variance as the primary non-convex regularizer in the
  retail allocation setting was not confirmed.
- Demand-dependent λ selection rule was not established.

## 4. Proposed contribution

Demand-regime-aware Pareto-based selection of non-convex regularization weights,
integrated with retail demand forecasting and multi-warehouse inventory allocation.

## 5. Verdict

Established / potential / proposed classification is used consistently with the
literature review and final report.
