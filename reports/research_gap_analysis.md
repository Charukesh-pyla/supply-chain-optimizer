# Research Gap Analysis: Demand Forecasting, Multi-Warehouse Allocation, and
Cost-Balance Regularization

## 1. Purpose

This analysis assesses the defensible research gap addressed by the final NCO study, based
on the verification-first literature review in `reports/literature_review_notes.md` and the
final research report `reports/final_nco_research_report.md`.

## 2. Classification framework

Findings in this project are classified into three categories:

- **A. Established:** Methods and concepts already demonstrated in prior literature.
- **B. Potential research gap:** Areas not established by the literature reviewed. This does
  not claim a universal absence of prior work.
- **C. Proposed contribution:** The integrated pipeline and selection mechanism proposed by
  this project.

## 3. Established components (category A)

- Multi-echelon stochastic inventory optimization is an established research area
  (`de Kok et al. (2018)`).
- Supply-chain network design under demand uncertainty is broadly reviewed
  (`Govindan et al. (2017)`).
- Robust inventory approaches exist (`Bertsimas and Thiele (2006)`).
- Pareto / epsilon-constraint generation of Pareto sets is established (`Mavrotas (2009)`).
- M5 retail forecasting benchmarks and evaluation practices are established
  (`Makridakis et al. (2022)`).
- Forecast-error sensitivity in ordering decisions is documented
  (`Trapero et al. (2012)`, `Abolghasemi et al. (2020)`).
- Warehouse operations are reviewed (`de Koster et al. (2007)`).

## 4. Potential research gap (category B)

- The exact integrated pipeline (M5 / LightGBM forecasts plus multi-warehouse inventory /
  procurement optimization with an LP operating-cost baseline and a **convex** cross-warehouse
  utilization-variance regularizer, followed by Pareto analysis over the regularization weight)
  was not found established in the verified literature. The project also evaluates a separate
  non-convex quartic utilization-target regularizer.
- Demand-dependent, principled selection of the variance regularization weight (lambda) on the
  Pareto set was not supported by the verified sources.

## 5. Proposed contribution (category C)

- The integrated pipeline and the demand-regime-aware, Pareto-based (normalized-knee)
  selection of the convex variance-regularization weight are proposed here, not claimed novel
  in the underlying cost + balance trade-off. The quartic model is a separate production
  formulation, not part of the variance-weight selection claim.

## 6. Verdict

The final study contributes an applied decision-support framework built on established
components, with a proposed demand-regime-aware lambda selection mechanism. The exact
integrated pipeline and the demand-dependent selection rule should be described as proposed
rather than established.
