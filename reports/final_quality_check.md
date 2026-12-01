# Final Quality Check

## 1. Automated tests

- Command: `python -m pytest tests -q`
- Result: **19 passed** (latest run).
- Test names and coverage:
  - `test_data_dimensions_and_finiteness` - data dimension and finiteness checks.
  - `test_demand_scenario_ordering` - demand scenario ordering checks.
  - `test_invalid_scenario_rejected` - invalid scenario handling.
  - `test_invalid_horizon_rejected` - invalid horizon handling.
  - `test_lp_solution_is_feasible` - LP solution feasibility.
  - `test_lp_objective_matches_manual_cost` - LP objective matches manual cost.
  - `test_gradient_matches_finite_difference` - gradient matches finite difference.
  - `test_arrivals_respect_lead_times` - arrivals respect lead times.
  - `test_regularizer_is_nonnegative_and_zero_at_target` - regularizer nonnegativity and zero-at-target.
  - `test_negative_decision_variables_flagged` - negative decision variable handling.
  - `test_complete_demand_input_is_accepted` - valid complete demand input.
  - `test_missing_demand_combination_is_rejected` - missing store-product-day combinations.
  - `test_duplicate_demand_record_is_rejected` - duplicate `(date, store, product)` records.
  - `test_non_finite_demand_is_rejected` - NaN, +inf and -inf demand values.
  - `test_negative_demand_is_rejected` - negative demand values.
  - `test_unknown_store_identifier_is_rejected` - identifiers not in the network.
  - `test_missing_store_identifier_is_rejected` - null identifiers.

## 2. Static checks

- `python -m compileall -q src experiments scripts tests app.py run_comparison.py run_high_demand_experiment.py diagnose_transfers.py inspect_optimization_environment.py run_rebalanced_experiment.py`: **pass**.
- No hardcoded machine-specific absolute paths (`/content/...`, `/home/...`, `/mnt/...`) remain in tracked Python files.

## 3. Artifacts

- Final validation artifacts present: `artifacts/final_experiment_validation/`.
- Quartic comparison artifacts present: `artifacts/quartic_model_comparison/`
  (summary/all-runs/fresh/cross-check CSVs, metadata, solver logs, three plots).
- Final report artifacts present: `artifacts/final_report/plots/` (15 figures),
  `artifacts/final_report/tables/` (plot SHA-256 manifest, lambda strategy comparison).

## 4. Results consistency

- 39 deterministic convex-variance runs all accepted; 0 rejected.
- Pareto flags consistent; percent recomputation diffs 0; plot point series 33/33 exact.
- Quartic comparison: 9 fresh runs, all feasible; fresh LP and selected-variance runs
  reproduce the saved 39-run values (operating-cost delta 0; variance delta < 1e-16).

## 5. Known issues

- None blocking finalization. Legacy exploratory scripts may still reference optional
  artifact paths; documented.

## 6. Honest reporting

- No failures hidden; all checks recorded.
- Out-of-sample/rolling-origin validation was not performed (documented limitation).
- Final PDF report was not generated (optional deliverable).

## 7. Checks not performed

- Visual inspection of the final figures (programmatic checks and SHA-256 manifest were used;
  figures were not manually reviewed in this session).
- Final PDF generation.
- Out-of-sample / rolling-origin validation.
- Additional optimization or robustness experiments beyond the 39-run validation, the
  bounded robustness experiments, and the quartic comparison (none were run).

## 8. Summary

All automated tests pass, static checks pass, final artifacts are present, and validated
results are consistent. No blocking quality issues remain.
