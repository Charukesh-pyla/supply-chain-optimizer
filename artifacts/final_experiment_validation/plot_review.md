# Visualization Review

This review covers the 10 original plots in `experiments/nco_pareto_analysis/results/plots/`. The originals were not modified. Annotated review copies are in `artifacts/final_experiment_validation/plots/`.

## Data-integrity check

The original plotting function `generate_all_plots` was executed with drawing captured to a temporary folder, using exactly the accepted rows in `valid_results.csv`. Every solution series was then compared with the CSV columns it is supposed to represent. `plot_point_verification.csv` records the result.

- Series checked: **33**
- Exact matches: **33**
- Failures: **0**

All 33 solution-level series (Pareto scatter points, Pareto frontier lines, and the cost/balance and lambda-sensitivity lines) match the exported values exactly (zero difference, not rounded). The four summary plots (utilization, grouped bars, cost components) are reviewed below but are not part of the per-solution coordinate audit.

Connecting lines on the Pareto and lambda-sensitivity plots join only measured configurations in tested order; they are guides to the eye between adjacent tested points, not fitted response curves. The cost-vs-reduction plot is the exception reviewed below: it connects all NCO points, including dominated ones, in cost order.

## Original plots

| Plot | Pixels | KB | Annotations | Label overlaps | Review |
|---|---|---|---|---|---|
| `pareto_low.png` | 1700x1200 | 132.6 | 13 | 21 | Legend and LP/Pareto/dominated distinction pass; the frontier line joins Pareto-optimal points only. **Lambda-label readability is limited:** every one of the 13 points is labelled and the measured annotation-overlap count is 21, so labels collide at the original size. The annotated review copy labels Pareto and selected points only. |
| `pareto_expected.png` | 1700x1200 | 129.8 | 13 | 16 | Legend and distinction pass; same scheme as low demand. The variance axis is linear, so the best-balanced point sits close to zero. **Lambda-label readability is limited:** 13 labels produce 16 overlapping pairs. |
| `pareto_high.png` | 1700x1200 | 134.1 | 13 | 4 | Legend and distinction pass; same scheme. The frontier line joins only Pareto-optimal points. **Lambda-label readability is limited but better here:** 13 labels produce 4 overlapping pairs. |
| `pareto_combined.png` | 3181x998 | 188.1 | 0 | 0 | PASS; per-scenario panels, shared legend, and an explicit warning that raw costs are not comparable across panels. Frontier lines join Pareto-optimal points only. No point labels, so no label collision. |
| `cost_increase_vs_variance_reduction.png` | 1700x1200 | 131.2 | 36 | 60 | Axis labels and percentage units pass, but the line connects **all** NCO points in cost order, including dominated points, which can imply interpolation between untested configurations. **Lambda-label readability is poor:** 36 labels produce 60 overlapping pairs. A marker-only replacement with selected-solution labels is provided. |
| `lambda_vs_variance_reduction.png` | 1700x1100 | 93.5 | 0 | 0 | PASS; log lambda axis, percentage y-axis, one line per scenario. The line follows the tested lambda sweep and has no point labels to collide. |
| `lambda_vs_cost_increase.png` | 1700x1100 | 77.0 | 0 | 0 | PASS; log lambda axis, percentage y-axis, one line per scenario. |
| `utilization_comparison.png` | 2000x2000 | 409.7 | 0 | 0 | PASS; daily lines are genuine time series, light lines are per-warehouse. Selected NCO is the best run under the 0.1% cost cap (criterion C), not the knee. The 0.45 target line is not in the legend. |
| `scenario_variance_reduction.png` | 2000x1100 | 73.2 | 0 | 0 | PASS; grouped bars, percentage y-axis, readable rotated lambda labels. |
| `cost_components.png` | 3000x1000 | 98.3 | 0 | 0 | PASS; LP and selected NCO bars are distinguished. Y-axis says 'Cost' without an explicit unit; selected NCO is criterion C. |

## Issues found and how they were addressed

1. **Interpolation cue.** `cost_increase_vs_variance_reduction.png` connects all NCO points, including dominated ones. A new marker-only figure, `plots/cost_vs_balance_scatter.png`, shows the same measured points without any connecting line.
2. **Cost units.** The original x-axis says only "Operating cost (lower is better)". The new annotated Pareto plots label it as model cost units.
3. **Selected-solution identification.** The originals label lambdas but do not mark the representative A/B/E choices. The new `plots/pareto_*_annotated.png` files add distinct shapes and direct labels for A (lowest cost), B (best balance), and E (knee).
4. **Linear variance axis.** On the original Pareto plots the best-balanced point is hard to read because variance spans several orders of magnitude. The new annotated plots use a log variance axis; this is a display transform, not a change to any value.
5. **Lambda-label overlap.** Labelling every tested point makes the original lambda labels collide: 21, 16, and 4 overlapping pairs on the low, expected, and high Pareto plots, and 60 overlapping pairs on the cost-vs-reduction plot. The values are present in the source CSV, but they are not reliably readable on those figures. The annotated review plots label only Pareto and selected points, and the marker-only replacement avoids 36 competing labels.

## Annotation-overlap measurement

Overlap counts are pairwise intersections of annotation bounding boxes after rendering at the original figure size. A value of 0 means no pair overlapped; `-1` means the check could not be rendered. A count above 0 is a readability warning, not an error in the numeric data.

- `pareto_low.png`: 13 annotations, 21 overlapping pairs
- `pareto_expected.png`: 13 annotations, 16 overlapping pairs
- `pareto_high.png`: 13 annotations, 4 overlapping pairs
- `pareto_combined.png`: 0 annotations, 0 overlapping pairs
- `cost_increase_vs_variance_reduction.png`: 36 annotations, 60 overlapping pairs
- `lambda_vs_variance_reduction.png`: 0 annotations, 0 overlapping pairs
- `lambda_vs_cost_increase.png`: 0 annotations, 0 overlapping pairs
- `utilization_comparison.png`: 0 annotations, 0 overlapping pairs
- `scenario_variance_reduction.png`: 0 annotations, 0 overlapping pairs
- `cost_components.png`: 0 annotations, 0 overlapping pairs

## New figures

- `plots/pareto_low_annotated.png`
- `plots/pareto_expected_annotated.png`
- `plots/pareto_high_annotated.png`
- `plots/cost_vs_balance_scatter.png`

The new figures use only accepted/feasible rows, draw no interpolating lines, and mark the selected A/B/E solutions explicitly.
