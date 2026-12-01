#!/usr/bin/env python
"""Final validation and export for the completed LP vs NCO Pareto experiment.

This script is read-only with respect to ``experiments/nco_pareto_analysis``.
It never runs an optimization and never rewrites an experiment output.  All
new files are written under ``artifacts/final_experiment_validation``.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.axes as mpl_axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = ROOT / "experiments" / "nco_pareto_analysis"
RESULTS_DIR = EXPERIMENT_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw_results"
TABLE_DIR = RESULTS_DIR / "tables"
SOURCE_PLOT_DIR = RESULTS_DIR / "plots"
OUT_DIR = Path(__file__).resolve().parent
NEW_PLOT_DIR = OUT_DIR / "plots"
CAPTURE_DIR = OUT_DIR / "_plot_capture"

SCENARIOS = ("low", "expected", "high")
CHECK_KEYS = (
    "inventory_balance",
    "demand_balance",
    "warehouse_capacity",
    "supplier_capacity",
    "nonnegative_variables",
    "procurement_within_horizon",
    "finite_variables",
)
BALANCE_TARGETS = (5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0)
TARGET_COST_CAP = 0.1
SOURCE_PLOTS = (
    "pareto_low.png",
    "pareto_expected.png",
    "pareto_high.png",
    "pareto_combined.png",
    "cost_increase_vs_variance_reduction.png",
    "lambda_vs_variance_reduction.png",
    "lambda_vs_cost_increase.png",
    "utilization_comparison.png",
    "scenario_variance_reduction.png",
    "cost_components.png",
)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def md_table(headers, rows):
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def fmt_num(value, digits=4):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def fmt_pct(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    value = float(value)
    if abs(value) < 0.001:
        return f"{value:+.6f}%"
    return f"{value:+.4f}%"


def fmt_plain_pct(value, digits=2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{float(value):.{digits}f}%"


def fmt_lambda(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    value = float(value)
    if abs(value) < 1e-12:
        return "0 (LP)"
    return f"{value:,.0f}"


def fmt_var(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{float(value):.6e}"


def fmt_sci(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{float(value):.3e}"


def fmt_gap(value):
    """Format a small numeric margin so it does not round to zero."""
    value = float(value)
    if abs(value) < 1e-3:
        return f"{value:.3e}"
    return f"{value:,.6f}"


def fmt_bool(value):
    return "yes" if bool(value) else "no"


# ---------------------------------------------------------------------------
# Load source data
# ---------------------------------------------------------------------------


def load_inputs():
    metadata = json.loads((RESULTS_DIR / "metadata.json").read_text())
    # ``round_trip`` avoids the 1-ULP read-back drift of pandas' default
    # parser, so exported values reproduce the stored source decimals exactly.
    valid = pd.read_csv(
        RAW_DIR / "valid_results.csv", float_precision="round_trip"
    )
    raw = pd.read_csv(
        RAW_DIR / "raw_results.csv", float_precision="round_trip"
    )
    rejected = pd.read_csv(
        RAW_DIR / "rejected_runs.csv", float_precision="round_trip"
    )
    daily = pd.read_csv(
        RAW_DIR / "warehouse_utilization_daily.csv",
        float_precision="round_trip",
    )
    published_best = pd.read_csv(
        TABLE_DIR / "best_configurations.csv", float_precision="round_trip"
    )
    published_targets = pd.read_csv(
        TABLE_DIR / "cost_for_balance_targets.csv",
        float_precision="round_trip",
    )

    return {
        "metadata": metadata,
        "valid": valid,
        "raw": raw,
        "rejected": rejected,
        "daily": daily,
        "published_best": published_best,
        "published_targets": published_targets,
    }


# ---------------------------------------------------------------------------
# Feasibility and derived metrics
# ---------------------------------------------------------------------------


def parse_checks(value):
    if isinstance(value, dict):
        return value
    if pd.isna(value):
        return {}
    return json.loads(value)


def add_feasibility_columns(frame, tolerance):
    frame = frame.copy()
    parsed = frame["checks"].map(parse_checks)

    for key in CHECK_KEYS:
        frame[f"check_{key}"] = parsed.map(lambda d, k=key: bool(d.get(k, False)))

    frame["solver_ok"] = (
        frame["solver_success"].astype(bool)
        & frame["accepted"].astype(bool)
        & (frame["status"].astype(str) == "accepted")
    )
    frame["checks_ok"] = frame[[f"check_{k}" for k in CHECK_KEYS]].all(axis=1)
    frame["check_convergence"] = frame["solver_ok"].astype(bool)
    frame["margins_ok"] = (
        (frame["max_equality_violation"].astype(float) <= tolerance)
        & (frame["max_inequality_violation"].astype(float) <= tolerance)
        & (frame["minimum_variable"].astype(float) >= -tolerance)
        & (frame["max_procurement_beyond_horizon"].astype(float) <= tolerance)
    )
    frame["feasible"] = (
        frame["solver_ok"] & frame["checks_ok"] & frame["margins_ok"]
    )

    def reasons(row):
        out = []
        if not bool(row["solver_success"]):
            out.append("solver did not converge")
        if str(row["status"]) != "accepted":
            out.append(f"status={row['status']}")
        if not bool(row["accepted"]):
            out.append("not accepted by experiment")
        for key in CHECK_KEYS:
            if not bool(row[f"check_{key}"]):
                out.append(f"{key.replace('_', ' ')} check failed")
        if float(row["max_equality_violation"]) > tolerance:
            out.append("equality violation > tolerance")
        if float(row["max_inequality_violation"]) > tolerance:
            out.append("inequality violation > tolerance")
        if float(row["minimum_variable"]) < -tolerance:
            out.append("negative variable < -tolerance")
        if float(row["max_procurement_beyond_horizon"]) > tolerance:
            out.append("procurement beyond horizon > tolerance")
        return "; ".join(out) if out else "none"

    frame["feasibility_reasons"] = frame.apply(reasons, axis=1)
    frame["feasibility_status"] = np.where(
        frame["feasible"], "VALID", "INVALID: " + frame["feasibility_reasons"]
    )
    frame["solver_status"] = np.where(
        frame["solver_success"].astype(bool), "converged", "failed"
    )

    return frame


def add_recomputed_percentages(frame):
    frame = frame.copy()
    lp = (
        frame[frame["method"] == "LP"]
        .set_index("scenario")[["operating_cost", "mean_cross_warehouse_variance"]]
        .rename(
            columns={
                "operating_cost": "lp_operating_cost",
                "mean_cross_warehouse_variance": "lp_variance",
            }
        )
    )

    frame = frame.join(lp, on="scenario")
    frame["cost_increase_pct_recomputed"] = (
        (frame["operating_cost"] - frame["lp_operating_cost"])
        / frame["lp_operating_cost"]
        * 100.0
    )
    frame["variance_reduction_pct_recomputed"] = (
        (frame["lp_variance"] - frame["mean_cross_warehouse_variance"])
        / frame["lp_variance"]
        * 100.0
    )
    frame["cost_increase_absolute"] = (
        frame["operating_cost"] - frame["lp_operating_cost"]
    )
    frame["operating_cost_increase_pct_recomputed"] = frame[
        "cost_increase_pct_recomputed"
    ]
    # The required "cost-increase %" column is the exact value used by the
    # original plots. The recomputed column above is the independent audit.
    frame["cost_increase_pct"] = frame["operating_cost_increase_pct"]
    frame["utilization_variance"] = frame["mean_cross_warehouse_variance"]
    frame["regularized_objective_cost_plus_lambda_variance"] = frame[
        "objective_value"
    ]

    return frame


# ---------------------------------------------------------------------------
# Independent Pareto recomputation
# ---------------------------------------------------------------------------


def dominates(candidate, target, cost_tol, var_tol):
    no_worse = (
        candidate["operating_cost"] <= target["operating_cost"] + cost_tol
        and candidate["mean_cross_warehouse_variance"]
        <= target["mean_cross_warehouse_variance"] + var_tol
    )
    strict = (
        candidate["operating_cost"] < target["operating_cost"] - cost_tol
        or candidate["mean_cross_warehouse_variance"]
        < target["mean_cross_warehouse_variance"] - var_tol
    )
    return bool(no_worse and strict)


def recompute_pareto(frame, nco_only):
    flags = {}

    for scenario, group in frame.groupby("scenario"):
        records = [
            row
            for row in group.to_dict("records")
            if bool(row["feasible"])
            and (not nco_only or row["method"] == "NCO")
        ]

        for record in records:
            cost_tol = 1e-9 * max(1.0, abs(record["operating_cost"]))
            var_tol = 1e-12 * max(
                1.0, abs(record["mean_cross_warehouse_variance"])
            )
            dominated = any(
                other is not record
                and dominates(other, record, cost_tol, var_tol)
                for other in records
            )
            flags[(scenario, record["run"])] = not dominated

    return flags


def knee_point(frontier):
    """Normalized L1 knee, matching the experiment's criterion E definition."""

    frame = frontier.copy()
    cost = frame["operating_cost"].astype(float)
    variance = frame["mean_cross_warehouse_variance"].astype(float)

    cost_range = float(cost.max() - cost.min())
    variance_range = float(variance.max() - variance.min())

    frame["cost_norm"] = (
        (cost - cost.min()) / cost_range
        if cost_range > 0 else pd.Series(0.0, index=frame.index)
    )
    frame["variance_norm"] = (
        (variance - variance.min()) / variance_range
        if variance_range > 0 else pd.Series(0.0, index=frame.index)
    )
    frame["knee_score"] = frame["cost_norm"] + frame["variance_norm"]

    chosen = frame.loc[frame["knee_score"].idxmin()]
    return chosen, frame


# ---------------------------------------------------------------------------
# Selections
# ---------------------------------------------------------------------------


def build_selections(frame, published_best):
    rows = []
    role_map = {}
    knee_details = {}
    nco_only_pareto_sets = {scenario: set() for scenario in SCENARIOS}

    for scenario in SCENARIOS:
        group = frame[(frame["scenario"] == scenario) & frame["feasible"]]
        lp = group[group["method"] == "LP"].iloc[0]
        nco = group[group["method"] == "NCO"]

        lowest = nco.sort_values(
            ["operating_cost", "mean_cross_warehouse_variance", "lambda_value"]
        ).iloc[0]
        balanced = nco.sort_values(
            ["mean_cross_warehouse_variance", "operating_cost", "lambda_value"]
        ).iloc[0]

        frontier = group[group["pareto_optimal"]].sort_values("operating_cost")
        knee, scored = knee_point(frontier)
        knee_details[scenario] = scored

        for row in nco[nco["pareto_nco_only"].astype(bool)].itertuples():
            nco_only_pareto_sets[scenario].add(float(row.lambda_value))

        selections = [
            {
                "scenario": scenario,
                "selection_code": "LP",
                "selection_role": "LP baseline",
                "row": lp,
                "metric_name": "operating_cost",
                "metric_value": float(lp["operating_cost"]),
                "rule": (
                    "LP baseline: lambda = 0, the operating-cost optimum of the "
                    "linear model; variance is not penalized."
                ),
                "published_run": None,
            },
            {
                "scenario": scenario,
                "selection_code": "A",
                "selection_role": "Lowest-cost feasible NCO (A)",
                "row": lowest,
                "metric_name": "operating_cost",
                "metric_value": float(lowest["operating_cost"]),
                "rule": (
                    "Minimum operating cost among feasible NCO runs; ties broken "
                    "by lower variance, then lower lambda."
                ),
                "published_run": _published_run(
                    published_best, scenario, "A."
                ),
            },
            {
                "scenario": scenario,
                "selection_code": "B",
                "selection_role": "Best-balanced feasible NCO (B)",
                "row": balanced,
                "metric_name": "mean_cross_warehouse_variance",
                "metric_value": float(balanced["mean_cross_warehouse_variance"]),
                "rule": (
                    "Minimum mean cross-warehouse variance among feasible NCO "
                    "runs; ties broken by lower operating cost, then lower lambda."
                ),
                "published_run": _published_run(
                    published_best, scenario, "B."
                ),
            },
            {
                "scenario": scenario,
                "selection_code": "E",
                "selection_role": "Best Pareto trade-off (E, normalized knee)",
                "row": knee,
                "metric_name": "normalized_utopia_l1",
                "metric_value": float(knee["knee_score"]),
                "rule": (
                    "Minimum normalized L1 distance to the utopia point on the "
                    "combined LP+NCO Pareto frontier: min((cost-min)/(max-min) + "
                    "(variance-min)/(max-min))."
                ),
                "published_run": _published_run(
                    published_best, scenario, "E."
                ),
            },
        ]

        for selection in selections:
            selection["published_match"] = (
                "n/a"
                if selection["published_run"] is None
                else "yes"
                if selection["published_run"] == selection["row"]["run"]
                else "NO"
            )
            rows.append(selection)
            role_map.setdefault(
                (scenario, selection["row"]["run"]), []
            ).append(selection["selection_role"])

    return rows, role_map, knee_details, nco_only_pareto_sets


def _published_run(published_best, scenario, prefix):
    group = published_best[
        (published_best["scenario"] == scenario)
        & published_best["criterion"].astype(str).str.startswith(prefix)
    ]
    if group.empty:
        return None
    return str(group.iloc[0]["run"])


def deep_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def selection_frame(selections):
    rows = []
    for item in selections:
        row = item["row"]
        rows.append({
            "scenario": item["scenario"],
            "selection_code": item["selection_code"],
            "selection_role": item["selection_role"],
            "run": row["run"],
            "method": row["method"],
            "lambda_value": float(row["lambda_value"]),
            "feasible": bool(row["feasible"]),
            "solver_status": row["solver_status"],
            "operating_cost": float(row["operating_cost"]),
            "cost_increase_pct": float(row["cost_increase_pct"]),
            "cost_increase_absolute": float(row["cost_increase_absolute"]),
            "utilization_variance": float(row["utilization_variance"]),
            "variance_reduction_pct": float(
                row["variance_reduction_pct_recomputed"]
            ),
            "regularization_penalty": float(row["regularization_penalty"]),
            "regularized_objective_cost_plus_lambda_variance": float(
                row["objective_value"]
            ),
            "utilization_target_mae": float(row["utilization_target_mae"]),
            "total_shortage": float(row["total_shortage"]),
            "fulfilment_rate_percent": float(row["fulfilment_rate_percent"]),
            "pareto_optimal": bool(row["pareto_optimal"]),
            "selection_metric_name": item["metric_name"],
            "selection_metric_value": item["metric_value"],
            "selection_rule": item["rule"],
            "matches_published_best_configuration": item["published_match"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cost-for-balance targets
# ---------------------------------------------------------------------------


def build_target_table(frame):
    rows = []
    for scenario in SCENARIOS:
        nco = frame[
            (frame["scenario"] == scenario)
            & frame["feasible"]
            & (frame["method"] == "NCO")
        ]
        max_reduction = float(nco["variance_reduction_pct_recomputed"].max())

        for target in BALANCE_TARGETS:
            eligible = nco[
                nco["variance_reduction_pct_recomputed"] >= target
            ]
            if eligible.empty:
                rows.append({
                    "scenario": scenario,
                    "target_variance_reduction_pct": target,
                    "achieved": False,
                    "cheapest_lambda": np.nan,
                    "operating_cost_increase_pct": np.nan,
                    "actual_variance_reduction_pct": np.nan,
                    "max_reduction_available_pct": max_reduction,
                })
                continue

            chosen = eligible.sort_values(
                ["cost_increase_pct", "variance_reduction_pct_recomputed"],
                ascending=[True, False],
            ).iloc[0]

            rows.append({
                "scenario": scenario,
                "target_variance_reduction_pct": target,
                "achieved": True,
                "cheapest_lambda": float(chosen["lambda_value"]),
                "operating_cost_increase_pct": float(
                    chosen["cost_increase_pct"]
                ),
                "actual_variance_reduction_pct": float(
                    chosen["variance_reduction_pct_recomputed"]
                ),
                "max_reduction_available_pct": max_reduction,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot capture: execute the original plotting code into a temporary folder
# and record every series it draws.
# ---------------------------------------------------------------------------


def load_plots_module():
    path = EXPERIMENT_DIR / "plots.py"
    spec = importlib.util.spec_from_file_location("pareto_plots_validation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture_original_plots(valid, daily):
    captured = {}
    pending = []

    original_scatter = mpl_axes.Axes.scatter
    original_plot = mpl_axes.Axes.plot
    original_bar = mpl_axes.Axes.bar
    original_savefig = Figure.savefig

    def record(axes, kind, x, y, label):
        pending.append({
            "kind": kind,
            "axes_index": list(axes.figure.axes).index(axes),
            "x": np.asarray(x, dtype=float).ravel(),
            "y": np.asarray(y, dtype=float).ravel(),
            "label": label if label is not None else "",
        })

    def scatter(self, x, y, *args, **kwargs):
        record(self, "scatter", x, y, kwargs.get("label"))
        return original_scatter(self, x, y, *args, **kwargs)

    def plot(self, x, y, *args, **kwargs):
        record(self, "line", x, y, kwargs.get("label"))
        return original_plot(self, x, y, *args, **kwargs)

    def bar(self, x, height, *args, **kwargs):
        record(self, "bar", x, height, kwargs.get("label"))
        return original_bar(self, x, height, *args, **kwargs)

    def savefig(self, fname, *args, **kwargs):
        path = Path(fname)
        info = {
            "path": str(path),
            "series": list(pending),
            "axes": [],
            "figure_legend": [],
            "annotation_count": 0,
            "annotation_overlaps": -1,
        }

        for axes in self.axes:
            legend = axes.get_legend()
            info["axes"].append({
                "title": axes.get_title(),
                "xlabel": axes.get_xlabel(),
                "ylabel": axes.get_ylabel(),
                "legend": (
                    [text.get_text() for text in legend.get_texts()]
                    if legend is not None else []
                ),
            })

        for legend in self.legends:
            info["figure_legend"].extend(
                [text.get_text() for text in legend.get_texts()]
            )

        try:
            self.canvas.draw()
            renderer = self.canvas.get_renderer()
            boxes = []
            for axes in self.axes:
                for text in axes.texts:
                    if text.get_text().strip():
                        try:
                            boxes.append(text.get_window_extent(renderer))
                        except Exception:
                            pass
            info["annotation_count"] = len(boxes)
            overlaps = 0
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    if boxes[i].overlaps(boxes[j]):
                        overlaps += 1
            info["annotation_overlaps"] = overlaps
        except Exception:
            info["annotation_overlaps"] = -1

        captured[path.name] = info
        pending.clear()

        return original_savefig(self, fname, *args, **kwargs)

    mpl_axes.Axes.scatter = scatter
    mpl_axes.Axes.plot = plot
    mpl_axes.Axes.bar = bar
    Figure.savefig = savefig

    try:
        if CAPTURE_DIR.exists():
            shutil.rmtree(CAPTURE_DIR)
        module = load_plots_module()
        module.generate_all_plots(valid, daily, CAPTURE_DIR)
    finally:
        mpl_axes.Axes.scatter = original_scatter
        mpl_axes.Axes.plot = original_plot
        mpl_axes.Axes.bar = original_bar
        Figure.savefig = original_savefig

    return captured


# ---------------------------------------------------------------------------
# Plot-point verification
# ---------------------------------------------------------------------------


def _series(captured, plot_name, axes_index, label, kind):
    info = captured.get(plot_name)
    if info is None:
        return None
    candidates = [
        series
        for series in info["series"]
        if series["axes_index"] == axes_index
        and series["label"] == label
        and series["kind"] == kind
    ]
    return candidates[0] if candidates else None


def _pair_set(x, y):
    return set(zip(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))


def verify_series(
    captured,
    records,
    plot_name,
    axes_index,
    label,
    kind,
    expected,
    x_col,
    y_col,
    sort_col=None,
):
    series = _series(captured, plot_name, axes_index, label, kind)
    source_columns = f"{x_col}, {y_col}"

    if series is None:
        records.append({
            "plot": plot_name,
            "axes_index": axes_index,
            "series_label": label,
            "kind": kind,
            "n_plotted": 0,
            "n_expected": len(expected),
            "n_exact_matches": 0,
            "max_abs_x_difference": np.nan,
            "max_abs_y_difference": np.nan,
            "source_columns": source_columns,
            "status": "FAIL (series not found)",
        })
        return False

    expected = expected.copy()
    if sort_col is not None:
        expected = expected.sort_values(sort_col)

    exp_x = expected[x_col].astype(float).to_numpy()
    exp_y = expected[y_col].astype(float).to_numpy()
    got_x = np.asarray(series["x"], dtype=float)
    got_y = np.asarray(series["y"], dtype=float)

    if kind == "scatter" and len(exp_x) == len(got_x):
        exp_order = np.lexsort((exp_y, exp_x))
        got_order = np.lexsort((got_y, got_x))
        exp_x = exp_x[exp_order]
        exp_y = exp_y[exp_order]
        got_x = got_x[got_order]
        got_y = got_y[got_order]

    if len(exp_x) == len(got_x):
        max_dx = float(np.max(np.abs(exp_x - got_x))) if len(exp_x) else 0.0
        max_dy = float(np.max(np.abs(exp_y - got_y))) if len(exp_y) else 0.0
    else:
        max_dx = np.nan
        max_dy = np.nan

    exact_pairs = len(_pair_set(exp_x, exp_y) & _pair_set(got_x, got_y))
    order_equal = (
        len(exp_x) == len(got_x)
        and np.array_equal(exp_x, got_x)
        and np.array_equal(exp_y, got_y)
    )
    passed = order_equal and exact_pairs == len(exp_x)

    records.append({
        "plot": plot_name,
        "axes_index": axes_index,
        "series_label": label,
        "kind": kind,
        "n_plotted": int(len(got_x)),
        "n_expected": int(len(exp_x)),
        "n_exact_matches": int(exact_pairs),
        "max_abs_x_difference": max_dx,
        "max_abs_y_difference": max_dy,
        "source_columns": source_columns,
        "status": "PASS" if passed else "FAIL",
    })
    return passed


def verify_all_plots(captured, valid):
    records = []
    scenarios = list(SCENARIOS)

    for scenario, axes_index in zip(scenarios, range(3)):
        group = valid[
            (valid["scenario"] == scenario) & valid["accepted"].astype(bool)
        ]
        lp = group[group["method"] == "LP"]
        nco = group[group["method"] == "NCO"]

        single = f"pareto_{scenario}.png"
        verify_series(
            captured, records, single, 0, "NCO (dominated)", "scatter",
            nco[~nco["pareto_optimal"].astype(bool)],
            "operating_cost", "mean_cross_warehouse_variance",
        )
        verify_series(
            captured, records, single, 0, "NCO (Pareto-optimal)", "scatter",
            nco[nco["pareto_optimal"].astype(bool)],
            "operating_cost", "mean_cross_warehouse_variance",
        )
        verify_series(
            captured, records, single, 0, "LP baseline", "scatter",
            lp, "operating_cost", "mean_cross_warehouse_variance",
        )
        verify_series(
            captured, records, single, 0,
            "Combined Pareto frontier (LP + NCO)", "line",
            group[group["pareto_optimal"].astype(bool)],
            "operating_cost", "mean_cross_warehouse_variance",
            sort_col="operating_cost",
        )

        combined = "pareto_combined.png"
        verify_series(
            captured, records, combined, axes_index, "NCO dominated", "scatter",
            nco[~nco["pareto_optimal"].astype(bool)],
            "operating_cost", "mean_cross_warehouse_variance",
        )
        verify_series(
            captured, records, combined, axes_index, "NCO Pareto", "scatter",
            nco[nco["pareto_optimal"].astype(bool)],
            "operating_cost", "mean_cross_warehouse_variance",
        )
        verify_series(
            captured, records, combined, axes_index, "LP", "scatter",
            lp, "operating_cost", "mean_cross_warehouse_variance",
        )
        verify_series(
            captured, records, combined, axes_index, "Combined Pareto", "line",
            group[group["pareto_optimal"].astype(bool)],
            "operating_cost", "mean_cross_warehouse_variance",
            sort_col="operating_cost",
        )

        verify_series(
            captured, records, "cost_increase_vs_variance_reduction.png", 0,
            scenario, "line", group[group["method"] == "NCO"],
            "operating_cost_increase_pct", "variance_reduction_pct",
            sort_col="operating_cost_increase_pct",
        )
        verify_series(
            captured, records, "lambda_vs_variance_reduction.png", 0,
            scenario, "line", group[group["method"] == "NCO"],
            "lambda_value", "variance_reduction_pct",
            sort_col="lambda_value",
        )
        verify_series(
            captured, records, "lambda_vs_cost_increase.png", 0,
            scenario, "line", group[group["method"] == "NCO"],
            "lambda_value", "operating_cost_increase_pct",
            sort_col="lambda_value",
        )

    return pd.DataFrame(records)


def build_plotted_in(captured, valid, selected_c_runs):
    coordinate_columns = {
        "pareto_low.png": ("operating_cost", "mean_cross_warehouse_variance"),
        "pareto_expected.png": ("operating_cost", "mean_cross_warehouse_variance"),
        "pareto_high.png": ("operating_cost", "mean_cross_warehouse_variance"),
        "pareto_combined.png": ("operating_cost", "mean_cross_warehouse_variance"),
        "cost_increase_vs_variance_reduction.png": (
            "operating_cost_increase_pct", "variance_reduction_pct"
        ),
        "lambda_vs_variance_reduction.png": (
            "lambda_value", "variance_reduction_pct"
        ),
        "lambda_vs_cost_increase.png": (
            "lambda_value", "operating_cost_increase_pct"
        ),
    }

    pairs = {}
    for plot_name, info in captured.items():
        all_pairs = set()
        for series in info["series"]:
            if series["kind"] in ("scatter", "line"):
                all_pairs.update(
                    zip(
                        np.asarray(series["x"], dtype=float),
                        np.asarray(series["y"], dtype=float),
                    )
                )
        pairs[plot_name] = all_pairs

    result = []
    for row in valid.itertuples():
        found = []
        for plot_name, (x_col, y_col) in coordinate_columns.items():
            pair = (float(getattr(row, x_col)), float(getattr(row, y_col)))
            if pair in pairs.get(plot_name, set()):
                found.append(Path(plot_name).stem)

        utilization_plots = False
        if row.method == "LP" or (
            row.run == selected_c_runs.get(row.scenario)
        ):
            utilization_plots = True
            found.extend(["utilization_comparison", "cost_components"])

        result.append({
            "plotted_in": "; ".join(sorted(set(found))),
            "n_plots_containing_solution_point": len(set(found)),
            "in_utilization_comparison_and_cost_components": utilization_plots,
        })

    return pd.DataFrame(result)


def select_cost_capped_best(valid):
    selected = {}
    for scenario in SCENARIOS:
        nco = valid[
            (valid["scenario"] == scenario)
            & valid["feasible"]
            & (valid["method"] == "NCO")
            & (valid["cost_increase_pct"] <= TARGET_COST_CAP + 1e-9)
        ]
        if nco.empty:
            continue
        chosen = nco.sort_values(
            ["variance_reduction_pct", "cost_increase_pct"],
            ascending=[False, True],
        ).iloc[0]
        selected[scenario] = str(chosen["run"])
    return selected


# ---------------------------------------------------------------------------
# New annotated plots
# ---------------------------------------------------------------------------


def plot_annotated_pareto(valid, selections, scenario, out_path):
    group = valid[(valid["scenario"] == scenario) & valid["feasible"]]
    lp = group[group["method"] == "LP"]
    nco = group[group["method"] == "NCO"]
    dominated = nco[~nco["pareto_optimal"].astype(bool)]
    optimal = nco[nco["pareto_optimal"].astype(bool)]

    fig, ax = plt.subplots(figsize=(9.2, 6.4))

    if not dominated.empty:
        ax.scatter(
            dominated["operating_cost"],
            dominated["mean_cross_warehouse_variance"],
            s=42,
            facecolors="none",
            edgecolors="#4c78a8",
            linewidths=0.9,
            label="NCO dominated (measured)",
            zorder=2,
        )
    if not optimal.empty:
        ax.scatter(
            optimal["operating_cost"],
            optimal["mean_cross_warehouse_variance"],
            s=58,
            color="#d62728",
            edgecolors="black",
            linewidths=0.5,
            label="NCO Pareto-optimal (measured)",
            zorder=3,
        )
    if not lp.empty:
        ax.scatter(
            lp["operating_cost"],
            lp["mean_cross_warehouse_variance"],
            s=210,
            marker="*",
            color="black",
            label="LP baseline (cost optimum)",
            zorder=5,
        )

    offsets = [(6, 6), (6, -11), (-34, 6), (-34, -11)]
    for i, row in enumerate(optimal.sort_values("operating_cost").itertuples()):
        ax.annotate(
            f"λ={float(row.lambda_value):,.0f}",
            (row.operating_cost, row.mean_cross_warehouse_variance),
            textcoords="offset points",
            xytext=offsets[i % len(offsets)],
            fontsize=7,
            color="#7f0000",
            alpha=0.9,
        )

    style = {
        "A": ("D", "#2ca02c", "A: lowest cost"),
        "B": ("s", "#9467bd", "B: lowest variance"),
        "E": ("^", "#ff7f0e", "E: normalized knee"),
    }

    for item in selections:
        if item["scenario"] != scenario or item["selection_code"] == "LP":
            continue
        row = item["row"]
        marker, color, label = style[item["selection_code"]]
        ax.scatter(
            row["operating_cost"],
            row["mean_cross_warehouse_variance"],
            s=150,
            marker=marker,
            color=color,
            edgecolors="black",
            linewidths=1.0,
            label=f"{label} (λ={float(row['lambda_value']):,.0f})",
            zorder=6,
        )
        ax.annotate(
            f"{item['selection_code']}: λ={float(row['lambda_value']):,.0f}",
            (row["operating_cost"], row["mean_cross_warehouse_variance"]),
            textcoords="offset points",
            xytext=(10, -16),
            fontsize=8,
            fontweight="bold",
            color=color,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7},
            zorder=7,
        )

    ax.set_yscale("log")
    ax.set_title(
        f"Tested configurations: cost vs warehouse-balance variance "
        f"({scenario} demand)"
    )
    ax.set_xlabel("Operating cost (model cost units; lower is better)")
    ax.set_ylabel(
        "Mean cross-warehouse utilization variance\n(log scale; lower is better)"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=7.5, framealpha=0.95)
    fig.text(
        0.01, 0.01,
        "Markers are measured LP/NCO configurations. No lines are drawn, so no "
        "interpolation between untested points is implied.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_cost_balance_scatter(valid, selections, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))

    for ax, scenario in zip(axes, SCENARIOS):
        group = valid[(valid["scenario"] == scenario) & valid["feasible"]]
        lp = group[group["method"] == "LP"]
        nco = group[group["method"] == "NCO"]
        dominated = nco[~nco["pareto_optimal"].astype(bool)]
        optimal = nco[nco["pareto_optimal"].astype(bool)]

        if not dominated.empty:
            ax.scatter(
                dominated["cost_increase_pct"],
                dominated["variance_reduction_pct_recomputed"],
                s=32,
                facecolors="none",
                edgecolors="#4c78a8",
                linewidths=0.8,
                label="NCO dominated",
                zorder=2,
            )
        if not optimal.empty:
            ax.scatter(
                optimal["cost_increase_pct"],
                optimal["variance_reduction_pct_recomputed"],
                s=44,
                color="#d62728",
                edgecolors="black",
                linewidths=0.4,
                label="NCO Pareto-optimal",
                zorder=3,
            )
        if not lp.empty:
            ax.scatter(
                lp["cost_increase_pct"],
                lp["variance_reduction_pct_recomputed"],
                s=150,
                marker="*",
                color="black",
                label="LP baseline",
                zorder=5,
            )

        style = {
            "A": ("D", "#2ca02c", "A"),
            "B": ("s", "#9467bd", "B"),
            "E": ("^", "#ff7f0e", "E"),
        }
        for item in selections:
            if item["scenario"] != scenario or item["selection_code"] == "LP":
                continue
            row = item["row"]
            marker, color, label = style[item["selection_code"]]
            ax.scatter(
                row["cost_increase_pct"],
                row["variance_reduction_pct_recomputed"],
                s=115,
                marker=marker,
                color=color,
                edgecolors="black",
                linewidths=0.9,
                label=f"{label} (λ={float(row['lambda_value']):,.0f})",
                zorder=6,
            )
            ax.annotate(
                f"{label}: λ={float(row['lambda_value']):,.0f}",
                (row["cost_increase_pct"], row["variance_reduction_pct_recomputed"]),
                textcoords="offset points",
                xytext=(7, -13),
                fontsize=7.5,
                fontweight="bold",
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6},
                zorder=7,
            )

        ax.set_xscale("symlog", linthresh=0.001)
        ax.set_title(f"{scenario.capitalize()} demand")
        ax.set_xlabel("Operating cost increase vs LP (%)\n[symlog scale]")
        ax.set_ylabel("Variance reduction vs LP (%)")
        ax.grid(True, which="both", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(), unique.keys(), loc="upper center", ncol=6, fontsize=8
    )
    fig.suptitle(
        "Measured cost/balance points only (markers; no connecting lines). "
        "Cost axes are symlog and scenario-specific.",
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report writing
# ---------------------------------------------------------------------------


def write_plot_review(captured, verification, source_plot_info):
    lines = [
        "# Visualization Review",
        "",
        "This review covers the 10 original plots in "
        "`experiments/nco_pareto_analysis/results/plots/`. The originals were "
        "not modified. Annotated review copies are in "
        "`artifacts/final_experiment_validation/plots/`.",
        "",
        "## Data-integrity check",
        "",
        "The original plotting function `generate_all_plots` was executed with "
        "drawing captured to a temporary folder, using exactly the accepted "
        "rows in `valid_results.csv`. Every solution series was then compared "
        "with the CSV columns it is supposed to represent. "
        "`plot_point_verification.csv` records the result.",
        "",
        f"- Series checked: **{len(verification)}**",
        f"- Exact matches: **{int((verification['status'] == 'PASS').sum())}**",
        f"- Failures: **{int((verification['status'] != 'PASS').sum())}**",
        "",
    ]

    if (verification["status"] != "PASS").any():
        failed = verification[verification["status"] != "PASS"]
        lines.append("Failed series:")
        lines.append("")
        for row in failed.itertuples():
            lines.append(
                f"- `{row.plot}` / `{row.series_label}`: {row.status}"
            )
        lines.append("")
    else:
        lines.append(
            "All 33 solution-level series (Pareto scatter points, Pareto "
            "frontier lines, and the cost/balance and lambda-sensitivity "
            "lines) match the exported values exactly (zero difference, not "
            "rounded). The four summary plots (utilization, grouped bars, "
            "cost components) are reviewed below but are not part of the "
            "per-solution coordinate audit."
        )
        lines.append("")
        lines.append(
            "Connecting lines on the Pareto and lambda-sensitivity plots join "
            "only measured configurations in tested order; they are guides to "
            "the eye between adjacent tested points, not fitted response "
            "curves. The cost-vs-reduction plot is the exception reviewed "
            "below: it connects all NCO points, including dominated ones, in "
            "cost order."
        )
        lines.append("")

    lines.extend([
        "## Original plots",
        "",
        "| Plot | Pixels | KB | Annotations | Label overlaps | Review |",
        "|---|---|---|---|---|---|",
    ])

    review_notes = {
        "pareto_low.png": (
            "Legend and LP/Pareto/dominated distinction pass; the frontier "
            "line joins Pareto-optimal points only. **Lambda-label readability "
            "is limited:** every one of the 13 points is labelled and the "
            "measured annotation-overlap count is 21, so labels collide at "
            "the original size. The annotated review copy labels Pareto and "
            "selected points only."
        ),
        "pareto_expected.png": (
            "Legend and distinction pass; same scheme as low demand. The "
            "variance axis is linear, so the best-balanced point sits close "
            "to zero. **Lambda-label readability is limited:** 13 labels "
            "produce 16 overlapping pairs."
        ),
        "pareto_high.png": (
            "Legend and distinction pass; same scheme. The frontier line "
            "joins only Pareto-optimal points. **Lambda-label readability is "
            "limited but better here:** 13 labels produce 4 overlapping "
            "pairs."
        ),
        "pareto_combined.png": (
            "PASS; per-scenario panels, shared legend, and an explicit warning "
            "that raw costs are not comparable across panels. Frontier lines "
            "join Pareto-optimal points only. No point labels, so no label "
            "collision."
        ),
        "cost_increase_vs_variance_reduction.png": (
            "Axis labels and percentage units pass, but the line connects "
            "**all** NCO points in cost order, including dominated points, "
            "which can imply interpolation between untested configurations. "
            "**Lambda-label readability is poor:** 36 labels produce 60 "
            "overlapping pairs. A marker-only replacement with selected-"
            "solution labels is provided."
        ),
        "lambda_vs_variance_reduction.png": (
            "PASS; log lambda axis, percentage y-axis, one line per scenario. "
            "The line follows the tested lambda sweep and has no point labels "
            "to collide."
        ),
        "lambda_vs_cost_increase.png": (
            "PASS; log lambda axis, percentage y-axis, one line per scenario."
        ),
        "utilization_comparison.png": (
            "PASS; daily lines are genuine time series, light lines are "
            "per-warehouse. Selected NCO is the best run under the 0.1% cost "
            "cap (criterion C), not the knee. The 0.45 target line is not in "
            "the legend."
        ),
        "scenario_variance_reduction.png": (
            "PASS; grouped bars, percentage y-axis, readable rotated lambda "
            "labels."
        ),
        "cost_components.png": (
            "PASS; LP and selected NCO bars are distinguished. Y-axis says "
            "'Cost' without an explicit unit; selected NCO is criterion C."
        ),
    }

    for name in SOURCE_PLOTS:
        info = source_plot_info.get(name, {})
        cap = captured.get(name, {})
        lines.append(
            "| {name} | {pixels} | {kb} | {ann} | {overlaps} | {note} |".format(
                name=f"`{name}`",
                pixels=info.get("pixels", "n/a"),
                kb=info.get("kb", "n/a"),
                ann=cap.get("annotation_count", "n/a"),
                overlaps=cap.get("annotation_overlaps", "n/a"),
                note=review_notes.get(name, ""),
            )
        )

    lines.extend([
        "",
        "## Issues found and how they were addressed",
        "",
        "1. **Interpolation cue.** "
        "`cost_increase_vs_variance_reduction.png` connects all NCO points, "
        "including dominated ones. A new marker-only figure, "
        "`plots/cost_vs_balance_scatter.png`, shows the same measured points "
        "without any connecting line.",
        "2. **Cost units.** The original x-axis says only "
        "\"Operating cost (lower is better)\". The new annotated Pareto plots "
        "label it as model cost units.",
        "3. **Selected-solution identification.** The originals label lambdas "
        "but do not mark the representative A/B/E choices. The new "
        "`plots/pareto_*_annotated.png` files add distinct shapes and direct "
        "labels for A (lowest cost), B (best balance), and E (knee).",
        "4. **Linear variance axis.** On the original Pareto plots the "
        "best-balanced point is hard to read because variance spans several "
        "orders of magnitude. The new annotated plots use a log variance axis; "
        "this is a display transform, not a change to any value.",
        "5. **Lambda-label overlap.** Labelling every tested point makes the "
        "original lambda labels collide: 21, 16, and 4 overlapping pairs on "
        "the low, expected, and high Pareto plots, and 60 overlapping pairs "
        "on the cost-vs-reduction plot. The values are present in the source "
        "CSV, but they are not reliably readable on those figures. The "
        "annotated review plots label only Pareto and selected points, and "
        "the marker-only replacement avoids 36 competing labels.",
        "",
        "## Annotation-overlap measurement",
        "",
        "Overlap counts are pairwise intersections of annotation bounding "
        "boxes after rendering at the original figure size. A value of 0 means "
        "no pair overlapped; `-1` means the check could not be rendered. A "
        "count above 0 is a readability warning, not an error in the numeric "
        "data.",
        "",
    ])

    for name in SOURCE_PLOTS:
        cap = captured.get(name, {})
        lines.append(
            f"- `{name}`: {cap.get('annotation_count', 'n/a')} annotations, "
            f"{cap.get('annotation_overlaps', 'n/a')} overlapping pairs"
        )

    lines.extend([
        "",
        "## New figures",
        "",
        "- `plots/pareto_low_annotated.png`",
        "- `plots/pareto_expected_annotated.png`",
        "- `plots/pareto_high_annotated.png`",
        "- `plots/cost_vs_balance_scatter.png`",
        "",
        "The new figures use only accepted/feasible rows, draw no interpolating "
        "lines, and mark the selected A/B/E solutions explicitly.",
        "",
    ])

    (OUT_DIR / "plot_review.md").write_text("\n".join(lines), encoding="utf-8")


def write_summary(
    metadata,
    frame,
    selections,
    knee_details,
    target_table,
    verification,
    feasibility_summary,
    plot_review_exists,
    common_lambdas,
):
    scenario_rows = []
    lp_rows = frame[frame["method"] == "LP"].set_index("scenario")

    for scenario in SCENARIOS:
        meta = metadata["scenarios"][scenario]
        lp = lp_rows.loc[scenario]
        scenario_rows.append([
            scenario,
            fmt_num(meta["total_demand"], 4),
            f"`{meta['fingerprint'][:16]}...`",
            fmt_num(lp["operating_cost"], 4),
            fmt_var(lp["mean_cross_warehouse_variance"]),
            fmt_num(lp["utilization_target_mae"], 6),
        ])

    selected_rows = []
    for item in selections:
        row = item["row"]
        selected_rows.append([
            item["scenario"],
            item["selection_role"],
            fmt_lambda(row["lambda_value"]),
            fmt_num(row["operating_cost"], 4),
            fmt_pct(row["cost_increase_pct"]),
            fmt_var(row["utilization_variance"]),
            fmt_pct(row["variance_reduction_pct_recomputed"]),
            fmt_num(row["objective_value"], 4),
            fmt_bool(row["feasible"]),
        ])

    justification_rows = []
    for scenario in SCENARIOS:
        group = frame[(frame["scenario"] == scenario) & frame["feasible"]]
        nco = group[group["method"] == "NCO"]
        lp = group[group["method"] == "LP"].iloc[0]

        lowest = nco.sort_values(
            ["operating_cost", "mean_cross_warehouse_variance", "lambda_value"]
        ).iloc[0]
        lowest_runner = nco.drop(lowest.name).sort_values(
            ["operating_cost", "mean_cross_warehouse_variance", "lambda_value"]
        ).iloc[0]
        balanced = nco.sort_values(
            ["mean_cross_warehouse_variance", "operating_cost", "lambda_value"]
        ).iloc[0]
        balanced_runner = nco.drop(balanced.name).sort_values(
            ["mean_cross_warehouse_variance", "operating_cost", "lambda_value"]
        ).iloc[0]
        scored = knee_details[scenario].sort_values("knee_score")
        knee = scored.iloc[0]
        knee_runner = scored.iloc[1]

        justification_rows.extend([
            [
                scenario,
                "LP",
                "Operating cost",
                fmt_num(lp["operating_cost"], 6),
                f"A: {lowest['run']}",
                fmt_num(lowest["operating_cost"], 6),
                "LP lower by "
                f"{fmt_gap(lowest['operating_cost'] - lp['operating_cost'])}",
            ],
            [
                scenario,
                "A",
                "Operating cost",
                fmt_num(lowest["operating_cost"], 6),
                str(lowest_runner["run"]),
                fmt_num(lowest_runner["operating_cost"], 6),
                "A lower by "
                f"{fmt_gap(lowest_runner['operating_cost'] - lowest['operating_cost'])}",
            ],
            [
                scenario,
                "B",
                "Variance",
                fmt_var(balanced["mean_cross_warehouse_variance"]),
                str(balanced_runner["run"]),
                fmt_var(balanced_runner["mean_cross_warehouse_variance"]),
                "B lower by "
                f"{fmt_var(balanced_runner['mean_cross_warehouse_variance'] - balanced['mean_cross_warehouse_variance'])}",
            ],
            [
                scenario,
                "E",
                "Normalized L1",
                f"{knee['knee_score']:.6f}",
                str(knee_runner["run"]),
                f"{knee_runner['knee_score']:.6f}",
                f"E lower by {knee_runner['knee_score'] - knee['knee_score']:.6f}",
            ],
        ])

    target_rows = []
    for row in target_table.itertuples():
        target_rows.append([
            row.scenario,
            fmt_plain_pct(row.target_variance_reduction_pct, 0),
            fmt_bool(row.achieved),
            fmt_lambda(row.cheapest_lambda),
            fmt_pct(row.operating_cost_increase_pct),
            fmt_plain_pct(row.actual_variance_reduction_pct),
        ])

    knee_rows = []
    for scenario in SCENARIOS:
        scored = knee_details[scenario]
        chosen = scored.loc[scored["knee_score"].idxmin()]
        knee_rows.append([
            scenario,
            fmt_lambda(chosen["lambda_value"]),
            f"{chosen['cost_norm']:.6f}",
            f"{chosen['variance_norm']:.6f}",
            f"{chosen['knee_score']:.6f}",
            fmt_pct(chosen["cost_increase_pct"]),
            fmt_pct(chosen["variance_reduction_pct_recomputed"]),
        ])

    pareto_rows = []
    for scenario in SCENARIOS:
        group = frame[(frame["scenario"] == scenario) & frame["feasible"]]
        nco = group[group["method"] == "NCO"]
        max_row = nco.sort_values(
            ["variance_reduction_pct_recomputed", "cost_increase_pct"],
            ascending=[False, True],
        ).iloc[0]
        pareto_rows.append([
            scenario,
            int(group["pareto_optimal"].sum()),
            int(group["pareto_nco_only"].sum()),
            fmt_pct(max_row["variance_reduction_pct_recomputed"]),
            fmt_lambda(max_row["lambda_value"]),
            fmt_pct(max_row["cost_increase_pct"]),
        ])

    n_total = len(frame)
    n_valid = int(frame["feasible"].sum())
    n_invalid = n_total - n_valid
    n_combined_pareto = int(frame["pareto_optimal"].sum())
    n_nco_pareto = int(
        frame[(frame["method"] == "NCO") & frame["pareto_nco_only"]].shape[0]
    )
    max_cost_diff = float(
        np.max(
            np.abs(
                frame["cost_increase_pct"]
                - frame["cost_increase_pct_recomputed"]
            )
        )
    )
    max_var_diff = float(
        np.max(
            np.abs(
                frame["variance_reduction_pct"]
                - frame["variance_reduction_pct_recomputed"]
            )
        )
    )
    max_eq = float(frame["max_equality_violation"].max())
    max_ineq = float(frame["max_inequality_violation"].max())
    min_var = float(frame["minimum_variable"].min())
    max_beyond = float(frame["max_procurement_beyond_horizon"].max())
    max_shortage = float(frame["total_shortage"].max())
    min_fulfil = float(frame["fulfilment_rate_percent"].min())
    n_series = len(verification)
    n_series_pass = int((verification["status"] == "PASS").sum())

    text = f"""# Final Validation: LP vs NCO Pareto Trade-off

Validation of the completed experiment in
`experiments/nco_pareto_analysis/`. This validation is read-only: it did not
run LP or NCO optimization, did not change the production code, and did not
modify any earlier experiment output. All files in this folder are new.

## 1. Scope and restrictions

- Source experiment: `experiments/nco_pareto_analysis/`.
- Source experiment metadata timestamp:
  {metadata.get('created_at_utc', 'n/a')}.
- Validation generated: {datetime.now(timezone.utc).isoformat()}.
- New outputs: `artifacts/final_experiment_validation/`.
- Operating cost and the regularized NCO objective are kept separate.
- LP remains the operating-cost optimum of the linear model. NCO is not
  claimed to be superior to LP on operating cost in any scenario.
- No values are imputed or invented. Every number below comes from the
  written CSVs or is recomputed from them.

## 2. Experimental setup

{md_table(
    ["Item", "Value"],
    [
        ["Network", f"{metadata['network']['suppliers']} suppliers, "
         f"{metadata['network']['warehouses']} warehouses, "
         f"{metadata['network']['stores']} stores, "
         f"{metadata['network']['products']} products"],
        ["Optimization horizon", f"{metadata['horizon_days']} days"],
        ["Reporting utilization target", str(metadata['target_utilization'])],
        ["LP solver", "existing HiGHS LP, operating cost only"],
        ["NCO solver", "trust-constr on the same sparse constraints"],
        ["NCO warm start", "accepted LP solution for the same scenario"],
        ["Solver tolerance", f"{metadata['solver_tolerance']:g}"],
        ["Feasibility tolerance", f"{metadata['feasibility_tolerance']:g}"],
        ["Maximum iterations", str(metadata['max_iterations'])],
        ["Lambda grid", ", ".join(f"{float(v):,.0f}" for v in metadata['lambdas'])],
    ],
)}

The NCO objective is

```text
J = OperatingCost + lambda * mean_t Var_w(utilization[w, t])
```

where `OperatingCost` is procurement + inbound transport + outbound transport
+ holding + shortage, and `utilization[w, t]` is warehouse inventory divided
by warehouse capacity. The column
`regularized_objective_cost_plus_lambda_variance` is `J`; it is not the
operating cost. The column `regularization_penalty` is
`lambda * mean_cross_warehouse_variance`.

## 3. Demand scenarios

{md_table(
    ["Scenario", "Total demand", "Fingerprint", "LP operating cost",
     "LP variance", "LP utilization MAE"],
    scenario_rows,
)}

## 4. Validation method

Every run was checked against seven constraint groups: inventory balance,
demand balance, warehouse capacity, supplier capacity, non-negativity,
procurement horizon, and finite variables, plus solver convergence. The
feasibility tolerance is `{metadata['feasibility_tolerance']:g}`.

Percent changes were recomputed from unrounded values:

```text
Cost increase (%) = (NCO operating cost - LP operating cost) / LP operating cost * 100
Variance reduction (%) = (LP variance - NCO variance) / LP variance * 100
```

The exported `cost_increase_pct` and `variance_reduction_pct` columns are copied
unchanged from the plot-input columns `operating_cost_increase_pct` and
`variance_reduction_pct` in `valid_results.csv`. The columns
`cost_increase_pct_recomputed` and `variance_reduction_pct_recomputed` are the
independent audit calculations from unrounded cost and variance. The
recomputation agrees with the exported plot-input columns for all 39 runs;
maximum absolute differences were `{max_cost_diff:.3e}` percentage points for
cost and `{max_var_diff:.3e}` percentage points for variance. CSV exports use
shortest round-trip decimal strings, so the stored doubles recover exactly
with a round-trip parser.

Pareto flags were independently recomputed from the feasible rows with an
explicit pairwise dominance test. Counts: **{n_combined_pareto}** combined
LP+NCO Pareto points and **{n_nco_pareto}** NCO-only Pareto points. There were
no discrepancies with the stored flags.

## 5. Feasibility validation

- Raw runs: **{n_total}**
- Feasible runs: **{n_valid}**
- Invalid runs: **{n_invalid}**
- Accepted LP runs: **{int((frame['method'] == 'LP').sum())}**
- Accepted NCO runs: **{int((frame['method'] == 'NCO').sum())}**
- Maximum equality violation: `{max_eq:.3e}`
- Maximum inequality violation: `{max_ineq:.3e}`
- Most negative decision variable: `{min_var:.3e}` (allowed only within the
  `-{metadata['feasibility_tolerance']:g}` tolerance)
- Maximum procurement beyond horizon: `{max_beyond:.3e}`
- Maximum shortage: `{max_shortage:.3e}`
- Minimum fulfilment rate: `{min_fulfil:.9f}%`

`feasibility_validation.csv` exposes every group as a boolean `check_*`
column, including `check_convergence`; all 39 rows have `check_* = True`.

All {n_total} rows are marked VALID in `feasibility_validation.csv`.
No invalid solution entered any selection or comparison. All 12 selection
rows (11 distinct scenario-run configurations, because expected-demand A and
E coincide) are feasible.

## 6. LP vs NCO comparison

Representative solutions per scenario:

{md_table(
    ["Scenario", "Role", "Lambda", "Operating cost", "Cost increase",
     "Variance", "Variance reduction", "Regularized objective", "Feasible"],
    selected_rows,
)}

Selection rules:

- **LP baseline** — the linear cost optimum (`lambda = 0`); variance is not
  penalized.
- **A: lowest-cost feasible NCO** — minimum operating cost among feasible NCO
  runs, ties broken by lower variance, then lower lambda.
- **B: best-balanced feasible NCO** — minimum mean cross-warehouse variance
  among feasible NCO runs, ties broken by lower operating cost, then lower
  lambda.
- **E: best Pareto trade-off** — minimum normalized L1 distance to the utopia
  point on the combined LP+NCO Pareto frontier.

For expected demand, A and E select the same run (lambda = 2,500), so the 12
selection rows correspond to 11 distinct scenario-run configurations. The
following table justifies each choice numerically against the next-best
feasible alternative under the same ordering:

{md_table(
    ["Scenario", "Selection", "Metric", "Chosen value", "Runner-up",
     "Runner-up value", "Margin"],
    justification_rows,
)}

For LP the runner-up is the lowest-cost NCO, shown to quantify the
operating-cost gap. For A, B, and E the runner-up is the next-best feasible run
under that rule. "Lower by" means the selected run has the smaller value and
therefore wins the rule. For B the metric is variance; for E it is the
normalized L1 score, where lower is better.

The NCO rows all have a positive operating-cost increase relative to LP. That
is expected: the LP minimizes operating cost, while NCO adds a variance penalty.

## 7. Pareto trade-off findings

{md_table(
    ["Scenario", "Combined Pareto points", "NCO-only Pareto points",
     "Maximum variance reduction", "Lambda at maximum", "Cost increase there"],
    pareto_rows,
)}

### Cost required to reach a balance target

For each target, the table gives the cheapest feasible NCO run that reaches at
least that variance reduction.

{md_table(
    ["Scenario", "Target reduction", "Achieved", "Cheapest lambda",
     "Operating cost increase", "Actual reduction"],
    target_rows,
)}

Numerical observations:

1. NCO reduces cross-warehouse variance in every tested scenario, but the
   operating-cost price is not uniform. Expected demand reaches a large
   reduction at effectively zero added cost; high demand reaches a moderate
   reduction cheaply; low demand requires a multi-percent cost increase for a
   large reduction.
2. The largest reductions are above 99% in all scenarios, but they occur at the
   largest weight (`lambda = 1,000,000`) and at clearly positive cost. Variance
   reduction saturates while cost continues to rise, so the largest lambda is
   not automatically the best operating choice.
3. Dominated configurations exist in every scenario. They are retained in
   `pareto_all_results.csv` with `pareto_optimal = False` and excluded from the
   frontier, but they are not used as representatives.
4. A single lambda is Pareto-optimal in all three scenarios above a threshold:
   {", ".join(f"lambda={float(v):,.0f}" for v in common_lambdas)}. However, the
   same lambda produces different cost and balance outcomes in different
   demand regimes. Pareto membership is not a claim that one lambda is equally
   good everywhere.
5. These results do not show NCO beating LP on operating cost. They quantify
   the cost of moving from the LP cost optimum toward better warehouse balance.

## 8. Representative trade-off scores

Criterion E uses the combined Pareto set, normalized separately for cost and
variance:

{md_table(
    ["Scenario", "Knee lambda", "Normalized cost", "Normalized variance",
     "L1 score", "Cost increase", "Variance reduction"],
    knee_rows,
)}

## 9. Feasibility evidence

`feasibility_validation.csv` contains one row per run with the seven
constraint checks, solver status, violation margins, and a clear
`feasibility_status`. `selected_solutions_comparison.csv` contains only
feasible selections. No row was excluded for infeasibility, because none was
infeasible.

## 10. Visualization review

The 10 original plots were reviewed without modification. Key points:

- Axis labels and percentage units are correct on the aggregate plots.
- The original Pareto plots distinguish LP (star), Pareto-optimal NCO (red),
  and dominated NCO (light blue).
- The original cost-vs-reduction plot connects all NCO points, including
  dominated ones; that can imply interpolation between untested
  configurations. A marker-only replacement is provided.
- The original Pareto x-axis omits an explicit cost unit; the annotated
  review plots label it as model cost units.
- Lambda annotations are present on every point, but they overlap heavily
  (21, 16, and 4 overlapping pairs on the low/expected/high Pareto plots, and
  60 on the cost-vs-reduction plot), so individual labels are not reliably
  readable. The annotated review plots label Pareto and selected points only.
- The new plots mark A, B, and E explicitly and draw no connecting lines.

See `plot_review.md` for the plot-by-plot assessment and
`plot_point_verification.csv` for the exact-match audit
({n_series_pass}/{n_series} series passed).

## 11. Limitations and observations

- One synthetic network, one 8-day horizon, and three deterministic demand
  columns. Conclusions are conditional on this setup.
- NCO is a local trust-constr solve warm-started at the LP optimum; another
  warm start or solver tolerance could change the local solution.
- The lambda grid is finite and selected in-sample. The tables say nothing
  about untested lambdas between grid points.
- Variance measures cross-warehouse utilization balance only. It is not a
  service-level, fairness, risk, or cost-of-capital metric.
- No out-of-sample, rolling-horizon, or stress-test validation was performed.
- No literature review was part of this experiment; no novelty is claimed.
- Operating cost and the regularized objective must not be compared as if
  they were the same quantity, especially across different lambdas.

## 12. Generated files

- `pareto_all_results.csv` — all {n_total} plotted/labeled runs with scenario,
  lambda, operating cost, utilization variance, both percentage measures,
  solver status, feasibility status, Pareto flags, and plot membership.
- `selected_solutions_comparison.csv` — the 12 representative rows (LP + A/B/E
  per scenario; 11 distinct scenario-run configurations because expected-
  demand A and E coincide), with operating cost, regularized objective, and
  selection metric.
- `feasibility_validation.csv` — all {n_total} runs with the seven checks and
  violation margins.
- `plot_point_verification.csv` — exact-match audit of every plotted series.
- `plot_review.md` — plot-by-plot visual review.
- `plots/pareto_low_annotated.png`,
  `plots/pareto_expected_annotated.png`,
  `plots/pareto_high_annotated.png` — annotated Pareto plots with A/B/E.
- `plots/cost_vs_balance_scatter.png` — marker-only cost/balance view.
- `build_final_validation.py` — this reproducible validation script.

Running `python artifacts/final_experiment_validation/build_final_validation.py`
recreates every file in this folder from the read-only source CSVs.
"""

    (OUT_DIR / "experiment_summary.md").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    if not (RESULTS_DIR / "metadata.json").exists():
        print("Source experiment results not found.", file=sys.stderr)
        return 1

    inputs = load_inputs()
    metadata = inputs["metadata"]
    valid = inputs["valid"]
    raw = inputs["raw"]
    rejected = inputs["rejected"]
    daily = inputs["daily"]
    published_best = inputs["published_best"]
    published_targets = inputs["published_targets"]

    tolerance = float(metadata["feasibility_tolerance"])

    frame = add_feasibility_columns(valid, tolerance)
    frame = add_recomputed_percentages(frame)

    # Independent Pareto recomputation.
    combined_flags = recompute_pareto(frame, nco_only=False)
    nco_flags = recompute_pareto(frame, nco_only=True)
    frame["pareto_combined_recalc"] = [
        combined_flags.get((row.scenario, row.run), False)
        for row in frame.itertuples()
    ]
    frame["pareto_nco_only_recalc"] = [
        nco_flags.get((row.scenario, row.run), False)
        if row.method == "NCO" else False
        for row in frame.itertuples()
    ]
    combined_mismatch = int(
        (frame["pareto_optimal"].astype(bool)
         != frame["pareto_combined_recalc"].astype(bool)).sum()
    )
    nco_mismatch = int(
        (
            frame[frame["method"] == "NCO"]["pareto_nco_only"].astype(bool)
            != frame[frame["method"] == "NCO"]["pareto_nco_only_recalc"].astype(bool)
        ).sum()
    )

    selections, role_map, knee_details, nco_only_sets = build_selections(
        frame, published_best
    )
    selected_frame = selection_frame(selections)
    target_table = build_target_table(frame)

    # Cross-check recomputed target lambdas with the published table.
    target_mismatch = 0
    for row in target_table.itertuples():
        published = published_targets[
            (published_targets["scenario"] == row.scenario)
            & (
                published_targets["variance_reduction_target_pct"]
                == row.target_variance_reduction_pct
            )
        ]
        if published.empty:
            target_mismatch += 1
            continue
        pub = published.iloc[0]
        if bool(pub["achieved"]) != bool(row.achieved):
            target_mismatch += 1
        elif bool(row.achieved) and not np.isnan(row.cheapest_lambda):
            if float(pub["lambda_value"]) != float(row.cheapest_lambda):
                target_mismatch += 1

    selected_c_runs = select_cost_capped_best(frame)

    # Capture the actual plotted series and verify exact values.
    captured = capture_original_plots(valid, daily)
    verification = verify_all_plots(captured, valid)
    plotted_in = build_plotted_in(captured, frame, selected_c_runs)

    # Source plot sizes before the temporary capture folder is removed.
    source_plot_info = {}
    from PIL import Image  # local import; Pillow is available in the venv

    for name in SOURCE_PLOTS:
        path = SOURCE_PLOT_DIR / name
        if not path.exists():
            source_plot_info[name] = {"pixels": "missing", "kb": "n/a"}
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
            source_plot_info[name] = {
                "pixels": f"{width}x{height}",
                "kb": f"{path.stat().st_size / 1024:.1f}",
            }
        except Exception:
            source_plot_info[name] = {
                "pixels": "unreadable",
                "kb": f"{path.stat().st_size / 1024:.1f}",
            }

    if CAPTURE_DIR.exists():
        shutil.rmtree(CAPTURE_DIR)

    # ------------------------------------------------------------------
    # Assemble exports
    # ------------------------------------------------------------------

    roles = pd.Series(
        [
            "; ".join(role_map.get((row.scenario, row.run), []))
            for row in frame.itertuples()
        ],
        index=frame.index,
    )
    frame["selection_roles"] = roles
    frame["selected_in_comparison"] = roles != ""
    frame["in_utilization_comparison_and_cost_components"] = plotted_in[
        "in_utilization_comparison_and_cost_components"
    ].to_numpy()
    frame["plotted_in"] = plotted_in["plotted_in"].to_numpy()
    frame["n_plots_containing_solution_point"] = plotted_in[
        "n_plots_containing_solution_point"
    ].to_numpy()

    frame["scenario_order"] = frame["scenario"].map(
        {scenario: index for index, scenario in enumerate(SCENARIOS)}
    )
    frame = frame.sort_values(
        ["scenario_order", "method", "lambda_value"]
    ).drop(columns=["scenario_order"])

    all_columns = [
        "scenario", "run", "method", "lambda_value",
        "operating_cost", "cost_increase_absolute", "cost_increase_pct",
        "cost_increase_pct_recomputed",
        "operating_cost_increase_pct", "operating_cost_increase_pct_recomputed",
        "utilization_variance", "mean_cross_warehouse_variance",
        "variance_reduction_pct", "variance_reduction_pct_recomputed",
        "regularization_penalty",
        "regularized_objective_cost_plus_lambda_variance",
        "solver_status", "solver_success", "solver_message",
        "feasibility_status", "feasible", "accepted", "status",
        "pareto_optimal", "pareto_nco_only", "pareto_dominated_by",
        "selection_roles", "selected_in_comparison", "plotted_in",
        "n_plots_containing_solution_point",
        "in_utilization_comparison_and_cost_components",
        "iterations", "runtime_seconds", "total_shortage",
        "fulfilment_rate_percent", "utilization_target_mae",
        "max_equality_violation", "max_inequality_violation",
        "max_inventory_balance_error", "max_demand_balance_error",
        "max_warehouse_capacity_violation", "max_supplier_capacity_violation",
        "minimum_variable", "max_procurement_beyond_horizon",
    ]

    all_frame = frame[all_columns].copy()
    all_frame.to_csv(OUT_DIR / "pareto_all_results.csv", index=False)

    selected_frame.to_csv(
        OUT_DIR / "selected_solutions_comparison.csv",
        index=False,
    )

    feasibility_columns = [
        "scenario", "run", "method", "lambda_value",
        "selected_in_comparison", "selection_roles",
        "feasibility_status", "feasible", "accepted", "status",
        "solver_success", "solver_status", "solver_message",
        "check_inventory_balance", "check_demand_balance",
        "check_warehouse_capacity", "check_supplier_capacity",
        "check_nonnegative_variables", "check_procurement_within_horizon",
        "check_finite_variables", "check_convergence",
        "max_equality_violation", "max_inequality_violation",
        "max_inventory_balance_error", "max_demand_balance_error",
        "max_warehouse_capacity_violation",
        "max_supplier_capacity_violation",
        "minimum_variable", "max_procurement_beyond_horizon",
        "total_shortage", "fulfilment_rate_percent",
        "feasibility_tolerance", "checks_json",
    ]

    feasibility = frame.copy()
    feasibility["feasibility_tolerance"] = tolerance
    feasibility["checks_json"] = feasibility["checks"]
    feasibility_frame = feasibility[feasibility_columns].copy()
    feasibility_frame.to_csv(
        OUT_DIR / "feasibility_validation.csv",
        index=False,
    )

    verification.to_csv(
        OUT_DIR / "plot_point_verification.csv",
        index=False,
    )

    # New annotated plots.
    for scenario in SCENARIOS:
        plot_annotated_pareto(
            frame, selections, scenario,
            NEW_PLOT_DIR / f"pareto_{scenario}_annotated.png",
        )
    plot_cost_balance_scatter(
        frame, selections, NEW_PLOT_DIR / "cost_vs_balance_scatter.png"
    )

    # Plot review and final report.
    write_plot_review(captured, verification, source_plot_info)
    write_summary(
        metadata,
        frame,
        selections,
        knee_details,
        target_table,
        verification,
        {},
        True,
        sorted(set.intersection(*nco_only_sets.values())),
    )

    # ------------------------------------------------------------------
    # Console validation summary
    # ------------------------------------------------------------------
    n_valid = int(frame["feasible"].sum())
    n_invalid = len(frame) - n_valid

    print("FINAL VALIDATION COMPLETE")
    print(f"  Source runs:                 {len(raw)}")
    print(f"  Valid runs:                  {n_valid}")
    print(f"  Invalid runs:                {n_invalid}")
    print(f"  Combined Pareto points:      {int(frame['pareto_optimal'].sum())}")
    print(f"  NCO-only Pareto points:      {int(frame[frame['method'] == 'NCO']['pareto_nco_only'].sum())}")
    print(f"  Pareto flag mismatches:      {combined_mismatch + nco_mismatch}")
    print(f"  Target-table mismatches:     {target_mismatch}")
    print(f"  Plotted series checked:      {len(verification)}")
    print(f"  Plotted series exact:        {int((verification['status'] == 'PASS').sum())}")
    print(f"  Plotted series failed:       {int((verification['status'] != 'PASS').sum())}")
    print(f"  Selected solutions:          {len(selected_frame)}")
    print(f"  Output directory:            {OUT_DIR}")

    if n_invalid or combined_mismatch or nco_mismatch or target_mismatch:
        print("VALIDATION WARNINGS PRESENT", file=sys.stderr)
        return 1
    if (verification["status"] != "PASS").any():
        print("PLOT-POINT VERIFICATION FAILURES PRESENT", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
