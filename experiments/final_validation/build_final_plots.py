#!/usr/bin/env python
"""Build the 15 final publication-quality figures for the NCO project.

All values are read from existing, already-validated CSVs. This script does
NOT rerun optimisation, forecasting or simulation, and it never overwrites the
original experiment outputs under ``experiments/nco_pareto_analysis`` or
``artifacts/final_experiment_validation``. Every figure is written to the
separate directory ``artifacts/final_report/plots``.

Colour convention used throughout:

- LP baseline        : black star
- Pareto-optimal NCO : dark red circle
- Dominated NCO      : light blue triangle
- Selected roles A/B/E and named curves use distinct colours.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARETO_DIR = PROJECT_ROOT / "experiments" / "nco_pareto_analysis"
FINAL_VAL_DIR = PROJECT_ROOT / "experiments" / "final_validation"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "final_experiment_validation"
OUT_DIR = PROJECT_ROOT / "artifacts" / "final_report" / "plots"
TABLE_DIR = PROJECT_ROOT / "artifacts" / "final_report" / "tables"

SCENARIOS = ("low", "expected", "high")
SCENARIO_LABELS = {"low": "Low demand", "expected": "Expected demand", "high": "High demand"}
SCENARIO_COLORS = {"low": "#1f77b4", "expected": "#ff7f0e", "high": "#2ca02c"}
ROLE_COLORS = {"A": "#9467bd", "B": "#8c564b", "E": "#17becf",
               "A/E": "#e377c2", "LP": "#000000"}
LP_COLOR = "#000000"
PARETO_COLOR = "#b2182b"
DOMINATED_COLOR = "#9ecae1"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)


def _ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, name: str) -> None:
    path = OUT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")


def _load_inputs():
    valid = pd.read_csv(PARETO_DIR / "results" / "raw_results" / "valid_results.csv")
    pareto_all = pd.read_csv(ARTIFACT_DIR / "pareto_all_results.csv")
    selected = pd.read_csv(ARTIFACT_DIR / "selected_solutions_comparison.csv")
    utilization = pd.read_csv(
        PARETO_DIR / "results" / "raw_results" / "warehouse_utilization_daily.csv"
    )
    robustness = pd.read_csv(
        FINAL_VAL_DIR / "results" / "robustness" / "robustness_results.csv"
    )
    network = pd.read_csv(
        FINAL_VAL_DIR / "results" / "network_variants" / "network_variant_results.csv"
    )
    validation_predictions = pd.read_csv(
        PROJECT_ROOT / "artifacts" / "forecasting" / "validation_predictions.csv"
    )
    forecasts = pd.read_csv(
        PROJECT_ROOT / "artifacts" / "forecasting" / "future_demand_forecasts.csv"
    )
    daily_forecasts = pd.read_csv(
        PROJECT_ROOT / "artifacts" / "forecasting" / "daily_demand_forecasts.csv"
    )
    forecast_metrics = pd.read_csv(
        PROJECT_ROOT / "reports" / "final_results" / "tables"
        / "forecasting_model_comparison.csv"
    )
    return (
        valid,
        pareto_all,
        selected,
        utilization,
        robustness,
        network,
        validation_predictions,
        forecasts,
        daily_forecasts,
        forecast_metrics,
    )


def _role_map(selected):
    """Map (scenario, lambda) -> combined role label for A/B/E, LP."""
    roles = {}
    for row in selected.itertuples():
        scenario = row.scenario
        code = str(row.selection_code).strip().upper()
        if code == "LP" or code.startswith("LP"):
            key = (scenario, 0.0)
            roles[key] = "LP"
            continue
        key = (scenario, float(row.lambda_value))
        if key in roles and roles[key] != "LP":
            roles[key] = "/".join(sorted(set(roles[key].split("/")) | {code}))
        else:
            roles[key] = code
    return roles


def _dominance_flags(frame, scenario):
    """Independent combined Pareto recomputation for robustness-endpoint plots."""
    sub = frame[(frame["scenario"] == scenario) & frame["accepted"].astype(bool)]
    sub = sub.reset_index(drop=True)
    flags = []
    for i, row in sub.iterrows():
        dominated = False
        for j, other in sub.iterrows():
            if i == j:
                continue
            tol_c = 1e-9 * max(1.0, abs(float(row.operating_cost)))
            tol_v = 1e-12 * max(1.0, abs(float(row.mean_cross_warehouse_variance)))
            no_worse = (
                other.operating_cost <= row.operating_cost + tol_c
                and other.mean_cross_warehouse_variance <= row.mean_cross_warehouse_variance + tol_v
            )
            strict = (
                other.operating_cost < row.operating_cost - tol_c
                or other.mean_cross_warehouse_variance < row.mean_cross_warehouse_variance - tol_v
            )
            if no_worse and strict:
                dominated = True
                break
        flags.append(not dominated)
    return sub.assign(_pareto=flags)


# ---------------------------------------------------------------------------
# Figure 1: demand scenarios
# ---------------------------------------------------------------------------
def fig_demand_scenarios(forecasts):
    dates = sorted(forecasts["date"].unique())[:8]
    sub = forecasts[forecasts["date"].isin(dates)].copy()
    daily = sub.groupby("date")[["demand_low", "demand_expected", "demand_high"]].sum()
    x = np.arange(len(daily))
    labels = [str(d)[5:] for d in daily.index]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(x, daily["demand_high"], marker="o", color="#d62728", lw=1.6,
            label=f"High (total {sub['demand_high'].sum():,.0f})")
    ax.plot(x, daily["demand_expected"], marker="o", color="#ff7f0e", lw=1.6,
            label=f"Expected (total {sub['demand_expected'].sum():,.0f})")
    ax.plot(x, daily["demand_low"], marker="o", color="#1f77b4", lw=1.6,
            label=f"Low (total {sub['demand_low'].sum():,.0f})")
    ax.fill_between(x, daily["demand_low"], daily["demand_high"], color="#cccccc", alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Daily demand (units)")
    ax.set_xlabel("Optimization day (MM-DD, 2016)")
    ax.set_title("Demand scenarios for the 8-day optimization horizon")
    ax.legend(frameon=False, loc="upper left")
    ax.margins(x=0.02)
    fig.tight_layout()
    _save(fig, "fig01_demand_scenarios.png")


# ---------------------------------------------------------------------------
# Figure 2: forecast validation
# ---------------------------------------------------------------------------
def fig_forecast_validation(v, metrics):
    fig = plt.figure(figsize=(10.0, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1.0, 1.0], wspace=0.35)

    ax0 = fig.add_subplot(gs[0, 0])
    actual_daily = v.groupby("day_index")["actual"].sum()
    light_daily = v.groupby("day_index")["lightgbm"].sum()
    naive_daily = v.groupby("day_index")["seasonal_naive"].sum()
    x = np.arange(len(actual_daily))
    ax0.plot(x, actual_daily.values, color="black", lw=1.8, label="Actual")
    ax0.plot(x, light_daily.values, color="#1f77b4", lw=1.4, ls="--", label="LightGBM")
    ax0.plot(x, naive_daily.values, color="#999999", lw=1.0, ls=":", label="Seasonal naive")
    ax0.set_title("Validation: 28-day daily demand")
    ax0.set_xlabel("Day in validation window")
    ax0.set_ylabel("Units")
    ax0.legend(frameon=False, fontsize=7)

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.scatter(v["actual"], v["lightgbm"], s=8, alpha=0.45, color="#1f77b4", edgecolors="none")
    lim = [0, max(v["actual"].max(), v["lightgbm"].max()) * 1.05]
    ax1.plot(lim, lim, color="black", lw=0.8, ls="--")
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    ax1.set_title("Predicted vs actual (896 series-days)")
    ax1.set_xlabel("Actual units")
    ax1.set_ylabel("Predicted units")
    ax1.set_aspect("equal", adjustable="box")

    ax2 = fig.add_subplot(gs[0, 2])
    names = metrics["model"].tolist()
    xpos = np.arange(len(names))
    width = 0.36
    ax2.bar(xpos - width / 2, metrics["MAE"], width, color="#1f77b4", label="MAE")
    ax2.bar(xpos + width / 2, metrics["RMSE"], width, color="#ff7f0e", label="RMSE")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_ylabel("Error (units)")
    ax2.set_title("Error metrics")
    ax2.legend(frameon=False, fontsize=7)
    for i, (mae, rmse) in enumerate(zip(metrics["MAE"], metrics["RMSE"])):
        ax2.text(i - width / 2, mae + 0.2, f"{mae:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax2.text(i + width / 2, rmse + 0.2, f"{rmse:.2f}", ha="center", va="bottom", fontsize=6.5)

    fig.suptitle("Forecast model validation (LightGBM vs seasonal naive)", y=1.02, fontsize=10)
    fig.tight_layout()
    _save(fig, "fig02_forecast_validation.png")


# ---------------------------------------------------------------------------
# Figure 3: Pareto frontiers (three panels, shared y, log variance)
# ---------------------------------------------------------------------------
def fig_pareto_frontiers(pareto_all, selected):
    roles = _role_map(selected)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), sharey=True)

    for ax, scenario in zip(axes, SCENARIOS):
        sub = pareto_all[
            (pareto_all["scenario"] == scenario) & pareto_all["accepted"].astype(bool)
        ].copy()
        lp = sub[sub["method"] == "LP"]
        nco = sub[sub["method"] == "NCO"]
        pareto = nco[nco["pareto_optimal"].astype(bool)]
        dominated = nco[~nco["pareto_optimal"].astype(bool)]

        ax.scatter(dominated["operating_cost"], dominated["utilization_variance"],
                   marker="^", s=38, color=DOMINATED_COLOR, edgecolors="#6baed6",
                   label="Dominated NCO", zorder=2)
        ax.scatter(pareto["operating_cost"], pareto["utilization_variance"],
                   marker="o", s=46, color=PARETO_COLOR, edgecolors="white",
                   linewidths=0.6, label="Pareto-optimal NCO", zorder=3)
        ax.scatter(lp["operating_cost"], lp["utilization_variance"],
                   marker="*", s=170, color=LP_COLOR, label="LP baseline", zorder=4)

        for row in sub.itertuples():
            lam = 0.0 if row.method == "LP" else float(row.lambda_value)
            role = roles.get((scenario, lam))
            if role is None or role == "LP":
                continue
            ax.scatter([row.operating_cost], [row.utilization_variance], s=95,
                       marker="o", facecolors="none",
                       edgecolors=ROLE_COLORS[role], linewidths=1.6, zorder=5)
            ax.annotate(role, (row.operating_cost, row.utilization_variance),
                        textcoords="offset points", xytext=(6, 6),
                        fontsize=8, color=ROLE_COLORS[role], fontweight="bold")

        ax.set_yscale("log")
        ax.set_title(SCENARIO_LABELS[scenario])
        ax.set_xlabel("Operating cost (model cost units)")
        ax.margins(0.12)

    axes[0].set_ylabel("Mean cross-warehouse\nutilization variance (log scale)")
    handles = [
        Line2D([], [], marker="*", color="none", markerfacecolor=LP_COLOR,
               markersize=12, label="LP baseline"),
        Line2D([], [], marker="o", color="none", markerfacecolor=PARETO_COLOR,
               markersize=7, label="Pareto-optimal NCO"),
        Line2D([], [], marker="^", color="none", markerfacecolor=DOMINATED_COLOR,
               markeredgecolor="#6baed6", markersize=7, label="Dominated NCO"),
    ]
    for role in ("A", "B", "E"):
        handles.append(Line2D([], [], marker="o", color="none", markerfacecolor="none",
                              markeredgecolor=ROLE_COLORS[role], markersize=9,
                              label=f"Role {role}"))
    axes[-1].legend(handles=handles, frameon=False, loc="lower left", fontsize=7)
    fig.suptitle("LP vs NCO Pareto frontiers by demand scenario (lower is better on both axes)", y=1.03)
    fig.tight_layout()
    _save(fig, "fig03_pareto_frontiers.png")


# ---------------------------------------------------------------------------
# Figure 4: lambda sensitivity
# ---------------------------------------------------------------------------
def fig_lambda_sensitivity(valid):
    fig, ax1 = plt.subplots(figsize=(7.4, 4.0))
    ax2 = ax1.twinx()
    ax2.grid(False)
    for scenario in SCENARIOS:
        sub = valid[(valid["scenario"] == scenario) & (valid["method"] == "NCO")].sort_values("lambda_value")
        color = SCENARIO_COLORS[scenario]
        ax1.plot(sub["lambda_value"], sub["operating_cost_increase_pct"], marker="o",
                 ms=3.5, lw=1.4, color=color, label=f"{SCENARIO_LABELS[scenario]} — cost")
        ax1.scatter(sub.loc[sub["pareto_optimal"].astype(bool), "lambda_value"],
                    sub.loc[sub["pareto_optimal"].astype(bool), "operating_cost_increase_pct"],
                    s=42, facecolors="none", edgecolors=color, linewidths=1.1, zorder=4)
        ax2.plot(sub["lambda_value"], sub["variance_reduction_pct"], marker="s",
                 ms=3.2, lw=1.0, ls="--", color=color, alpha=0.55)

    ax1.set_xscale("log")
    ax1.set_xlabel("Regularization weight lambda (log scale)")
    ax1.set_ylabel("Operating cost increase vs LP (%)")
    ax2.set_ylabel("Variance reduction vs LP (%)")
    ax1.axhline(0.1, color="#777777", lw=0.8, ls=":")
    ax1.text(110, 0.1, "0.1% cost cap", fontsize=7, color="#555555", va="bottom")
    ax1.set_title("Lambda sensitivity: cost increase (solid) and variance reduction (dashed)")
    lines = [Line2D([], [], color=SCENARIO_COLORS[s], lw=1.5, label=SCENARIO_LABELS[s]) for s in SCENARIOS]
    lines.append(Line2D([], [], marker="o", color="none", markerfacecolor="none",
                        markeredgecolor="#333333", markersize=7, label="Pareto-optimal NCO"))
    ax1.legend(handles=lines, frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    _save(fig, "fig04_lambda_sensitivity.png")


# ---------------------------------------------------------------------------
# Figure 5: cost for balance targets
# ---------------------------------------------------------------------------
def fig_cost_for_balance_targets():
    targets = pd.read_csv(PARETO_DIR / "results" / "tables" / "cost_for_balance_targets.csv")
    target_values = sorted(targets["variance_reduction_target_pct"].unique())
    x = np.arange(len(target_values))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    for idx, scenario in enumerate(SCENARIOS):
        sub = targets[targets["scenario"] == scenario].set_index("variance_reduction_target_pct")
        vals = []
        for target in target_values:
            row = sub.loc[target]
            vals.append(row["operating_cost_increase_pct"] if bool(row["achieved"]) else np.nan)
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, vals, width, color=SCENARIO_COLORS[scenario],
                      label=SCENARIO_LABELS[scenario], edgecolor="white")
        for bar in bars:
            height = bar.get_height()
            if np.isfinite(height) and height > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, height * 1.05,
                        f"{height:.2f}", ha="center", va="bottom", fontsize=5.6,
                        rotation=0)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:g}%" for t in target_values])
    ax.set_xlabel("Target variance reduction")
    ax.set_ylabel("Minimum operating cost increase vs LP (% , symlog scale)")
    ax.set_title("Cost required to reach each warehouse-balance target")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig05_cost_for_balance_targets.png")


# ---------------------------------------------------------------------------
# Figure 6: cost decomposition LP vs A/B/E
# ---------------------------------------------------------------------------
def fig_cost_decomposition(selected):
    components = ["procurement_cost", "inbound_transport_cost",
                  "outbound_transport_cost", "holding_cost", "shortage_cost"]
    display = ["Procurement", "Inbound transport", "Outbound transport", "Holding", "Shortage"]
    palette = ["#4c72b0", "#55a868", "#c44e52", "#8172b2", "#937860"]

    valid = pd.read_csv(PARETO_DIR / "results" / "raw_results" / "valid_results.csv")
    valid = valid[["scenario", "run", "lambda_value"] + components]
    rows = selected.merge(
        valid, on=["scenario", "run", "lambda_value"], how="left"
    )
    rows = rows.drop_duplicates(subset=["scenario", "run", "lambda_value"]).copy()
    rows["label"] = rows.apply(
        lambda r: "LP" if str(r["selection_code"]).upper().startswith("LP")
        else f"{str(r['selection_code'])} (\u03bb={float(r['lambda_value']):,.0f})",
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    x = np.arange(len(rows))
    bottoms = np.zeros(len(rows))
    for component, label, color in zip(components, display, palette):
        values = rows[component].fillna(0.0).to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottoms, color=color, label=label, width=0.72)
        bottoms += values
    ax.set_xticks(x)
    ax.set_xticklabels(rows["label"], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("Operating cost (model cost units)")
    ax.set_title("Operating-cost decomposition of representative LP and NCO solutions")
    ax.legend(frameon=False, ncol=5, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.14))
    for i, total in enumerate(bottoms):
        ax.text(i, total * 1.01, f"{total:,.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.margins(y=0.16)
    fig.tight_layout()
    _save(fig, "fig06_cost_decomposition.png")


# ---------------------------------------------------------------------------
# Figure 7: solver behaviour
# ---------------------------------------------------------------------------
def fig_solver_behaviour(valid):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    for ax, column, ylabel, title, scale in [
        (axes[0], "iterations", "trust-constr iterations", "Iterations vs lambda", "linear"),
        (axes[1], "runtime_seconds", "Wall-clock runtime (s)", "Runtime vs lambda", "linear"),
    ]:
        for scenario in SCENARIOS:
            sub = valid[(valid["scenario"] == scenario) & (valid["method"] == "NCO")].sort_values("lambda_value")
            ax.plot(sub["lambda_value"], sub[column], marker="o", ms=3.4, lw=1.3,
                    color=SCENARIO_COLORS[scenario], label=SCENARIO_LABELS[scenario])
        ax.set_xscale("log")
        ax.set_xlabel("Regularization weight lambda (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_yscale(scale)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Solver effort increases with the regularization weight", y=1.02)
    fig.tight_layout()
    _save(fig, "fig07_solver_behaviour.png")


# ---------------------------------------------------------------------------
# Figure 8: utilization comparison
# ---------------------------------------------------------------------------
def fig_utilization(utilization, selected):
    scenario = "expected"
    lp = utilization[(utilization["scenario"] == scenario) & (utilization["method"] == "LP")]
    knee_row = selected[
        (selected["scenario"] == scenario)
        & selected["selection_code"].astype(str).str.upper().str.startswith("E")
    ].iloc[0]
    knee_run = knee_row["run"]
    knee = utilization[(utilization["scenario"] == scenario) & (utilization["run"] == knee_run)]
    warehouses = sorted(utilization["warehouse"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True)
    for ax, frame, title in [
        (axes[0], lp, f"LP baseline (lambda = 0)"),
        (axes[1], knee, f"NCO knee (lambda = {float(knee_row['lambda_value']):,.0f})"),
    ]:
        for idx, warehouse in enumerate(warehouses):
            sub = frame[frame["warehouse"] == warehouse].sort_values("day")
            ax.plot(sub["day"], sub["utilization"], marker="o", ms=3.2, lw=1.3,
                    color=plt.cm.tab10(idx), label=warehouse)
        ax.axhline(0.45, color="#555555", lw=0.8, ls=":")
        ax.set_title(title)
        ax.set_xlabel("Optimization day")
        ax.set_ylim(0, 0.55)
    axes[0].set_ylabel("Warehouse utilization (inventory / capacity)")
    axes[1].text(7.9, 0.465, "0.45 target", fontsize=7, color="#555555", ha="right")
    axes[0].legend(frameon=False, fontsize=7, title="Warehouse", title_fontsize=7)
    fig.suptitle("Warehouse utilization trajectories: LP vs NCO (expected demand)", y=1.02)
    fig.tight_layout()
    _save(fig, "fig08_utilization_comparison.png")


# ---------------------------------------------------------------------------
# Figure 9: robustness frontiers (endpoints across realizations)
# ---------------------------------------------------------------------------
def fig_robustness_frontiers(robustness):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), sharey=True)
    for ax, scenario in zip(axes, SCENARIOS):
        sub = robustness[(robustness["scenario"] == scenario) & robustness["accepted"].astype(bool)]
        realizations = sorted(sub["realization"].unique())
        for realization, marker in zip(realizations, ("o", "s", "^", "D")):
            group = sub[sub["realization"] == realization]
            lp = group[group["method"] == "LP"]
            nco = group[group["method"] == "NCO"]
            ax.plot(nco["operating_cost"], nco["mean_cross_warehouse_variance"],
                    marker=marker, ms=3.2, lw=0.8, alpha=0.55,
                    color=plt.cm.viridis(realization / max(1, len(realizations) - 1)),
                    label=f"Realization {realization}")
            ax.scatter(lp["operating_cost"], lp["mean_cross_warehouse_variance"],
                       marker="*", s=90, color="black", zorder=4)
        ax.set_yscale("log")
        ax.set_title(SCENARIO_LABELS[scenario])
        ax.set_xlabel("Operating cost (model cost units)")
        ax.margins(0.1)
    axes[0].set_ylabel("Mean cross-warehouse\nvariance (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="*", color="none", markerfacecolor="black", markersize=11, label="LP baseline"))
    labels.append("LP baseline")
    axes[-1].legend(handles, labels, frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("Demand-perturbation robustness: four residual-bootstrap realizations per scenario", y=1.03)
    fig.tight_layout()
    _save(fig, "fig09_robustness_frontiers.png")


# ---------------------------------------------------------------------------
# Figure 10: Pareto persistence heatmap
# ---------------------------------------------------------------------------
def fig_pareto_persistence(robustness):
    lambdas = sorted(robustness.loc[robustness["method"] == "NCO", "lambda_value"].dropna().unique())
    matrix = np.zeros((len(SCENARIOS), len(lambdas)))
    for i, scenario in enumerate(SCENARIOS):
        for j, lam in enumerate(lambdas):
            sub = robustness[
                (robustness["scenario"] == scenario)
                & (robustness["method"] == "NCO")
                & (robustness["lambda_value"] == lam)
            ]
            matrix[i, j] = sub["pareto_optimal"].astype(bool).mean() if len(sub) else 0.0

    fig, ax = plt.subplots(figsize=(9.2, 2.9))
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_yticks(range(len(SCENARIOS)))
    ax.set_yticklabels([SCENARIO_LABELS[s] for s in SCENARIOS])
    ax.set_xticks(range(len(lambdas)))
    ax.set_xticklabels([f"{lam:,.0f}" for lam in lambdas], rotation=55, ha="right", fontsize=7)
    ax.set_xlabel("Regularization weight lambda")
    ax.set_title("Fraction of realizations where each lambda is Pareto-optimal")
    ax.grid(False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.2f}".rstrip("0").rstrip(".") if value else "0",
                    ha="center", va="center", fontsize=6,
                    color="white" if value > 0.55 else "#222222")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cbar.set_label("Share of 4 realizations", fontsize=8)
    fig.tight_layout()
    _save(fig, "fig10_pareto_persistence.png")


# ---------------------------------------------------------------------------
# Figure 11: knee lambda stability
# ---------------------------------------------------------------------------
def fig_knee_stability(robustness):
    selections = pd.read_csv(FINAL_VAL_DIR / "results" / "robustness" / "robustness_selections.csv")
    knee = selections[selections["criterion"].astype(str).str.startswith("E.")].dropna(subset=["lambda_value"]).copy()
    knee["scenario_name"] = knee["experiment"].str.split("_").str[1]

    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    rng = np.random.default_rng(7)
    for idx, scenario in enumerate(SCENARIOS):
        values = knee[knee["scenario_name"] == scenario]["lambda_value"].to_numpy()
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(idx + jitter, values, s=55, color=SCENARIO_COLORS[scenario],
                   edgecolors="white", zorder=3, label=SCENARIO_LABELS[scenario])
        ax.hlines(np.median(values), idx - 0.28, idx + 0.28,
                  color="black", lw=1.3, zorder=2)
        ax.text(idx, np.median(values) * 1.18, f"median {np.median(values):,.0f}",
                ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(range(len(SCENARIOS)))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in SCENARIOS])
    ax.set_ylabel("Selected knee lambda (log scale)")
    ax.set_title("Knee lambda varies with demand regime and realization")
    ax.margins(x=0.25, y=0.2)
    fig.tight_layout()
    _save(fig, "fig11_knee_lambda_stability.png")


# ---------------------------------------------------------------------------
# Figure 12: network variants
# ---------------------------------------------------------------------------
def fig_network_variants(network):
    variants = sorted(network["network_variant"].unique())
    display = {
        "warehouse_capacity_up_1p25": "WH cap \u00d71.25",
        "warehouse_capacity_down_0p80": "WH cap \u00d70.80",
        "supplier_capacity_down_0p75": "Supplier cap \u00d70.75",
    }
    colors = {
        "warehouse_capacity_up_1p25": "#2ca02c",
        "warehouse_capacity_down_0p80": "#ff7f0e",
        "supplier_capacity_down_0p75": "#d62728",
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for variant in variants:
        sub = network[(network["network_variant"] == variant)
                      & (network["method"] == "NCO")].sort_values("lambda_value")
        ax.plot(sub["operating_cost_increase_pct"], sub["variance_reduction_pct"],
                marker="o", ms=3.6, lw=1.3, color=colors.get(variant, "#333333"),
                label=display.get(variant, variant))
        end = sub.iloc[-1]
        ax.annotate(display.get(variant, variant),
                    (end["operating_cost_increase_pct"], end["variance_reduction_pct"]),
                    textcoords="offset points", xytext=(5, -9), fontsize=6.8,
                    color=colors.get(variant, "#333333"))
    ax.set_xlabel("Operating cost increase vs LP (%)")
    ax.set_ylabel("Variance reduction vs LP (%)")
    ax.set_title("Alternative-network validation (expected demand, 8-day horizon)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.margins(x=0.12)
    fig.tight_layout()
    _save(fig, "fig12_network_variants.png")


# ---------------------------------------------------------------------------
# Figure 13: lambda-selection strategies
# ---------------------------------------------------------------------------
def fig_lambda_strategies(valid):
    lambdas = sorted(valid.loc[valid["method"] == "NCO", "lambda_value"].dropna().unique())
    rows = []
    # Fixed-weight strategies
    for lam in lambdas:
        sub = valid[(valid["method"] == "NCO") & (valid["lambda_value"] == lam)]
        if len(sub) != len(SCENARIOS):
            continue
        rows.append({
            "strategy": "Fixed",
            "weight": f"{lam:,.0f}",
            "mean_cost_increase_pct": sub["operating_cost_increase_pct"].mean(),
            "worst_cost_increase_pct": sub["operating_cost_increase_pct"].max(),
            "mean_variance_reduction_pct": sub["variance_reduction_pct"].mean(),
            "worst_variance_reduction_pct": sub["variance_reduction_pct"].min(),
        })
    # Demand-dependent knee (existing deterministic knees)
    knees = {"low": 50_000.0, "expected": 2_500.0, "high": 25_000.0}
    chosen = valid[(valid["method"] == "NCO")
                   & valid.apply(lambda r: r["lambda_value"] == knees[r["scenario"]], axis=1)]
    rows.append({
        "strategy": "Demand-dependent knee",
        "weight": "per scenario",
        "mean_cost_increase_pct": chosen["operating_cost_increase_pct"].mean(),
        "worst_cost_increase_pct": chosen["operating_cost_increase_pct"].max(),
        "mean_variance_reduction_pct": chosen["variance_reduction_pct"].mean(),
        "worst_variance_reduction_pct": chosen["variance_reduction_pct"].min(),
    })
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_DIR / "lambda_strategy_comparison.csv", index=False)

    fixed = table[table["strategy"] == "Fixed"].copy()
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.scatter(fixed["mean_variance_reduction_pct"], fixed["mean_cost_increase_pct"],
               s=48, color="#1f77b4", label="Fixed weight (all scenarios)", zorder=3)
    for row in fixed.itertuples():
        ax.annotate(row.weight, (row.mean_variance_reduction_pct, row.mean_cost_increase_pct),
                    textcoords="offset points", xytext=(5, 4), fontsize=6)
    adaptive = table[table["strategy"] == "Demand-dependent knee"].iloc[0]
    ax.scatter([adaptive["mean_variance_reduction_pct"]], [adaptive["mean_cost_increase_pct"]],
               s=160, marker="*", color="#d62728",
               label="Demand-dependent knee", zorder=4)
    ax.annotate("per-scenario knee",
                (adaptive["mean_variance_reduction_pct"], adaptive["mean_cost_increase_pct"]),
                textcoords="offset points", xytext=(8, -12), fontsize=7, color="#d62728")
    ax.set_xlabel("Mean variance reduction across scenarios (%)")
    ax.set_ylabel("Mean operating cost increase across scenarios (%)")
    ax.set_title("Fixed vs demand-dependent lambda selection")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.margins(0.12)
    fig.tight_layout()
    _save(fig, "fig13_lambda_strategies.png")


# ---------------------------------------------------------------------------
# Figure 14: summary dashboard
# ---------------------------------------------------------------------------
def fig_summary_dashboard(selected):
    fig = plt.figure(figsize=(10.4, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.32)

    ax0 = fig.add_subplot(gs[0, 0])
    labels, cost_inc, var_red = [], [], []
    for scenario in SCENARIOS:
        sub = selected[selected["scenario"] == scenario]
        knee = sub[sub["selection_code"].astype(str).str.upper().str.startswith("E")]
        if knee.empty:
            continue
        row = knee.iloc[0]
        labels.append(scenario.capitalize())
        cost_inc.append(row["cost_increase_pct"])
        var_red.append(row["variance_reduction_pct"])
    x = np.arange(len(labels))
    width = 0.36
    ax0.bar(x - width / 2, cost_inc, width, color="#d62728", label="Cost increase (%)")
    ax0.bar(x + width / 2, var_red, width, color="#1f77b4", label="Variance reduction (%)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_title("Knee trade-off by scenario")
    ax0.legend(frameon=False, fontsize=7, loc="upper left")
    ax0.set_ylim(0, 115)
    for i, (c, v) in enumerate(zip(cost_inc, var_red)):
        ax0.text(i - width / 2, c + 2, f"{c:.3f}", ha="center", va="bottom", fontsize=6.5)
        ax0.text(i + width / 2, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)

    ax1 = fig.add_subplot(gs[0, 1])
    lp_costs = []
    knee_costs = []
    for scenario in SCENARIOS:
        sub = selected[selected["scenario"] == scenario]
        lp = sub[sub["selection_code"].astype(str).str.upper().str.startswith("LP")]
        knee = sub[sub["selection_code"].astype(str).str.upper().str.startswith("E")]
        lp_costs.append(float(lp["operating_cost"].iloc[0]))
        knee_costs.append(float(knee["operating_cost"].iloc[0]))
    x = np.arange(len(SCENARIOS))
    ax1.bar(x - 0.18, lp_costs, 0.36, color="#777777", label="LP")
    ax1.bar(x + 0.18, knee_costs, 0.36, color="#17becf", label="NCO knee")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.capitalize() for s in SCENARIOS])
    ax1.set_yscale("log")
    ax1.set_ylabel("Operating cost (log scale)")
    ax1.set_title("LP vs NCO knee operating cost")
    ax1.legend(frameon=False, fontsize=7)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    lines = [
        "Headline results",
        "",
        "\u2022 LP is the operating-cost optimum",
        "  in every scenario.",
        "\u2022 NCO reduces variance at a",
        "  demand-dependent cost.",
        "\u2022 Expected demand: large variance",
        "  reduction at negligible cost.",
        "\u2022 Low demand: multi-percent cost",
        "  increase for large reduction.",
        "\u2022 No single lambda is best for",
        "  all demand regimes.",
    ]
    ax2.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
             fontsize=8.3, family="DejaVu Sans", transform=ax2.transAxes)

    fig.suptitle("Summary: cost and balance outcomes for the selected NCO solutions", y=1.03)
    fig.tight_layout()
    _save(fig, "fig14_summary_dashboard.png")


# ---------------------------------------------------------------------------
# Figure 15: numerical validation margins
# ---------------------------------------------------------------------------
def fig_validation_margins(valid, robustness, network):
    groups = [
        ("Deterministic\nmain experiment", valid[valid["method"] == "NCO"]),
        ("Demand\nrobustness", robustness[robustness["method"] == "NCO"]),
        ("Network\nvariants", network[network["method"] == "NCO"]),
    ]
    names = [name for name, _ in groups]
    eq = [float(frame["max_equality_violation"].max()) for _, frame in groups]
    ineq = [float(frame["max_inequality_violation"].max()) for _, frame in groups]
    neg = [abs(float(frame["minimum_variable"].min())) for _, frame in groups]

    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.bar(x - width, eq, width, color="#1f77b4", label="Max equality violation")
    ax.bar(x, ineq, width, color="#ff7f0e", label="Max inequality violation")
    ax.bar(x + width, neg, width, color="#d62728", label="Largest negative variable (abs)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Violation magnitude (log scale)")
    ax.set_title("Numerical feasibility margins against the 1e-06 tolerance")
    ax.axhline(1e-6, color="black", lw=0.9, ls="--")
    ax.text(2.42, 1.4e-6, "1e-06 tolerance", fontsize=7, ha="right")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.margins(y=0.25)
    fig.tight_layout()
    _save(fig, "fig15_validation_margins.png")


# ---------------------------------------------------------------------------
# Plot audit table
# ---------------------------------------------------------------------------
def write_plot_manifest():
    records = []
    for path in sorted(OUT_DIR.glob("fig*.png")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append({
            "figure": path.name,
            "bytes": path.stat().st_size,
            "sha256": digest,
        })
    frame = pd.DataFrame(records)
    frame.to_csv(TABLE_DIR / "final_plot_manifest.csv", index=False)
    print(f"\n{len(frame)} figures written to {OUT_DIR}")


def main():
    _ensure_dirs()
    (
        valid,
        pareto_all,
        selected,
        utilization,
        robustness,
        network,
        validation_predictions,
        forecasts,
        daily_forecasts,
        forecast_metrics,
    ) = _load_inputs()

    fig_demand_scenarios(forecasts)
    fig_forecast_validation(validation_predictions, forecast_metrics)
    fig_pareto_frontiers(pareto_all, selected)
    fig_lambda_sensitivity(valid)
    fig_cost_for_balance_targets()
    fig_cost_decomposition(selected)
    fig_solver_behaviour(valid)
    fig_utilization(utilization, selected)
    fig_robustness_frontiers(robustness)
    fig_pareto_persistence(robustness)
    fig_knee_stability(robustness)
    fig_network_variants(network)
    fig_lambda_strategies(valid)
    fig_summary_dashboard(selected)
    fig_validation_margins(valid, robustness, network)
    write_plot_manifest()


if __name__ == "__main__":
    main()
