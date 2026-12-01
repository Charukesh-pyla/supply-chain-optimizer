"""Publication-quality plots for the Pareto experiment.

All plotted points come from accepted runs only.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


SCENARIOS = ("low", "expected", "high")
SCENARIO_COLORS = {
    "low": "#1f77b4",
    "expected": "#ff7f0e",
    "high": "#2ca02c",
}


def _ensure(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def _scenario_frame(frame, scenario):
    return frame[
        (frame["scenario"] == scenario)
        & frame["accepted"].astype(bool)
    ].copy()


def _label_points(ax, group, x_col, y_col):
    for row in group.itertuples():
        if row.method == "LP":
            label = "LP"
        else:
            label = f"{float(row.lambda_value):,.0f}"
        ax.annotate(
            label,
            (getattr(row, x_col), getattr(row, y_col)),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            alpha=0.85,
        )


def plot_pareto_frontier(frame, scenario, out_path: Path):
    group = _scenario_frame(frame, scenario)
    lp = group[group["method"] == "LP"]
    nco = group[group["method"] == "NCO"]

    fig, ax = plt.subplots(figsize=(8.5, 6))

    if not nco.empty:
        dominated = nco[~nco["pareto_optimal"].astype(bool)]
        optimal = nco[nco["pareto_optimal"].astype(bool)]
        frontier = group[
            group["pareto_optimal"].astype(bool)
        ].sort_values("operating_cost")

        if not dominated.empty:
            ax.scatter(
                dominated["operating_cost"],
                dominated["mean_cross_warehouse_variance"],
                s=55,
                color="#9ecae1",
                edgecolor="#4c78a8",
                linewidth=0.6,
                label="NCO (dominated)",
                zorder=2,
            )

        if not frontier.empty:
            ax.plot(
                frontier["operating_cost"],
                frontier["mean_cross_warehouse_variance"],
                color="#d62728",
                linewidth=1.5,
                alpha=0.8,
                label="Combined Pareto frontier (LP + NCO)",
                zorder=3,
            )

        if not optimal.empty:
            ax.scatter(
                optimal["operating_cost"],
                optimal["mean_cross_warehouse_variance"],
                s=70,
                color="#d62728",
                edgecolor="black",
                linewidth=0.5,
                label="NCO (Pareto-optimal)",
                zorder=4,
            )

    if not lp.empty:
        ax.scatter(
            lp["operating_cost"],
            lp["mean_cross_warehouse_variance"],
            s=120,
            marker="*",
            color="black",
            label="LP baseline",
            zorder=5,
        )

    _label_points(ax, group, "operating_cost", "mean_cross_warehouse_variance")

    ax.set_title(f"Pareto Frontier: Operating Cost vs Variance ({scenario} demand)")
    ax.set_xlabel("Operating cost (lower is better)")
    ax.set_ylabel("Mean cross-warehouse utilization variance (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_combined_pareto(frame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)

    for ax, scenario in zip(axes, SCENARIOS):
        group = _scenario_frame(frame, scenario)
        lp = group[group["method"] == "LP"]
        nco = group[group["method"] == "NCO"]

        if not nco.empty:
            dominated = nco[~nco["pareto_optimal"].astype(bool)]
            optimal = nco[nco["pareto_optimal"].astype(bool)].sort_values(
                "operating_cost"
            )
            frontier = group[
                group["pareto_optimal"].astype(bool)
            ].sort_values("operating_cost")
            if not dominated.empty:
                ax.scatter(
                    dominated["operating_cost"],
                    dominated["mean_cross_warehouse_variance"],
                    s=30,
                    color="#aec7e8",
                    label="NCO dominated",
                )
            if not frontier.empty:
                ax.plot(
                    frontier["operating_cost"],
                    frontier["mean_cross_warehouse_variance"],
                    color="#d62728",
                    linewidth=1.2,
                    label="Combined Pareto",
                )
            if not optimal.empty:
                ax.scatter(
                    optimal["operating_cost"],
                    optimal["mean_cross_warehouse_variance"],
                    s=40,
                    color="#d62728",
                    label="NCO Pareto",
                )

        if not lp.empty:
            ax.scatter(
                lp["operating_cost"],
                lp["mean_cross_warehouse_variance"],
                s=90,
                marker="*",
                color="black",
                label="LP",
            )

        ax.set_title(f"{scenario.capitalize()} demand")
        ax.set_xlabel("Operating cost")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Mean utilization variance (lower better)")
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.legend(uniq.values(), uniq.keys(), loc="upper center", ncol=3, fontsize=8)
    fig.suptitle(
        "Pareto Frontiers by Scenario (raw costs not directly comparable across scenarios)",
        y=1.03,
    )
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cost_vs_variance_reduction(frame, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 6))

    for scenario in SCENARIOS:
        group = _scenario_frame(frame, scenario)
        nco = group[group["method"] == "NCO"].sort_values(
            "operating_cost_increase_pct"
        )
        if nco.empty:
            continue

        ax.plot(
            nco["operating_cost_increase_pct"],
            nco["variance_reduction_pct"],
            marker="o",
            linewidth=1.4,
            markersize=4,
            color=SCENARIO_COLORS[scenario],
            label=scenario,
        )

        for row in nco.itertuples():
            ax.annotate(
                f"{float(row.lambda_value):,.0f}",
                (row.operating_cost_increase_pct, row.variance_reduction_pct),
                textcoords="offset points",
                xytext=(3, 3),
                fontsize=6,
                alpha=0.7,
            )

    ax.axvline(0.1, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="0.1% cost cap")
    ax.axvline(0.5, color="gray", linestyle=":", linewidth=1, alpha=0.7, label="0.5% cost cap")
    ax.set_title("Operating-Cost Increase vs Variance Reduction")
    ax.set_xlabel("Operating cost increase vs LP (%)")
    ax.set_ylabel("Variance reduction vs LP (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_lambda_sensitivity(frame, y_col, title, ylabel, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for scenario in SCENARIOS:
        group = _scenario_frame(frame, scenario)
        nco = group[group["method"] == "NCO"].sort_values("lambda_value")
        if nco.empty:
            continue
        ax.plot(
            nco["lambda_value"],
            nco[y_col],
            marker="o",
            linewidth=1.4,
            markersize=4,
            color=SCENARIO_COLORS[scenario],
            label=scenario,
        )

    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Lambda (log scale)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _select_nco_for_utilization(frame, scenario):
    group = _scenario_frame(frame, scenario)
    nco = group[group["method"] == "NCO"]

    if nco.empty:
        return None

    cap = nco[nco["operating_cost_increase_pct"] <= 0.1 + 1e-9]
    if not cap.empty:
        return cap.sort_values(
            ["variance_reduction_pct", "operating_cost_increase_pct"],
            ascending=[False, True],
        ).iloc[0]

    return nco.sort_values(
        ["operating_cost_increase_pct", "variance_reduction_pct"],
        ascending=[True, False],
    ).iloc[0]


def plot_utilization_comparison(frame, utilization_daily, out_path: Path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    for ax, scenario in zip(axes, SCENARIOS):
        group = _scenario_frame(frame, scenario)
        lp = group[group["method"] == "LP"]
        chosen = _select_nco_for_utilization(frame, scenario)

        if lp.empty or chosen is None:
            ax.set_visible(False)
            continue

        lp_name = lp.iloc[0]["run"]
        nco_name = chosen["run"]

        subset = utilization_daily[
            (utilization_daily["scenario"] == scenario)
            & utilization_daily["run"].isin([lp_name, nco_name])
        ].copy()

        if subset.empty:
            continue

        lp_daily = (
            subset[subset["run"] == lp_name]
            .groupby("day")["utilization"]
            .mean()
        )
        nco_daily = (
            subset[subset["run"] == nco_name]
            .groupby("day")["utilization"]
            .mean()
        )

        ax.plot(lp_daily.index, lp_daily.values, marker="o", label="LP mean utilization")
        ax.plot(
            nco_daily.index,
            nco_daily.values,
            marker="o",
            label=f"NCO {chosen['run']} mean utilization",
        )

        for warehouse in sorted(subset["warehouse"].unique()):
            w_lp = subset[
                (subset["run"] == lp_name) & (subset["warehouse"] == warehouse)
            ].sort_values("day")
            w_nco = subset[
                (subset["run"] == nco_name) & (subset["warehouse"] == warehouse)
            ].sort_values("day")
            ax.plot(w_lp["day"], w_lp["utilization"], alpha=0.2, linewidth=1)
            ax.plot(w_nco["day"], w_nco["utilization"], alpha=0.2, linewidth=1, linestyle="--")

        ax.axhline(0.45, color="gray", linestyle=":", linewidth=1, alpha=0.7)
        ax.set_title(
            f"{scenario.capitalize()}: LP vs selected NCO (lambda={float(chosen['lambda_value']):,.0f})"
        )
        ax.set_ylabel("Utilization")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("Day")
    fig.suptitle("Warehouse Utilization Comparison (light lines: per warehouse)", y=0.995)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_scenario_variance_reduction(frame, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 5.5))

    scenarios = SCENARIOS
    nco = frame[
        (frame["accepted"].astype(bool)) & (frame["method"] == "NCO")
    ].copy()
    lambdas = sorted(nco["lambda_value"].unique())
    x = np.arange(len(lambdas))
    width = 0.25

    for i, scenario in enumerate(scenarios):
        group = nco[nco["scenario"] == scenario].set_index("lambda_value")
        values = [group.loc[lam, "variance_reduction_pct"] if lam in group.index else np.nan for lam in lambdas]
        ax.bar(
            x + (i - 1) * width,
            values,
            width=width,
            label=scenario,
            color=SCENARIO_COLORS[scenario],
            alpha=0.85,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lam:,.0f}" for lam in lambdas], rotation=45, ha="right", fontsize=7)
    ax.set_title("Scenario-wise Variance Reduction by Lambda")
    ax.set_xlabel("Lambda")
    ax.set_ylabel("Variance reduction vs LP (%)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _selected_nco_runs(frame):
    selected = {}
    for scenario in SCENARIOS:
        chosen = _select_nco_for_utilization(frame, scenario)
        if chosen is not None:
            selected[scenario] = chosen
    return selected


def plot_cost_components(frame, out_path: Path):
    selected = _selected_nco_runs(frame)
    components = [
        "procurement_cost",
        "inbound_transport_cost",
        "outbound_transport_cost",
        "holding_cost",
        "shortage_cost",
    ]
    labels = ["Procurement", "Inbound", "Outbound", "Holding", "Shortage"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

    for ax, scenario in zip(axes, SCENARIOS):
        group = _scenario_frame(frame, scenario)
        lp = group[group["method"] == "LP"]
        chosen = selected.get(scenario)
        if lp.empty or chosen is None:
            ax.set_visible(False)
            continue

        runs = [("LP", lp.iloc[0]), (f"NCO {float(chosen['lambda_value']):,.0f}", chosen)]
        x = np.arange(len(labels))
        width = 0.35

        for i, (name, row) in enumerate(runs):
            vals = [float(row[c]) for c in components]
            ax.bar(x + (i - 0.5) * width, vals, width=width, label=name)

        ax.set_title(f"{scenario.capitalize()} demand")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Cost")
    fig.suptitle("Cost Components: LP vs Selected NCO")
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_plots(frame, utilization_daily, plot_dir: Path):
    plot_dir.mkdir(parents=True, exist_ok=True)

    for scenario in SCENARIOS:
        plot_pareto_frontier(
            frame, scenario, plot_dir / f"pareto_{scenario}.png"
        )

    plot_combined_pareto(frame, plot_dir / "pareto_combined.png")
    plot_cost_vs_variance_reduction(
        frame, plot_dir / "cost_increase_vs_variance_reduction.png"
    )
    plot_lambda_sensitivity(
        frame,
        "variance_reduction_pct",
        "Lambda vs Variance Reduction",
        "Variance reduction vs LP (%)",
        plot_dir / "lambda_vs_variance_reduction.png",
    )
    plot_lambda_sensitivity(
        frame,
        "operating_cost_increase_pct",
        "Lambda vs Operating-Cost Increase",
        "Operating cost increase vs LP (%)",
        plot_dir / "lambda_vs_cost_increase.png",
    )
    plot_utilization_comparison(
        frame, utilization_daily, plot_dir / "utilization_comparison.png"
    )
    plot_scenario_variance_reduction(
        frame, plot_dir / "scenario_variance_reduction.png"
    )
    plot_cost_components(frame, plot_dir / "cost_components.png")
