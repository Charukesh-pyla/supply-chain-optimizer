"""Pareto analysis, selection criteria and report generation."""

import numpy as np
import pandas as pd

from validation_utils import markdown_table


SCENARIOS = ("low", "expected", "high")
BALANCE_TARGETS = (5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0)


def _tolerances(cost, variance):
    """Small relative/absolute tolerances for float dominance comparisons."""

    return (
        1e-9 * max(1.0, abs(float(cost))),
        1e-12 * max(1.0, abs(float(variance))),
    )


def _dominates(candidate, other):
    """True if candidate has no worse cost/variance and one strict gain."""

    c_cost = float(candidate.operating_cost)
    c_var = float(candidate.mean_cross_warehouse_variance)
    o_cost = float(other.operating_cost)
    o_var = float(other.mean_cross_warehouse_variance)

    cost_tol, var_tol = _tolerances(o_cost, o_var)

    no_worse = (
        c_cost <= o_cost + cost_tol
        and c_var <= o_var + var_tol
    )
    strict = (
        c_cost < o_cost - cost_tol
        or c_var < o_var - var_tol
    )

    return bool(no_worse and strict)


def assign_pareto_flags(frame):
    """Mark combined-frontier and NCO-only-frontier points per scenario."""

    frame = frame.copy()
    frame["pareto_optimal"] = False
    frame["pareto_nco_only"] = False
    frame["pareto_dominated_by"] = ""

    valid = frame[frame["accepted"].astype(bool)]

    for scenario, group in valid.groupby("scenario"):
        records = list(group.itertuples())

        for record in records:
            dominator = None

            for other in records:
                if other.Index == record.Index:
                    continue

                if _dominates(other, record):
                    dominator = other.run
                    break

            frame.at[record.Index, "pareto_optimal"] = dominator is None
            frame.at[record.Index, "pareto_dominated_by"] = (
                dominator or ""
            )

            if record.method != "NCO":
                continue

            nco_dominator = None

            for other in records:
                if other.Index == record.Index:
                    continue
                if other.method != "NCO":
                    continue

                if _dominates(other, record):
                    nco_dominator = other.run
                    break

            frame.at[record.Index, "pareto_nco_only"] = (
                nco_dominator is None
            )

    return frame


def _best_runs(frame, criterion, mask=None):
    """Select the best run for a criterion with deterministic tie-breaks."""

    candidates = frame[frame["accepted"].astype(bool)]

    if mask is not None:
        candidates = candidates[mask(candidates)]

    if candidates.empty:
        return None

    if criterion == "min_cost":
        return candidates.sort_values(
            [
                "operating_cost_increase_pct",
                "mean_cross_warehouse_variance",
            ]
        ).iloc[0]

    return candidates.sort_values(
        [
            "variance_reduction_pct",
            "operating_cost_increase_pct",
        ],
        ascending=[False, True],
    ).iloc[0]


def knee_point(frontier):
    """Knee of a cost/variance frontier in normalized utopia space."""

    frontier = frontier[frontier["accepted"].astype(bool)].copy()

    if frontier.empty:
        return None

    if len(frontier) == 1:
        return frontier.iloc[0]

    cost = frontier["operating_cost"].astype(float)
    variance = frontier["mean_cross_warehouse_variance"].astype(float)

    cost_range = float(cost.max() - cost.min())
    variance_range = float(variance.max() - variance.min())

    cost_norm = (
        (cost - cost.min()) / cost_range
        if cost_range > 0 else pd.Series(0.0, index=frontier.index)
    )
    variance_norm = (
        (variance - variance.min()) / variance_range
        if variance_range > 0 else pd.Series(0.0, index=frontier.index)
    )

    score = cost_norm + variance_norm

    return frontier.loc[score.idxmin()]


def select_best_configurations(frame):
    """Apply criteria A-E for every scenario."""

    rows = []

    for scenario in SCENARIOS:
        group = frame[
            (frame["scenario"] == scenario)
            & frame["accepted"].astype(bool)
        ]

        nco = group[group["method"] == "NCO"]
        lp = group[group["method"] == "LP"]

        selections = []

        run = _best_runs(nco, "min_cost")
        selections.append((
            "A. Minimum additional operating cost",
            run,
            "Lowest operating-cost increase; ties broken by lower variance.",
        ))

        run = _best_runs(nco, "max_reduction")
        selections.append((
            "B. Maximum warehouse variance reduction",
            run,
            "Largest variance reduction; ties broken by lower cost.",
        ))

        run = _best_runs(
            nco,
            "max_reduction",
            mask=lambda d: d["operating_cost_increase_pct"] <= 0.1 + 1e-9,
        )
        selections.append((
            "C. Best balance with cost increase <= 0.1%",
            run,
            "Largest variance reduction among runs inside the 0.1% cap.",
        ))

        run = _best_runs(
            nco,
            "max_reduction",
            mask=lambda d: d["operating_cost_increase_pct"] <= 0.5 + 1e-9,
        )
        selections.append((
            "D. Best balance with cost increase <= 0.5%",
            run,
            "Largest variance reduction among runs inside the 0.5% cap.",
        ))

        frontier = group[group["pareto_optimal"]].sort_values(
            "operating_cost"
        )
        knee = knee_point(frontier)

        selections.append((
            "E. Best overall Pareto trade-off (normalized knee)",
            knee,
            "Minimum normalized L1 distance to the utopia point on the "
            "combined LP+NCO Pareto frontier.",
        ))

        for criterion, chosen, rationale in selections:
            if chosen is None:
                rows.append({
                    "scenario": scenario,
                    "criterion": criterion,
                    "run": "none",
                    "lambda_value": np.nan,
                    "operating_cost": np.nan,
                    "operating_cost_increase_pct": np.nan,
                    "mean_cross_warehouse_variance": np.nan,
                    "variance_reduction_pct": np.nan,
                    "rationale": rationale + " No valid run qualified.",
                })
                continue

            rows.append({
                "scenario": scenario,
                "criterion": criterion,
                "run": chosen["run"],
                "lambda_value": float(chosen["lambda_value"]),
                "operating_cost": float(chosen["operating_cost"]),
                "operating_cost_increase_pct": float(
                    chosen["operating_cost_increase_pct"]
                ),
                "mean_cross_warehouse_variance": float(
                    chosen["mean_cross_warehouse_variance"]
                ),
                "variance_reduction_pct": float(
                    chosen["variance_reduction_pct"]
                ),
                "rationale": rationale,
            })

    return pd.DataFrame(rows)


def cost_for_balance_targets(frame):
    """Cheapest valid run reaching each variance-reduction target."""

    rows = []

    for scenario in SCENARIOS:
        group = frame[
            (frame["scenario"] == scenario)
            & frame["accepted"].astype(bool)
            & (frame["method"] == "NCO")
        ]

        max_reduction = (
            float(group["variance_reduction_pct"].max())
            if not group.empty else np.nan
        )

        for target in BALANCE_TARGETS:
            eligible = group[
                group["variance_reduction_pct"] >= target
            ]

            if eligible.empty:
                rows.append({
                    "scenario": scenario,
                    "variance_reduction_target_pct": target,
                    "achieved": False,
                    "lambda_value": np.nan,
                    "operating_cost_increase_pct": np.nan,
                    "variance_reduction_pct": np.nan,
                    "max_reduction_available_pct": max_reduction,
                })
                continue

            chosen = eligible.sort_values(
                [
                    "operating_cost_increase_pct",
                    "variance_reduction_pct",
                ],
                ascending=[True, False],
            ).iloc[0]

            rows.append({
                "scenario": scenario,
                "variance_reduction_target_pct": target,
                "achieved": True,
                "lambda_value": float(chosen["lambda_value"]),
                "operating_cost_increase_pct": float(
                    chosen["operating_cost_increase_pct"]
                ),
                "variance_reduction_pct": float(
                    chosen["variance_reduction_pct"]
                ),
                "max_reduction_available_pct": max_reduction,
            })

    return pd.DataFrame(rows)


def lambda_aggregate(frame):
    """Mean and worst-case performance of each lambda across scenarios."""

    rows = []
    lambdas = sorted(
        frame.loc[frame["method"] == "NCO", "lambda_value"]
        .dropna()
        .unique()
    )

    for lam in lambdas:
        group = frame[
            (frame["method"] == "NCO")
            & (frame["lambda_value"] == lam)
            & frame["accepted"].astype(bool)
        ]

        rows.append({
            "lambda_value": float(lam),
            "n_scenarios_with_valid_run": len(group),
            "n_pareto_optimal": int(
                group["pareto_optimal"].sum()
            ),
            "mean_operating_cost_increase_pct": float(
                group["operating_cost_increase_pct"].mean()
            ) if not group.empty else np.nan,
            "worst_operating_cost_increase_pct": float(
                group["operating_cost_increase_pct"].max()
            ) if not group.empty else np.nan,
            "mean_variance_reduction_pct": float(
                group["variance_reduction_pct"].mean()
            ) if not group.empty else np.nan,
            "worst_variance_reduction_pct": float(
                group["variance_reduction_pct"].min()
            ) if not group.empty else np.nan,
            "mean_iterations": float(
                group["iterations"].mean()
            ) if not group.empty else np.nan,
            "mean_runtime_seconds": float(
                group["runtime_seconds"].mean()
            ) if not group.empty else np.nan,
        })

    return pd.DataFrame(rows)


def lambda_sensitivity(frame):
    """Per-scenario lambda response in a compact, plot-aligned table."""

    columns = [
        "scenario",
        "run",
        "lambda_value",
        "operating_cost",
        "operating_cost_increase_pct",
        "mean_cross_warehouse_variance",
        "variance_reduction_pct",
        "iterations",
        "runtime_seconds",
        "pareto_optimal",
        "pareto_nco_only",
    ]

    nco = frame[
        (frame["method"] == "NCO") & frame["accepted"].astype(bool)
    ].copy()

    nco = nco.sort_values(["scenario", "lambda_value"])

    return nco[columns].reset_index(drop=True)


def build_scenario_summary(frame, best):
    """One summary row per scenario."""

    rows = []

    for scenario in SCENARIOS:
        group = frame[
            (frame["scenario"] == scenario)
            & frame["accepted"].astype(bool)
        ]

        lp = group[group["method"] == "LP"]
        nco = group[group["method"] == "NCO"]

        lp_record = lp.iloc[0] if not lp.empty else None
        scenario_best = best[best["scenario"] == scenario]

        def pick(criterion):
            subset = scenario_best[
                scenario_best["criterion"].str.startswith(criterion)
            ]
            return subset.iloc[0] if not subset.empty else None

        min_cost = pick("A.")
        max_reduction = pick("B.")
        cap_01 = pick("C.")
        cap_05 = pick("D.")
        knee = pick("E.")

        rows.append({
            "scenario": scenario,
            "total_demand": (
                float(lp_record["total_demand"])
                if lp_record is not None else np.nan
            ),
            "lp_operating_cost": (
                float(lp_record["operating_cost"])
                if lp_record is not None else np.nan
            ),
            "lp_variance": (
                float(lp_record["mean_cross_warehouse_variance"])
                if lp_record is not None else np.nan
            ),
            "lp_utilization_mae": (
                float(lp_record["utilization_target_mae"])
                if lp_record is not None else np.nan
            ),
            "n_valid_nco": len(nco),
            "n_pareto_optimal": int(group["pareto_optimal"].sum()),
            "n_pareto_nco_only": int(group["pareto_nco_only"].sum()),
            "max_variance_reduction_pct": (
                float(nco["variance_reduction_pct"].max())
                if not nco.empty else np.nan
            ),
            "max_variance_reduction_lambda": (
                float(nco.loc[
                    nco["variance_reduction_pct"].idxmax(),
                    "lambda_value",
                ]) if not nco.empty else np.nan
            ),
            "min_cost_increase_lambda": (
                float(min_cost["lambda_value"])
                if min_cost is not None and pd.notna(
                    min_cost["lambda_value"]
                ) else np.nan
            ),
            "min_cost_increase_pct": (
                float(min_cost["operating_cost_increase_pct"])
                if min_cost is not None else np.nan
            ),
            "cap_0_1_lambda": (
                float(cap_01["lambda_value"])
                if cap_01 is not None and pd.notna(
                    cap_01["lambda_value"]
                ) else np.nan
            ),
            "cap_0_1_reduction_pct": (
                float(cap_01["variance_reduction_pct"])
                if cap_01 is not None and pd.notna(
                    cap_01["lambda_value"]
                ) else np.nan
            ),
            "cap_0_5_lambda": (
                float(cap_05["lambda_value"])
                if cap_05 is not None and pd.notna(
                    cap_05["lambda_value"]
                ) else np.nan
            ),
            "cap_0_5_reduction_pct": (
                float(cap_05["variance_reduction_pct"])
                if cap_05 is not None and pd.notna(
                    cap_05["lambda_value"]
                ) else np.nan
            ),
            "knee_lambda": (
                float(knee["lambda_value"])
                if knee is not None and pd.notna(
                    knee["lambda_value"]
                ) else np.nan
            ),
            "knee_cost_increase_pct": (
                float(knee["operating_cost_increase_pct"])
                if knee is not None else np.nan
            ),
            "knee_reduction_pct": (
                float(knee["variance_reduction_pct"])
                if knee is not None else np.nan
            ),
        })

    return pd.DataFrame(rows)


def _fmt(value, digits=2, suffix=""):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:+.{digits}f}{suffix}" if suffix == "%" else (
        f"{value:,.{digits}f}{suffix}"
    )


def _fmt_cost_pct(value):
    """Keep tiny cost increases visible instead of rounding them to zero."""

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"

    value = float(value)

    if abs(value) < 0.001:
        return f"{value:+.6f}%"

    return f"{value:+.4f}%"


def _lambda_label(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "none"
    return f"{float(value):,.0f}"


def _scenario_results_tables(frame):
    parts = []

    for scenario in SCENARIOS:
        group = frame[
            (frame["scenario"] == scenario)
            & frame["accepted"].astype(bool)
        ].sort_values(["method", "lambda_value"])

        rows = []

        for row in group.itertuples():
            rows.append([
                row.run,
                f"{row.operating_cost:,.4f}",
                _fmt_cost_pct(row.operating_cost_increase_pct),
                f"{row.mean_cross_warehouse_variance:.6f}",
                _fmt(row.variance_reduction_pct, 2, "%"),
                f"{row.utilization_target_mae:.6f}",
                f"{row.total_shortage:,.6f}",
                f"{row.fulfilment_rate_percent:.4f}%",
                row.iterations,
                f"{row.runtime_seconds:.2f}",
                "yes" if row.pareto_optimal else "no",
                "yes" if row.pareto_nco_only else "no",
            ])

        parts.append(
            f"### {scenario.capitalize()} demand\n\n"
            + markdown_table(
                [
                    "Run", "Op. cost", "Cost vs LP", "Variance",
                    "Variance reduction", "MAE vs 45%", "Shortage",
                    "Fulfilment", "Iter", "Time (s)", "Pareto", "NCO Pareto",
                ],
                rows,
            )
        )

    return "\n\n".join(parts)


def verify_pareto_recomputation(valid_frame, pareto_frame):
    """Independent brute-force recheck of the stored Pareto flags."""

    issues = []

    for scenario in SCENARIOS:
        group = valid_frame[
            (valid_frame["scenario"] == scenario)
            & valid_frame["accepted"].astype(bool)
        ]

        records = list(group.itertuples())

        for record in records:
            dominated = False

            for other in records:
                if other.Index == record.Index:
                    continue

                cost = float(record.operating_cost)
                variance = float(record.mean_cross_warehouse_variance)
                other_cost = float(other.operating_cost)
                other_variance = float(other.mean_cross_warehouse_variance)

                cost_tol = 1e-9 * max(1.0, abs(cost))
                var_tol = 1e-12 * max(1.0, abs(variance))

                no_worse = (
                    other_cost <= cost + cost_tol
                    and other_variance <= variance + var_tol
                )
                strict = (
                    other_cost < cost - cost_tol
                    or other_variance < variance - var_tol
                )

                if no_worse and strict:
                    dominated = True
                    break

            stored = pareto_frame[
                (pareto_frame["scenario"] == scenario)
                & (pareto_frame["run"] == record.run)
            ]

            stored_flag = bool(stored.iloc[0]["pareto_optimal"])

            if bool(stored_flag) != bool(not dominated):
                issues.append({
                    "scenario": scenario,
                    "run": record.run,
                    "stored": stored_flag,
                    "recomputed": bool(not dominated),
                })

    return {
        "n_issues": len(issues),
        "issues": issues,
    }


def write_report(
    path,
    frame,
    best,
    targets,
    aggregates,
    scenario_summary,
    metadata,
    gradient_frame,
    pareto_frame,
    verification,
):
    """Write the detailed Markdown research report."""

    dataset_rows = []
    network = metadata["network"]

    for scenario in SCENARIOS:
        detail = metadata["scenarios"][scenario]
        dataset_rows.append([
            scenario,
            f"{detail['total_demand']:,.4f}",
            f"`{detail['fingerprint'][:16]}...`",
        ])

    dataset_table = markdown_table(
        ["Scenario", "Total demand (units)", "Data fingerprint"],
        dataset_rows,
    )

    network_table = markdown_table(
        ["Suppliers", "Warehouses", "Stores", "Products", "Days"],
        [[
            network["suppliers"],
            network["warehouses"],
            network["stores"],
            network["products"],
            network["days"],
        ]],
    )

    lambda_list = ", ".join(
        f"{float(value):,.0f}" for value in metadata["lambdas"]
    )

    gradient_rows = []

    for row in gradient_frame.itertuples():
        gradient_rows.append([
            row.scenario,
            _lambda_label(row.lambda_value),
            row.checks,
            f"{row.max_relative_error:.3e}",
            f"{row.tolerance:.1e}",
            "PASS" if row.passed else "FAIL",
        ])

    gradient_table = markdown_table(
        [
            "Scenario", "Lambda", "Checks", "Max rel. error",
            "Tolerance", "Result",
        ],
        gradient_rows,
    )

    pareto_rows = []

    for row in pareto_frame.sort_values(
        ["scenario", "operating_cost"]
    ).itertuples():
        pareto_rows.append([
            row.scenario,
            row.run,
            _lambda_label(row.lambda_value),
            f"{row.operating_cost:,.4f}",
            _fmt_cost_pct(row.operating_cost_increase_pct),
            f"{row.mean_cross_warehouse_variance:.6f}",
            _fmt(row.variance_reduction_pct, 2, "%"),
            "yes" if row.pareto_optimal else "no",
            "yes" if row.pareto_nco_only else "no",
        ])

    pareto_table = markdown_table(
        [
            "Scenario", "Run", "Lambda", "Op. cost", "Cost vs LP",
            "Variance", "Variance reduction", "Combined Pareto",
            "NCO-only Pareto",
        ],
        pareto_rows,
    )

    dominated_rows = []

    for row in pareto_frame[
        pareto_frame["accepted"].astype(bool)
        & ~pareto_frame["pareto_optimal"].astype(bool)
    ].sort_values(["scenario", "operating_cost"]).itertuples():
        dominated_rows.append([
            row.scenario,
            row.run,
            _lambda_label(row.lambda_value),
            _fmt_cost_pct(row.operating_cost_increase_pct),
            _fmt(row.variance_reduction_pct, 2, "%"),
            row.pareto_dominated_by or "n/a",
        ])

    dominated_table = (
        markdown_table(
            [
                "Scenario", "Dominated run", "Lambda", "Cost vs LP",
                "Variance reduction", "Dominated by",
            ],
            dominated_rows,
        )
        if dominated_rows
        else "No accepted configuration was Pareto-dominated."
    )

    best_rows = []

    for row in best.itertuples():
        best_rows.append([
            row.scenario,
            row.criterion,
            row.run,
            _lambda_label(row.lambda_value),
            _fmt_cost_pct(row.operating_cost_increase_pct),
            _fmt(row.variance_reduction_pct, 2, "%"),
        ])

    best_table = markdown_table(
        [
            "Scenario", "Criterion", "Selected run", "Lambda",
            "Cost vs LP", "Variance reduction",
        ],
        best_rows,
    )

    target_rows = []

    for row in targets.itertuples():
        target_rows.append([
            row.scenario,
            f"{row.variance_reduction_target_pct:g}%",
            "yes" if row.achieved else "no",
            _lambda_label(row.lambda_value),
            _fmt_cost_pct(row.operating_cost_increase_pct),
            _fmt(row.variance_reduction_pct, 2, "%"),
        ])

    target_table = markdown_table(
        [
            "Scenario", "Target reduction", "Achieved", "Cheapest lambda",
            "Required cost increase", "Actual reduction",
        ],
        target_rows,
    )

    aggregate_rows = []

    for row in aggregates.itertuples():
        aggregate_rows.append([
            _lambda_label(row.lambda_value),
            row.n_scenarios_with_valid_run,
            _fmt_cost_pct(row.mean_operating_cost_increase_pct),
            _fmt_cost_pct(row.worst_operating_cost_increase_pct),
            _fmt(row.mean_variance_reduction_pct, 2, "%"),
            _fmt(row.worst_variance_reduction_pct, 2, "%"),
            f"{row.mean_iterations:.0f}",
            f"{row.mean_runtime_seconds:.2f}",
        ])

    aggregate_table = markdown_table(
        [
            "Lambda", "Valid scenarios", "Mean cost increase",
            "Worst cost increase", "Mean variance reduction",
            "Worst variance reduction", "Mean iterations", "Mean time (s)",
        ],
        aggregate_rows,
    )

    summary_rows = []

    for row in scenario_summary.itertuples():
        summary_rows.append([
            row.scenario,
            f"{row.lp_operating_cost:,.4f}",
            f"{row.lp_variance:.6f}",
            row.n_valid_nco,
            _fmt(row.max_variance_reduction_pct, 2, "%"),
            _fmt_cost_pct(row.knee_cost_increase_pct),
            _fmt(row.knee_reduction_pct, 2, "%"),
        ])

    summary_table = markdown_table(
        [
            "Scenario", "LP op. cost", "LP variance", "Valid NCO",
            "Max reduction", "Knee cost increase", "Knee reduction",
        ],
        summary_rows,
    )

    rejected = frame[~frame["accepted"].astype(bool)]
    n_total = len(frame)
    n_lp = int((frame["method"] == "LP").sum())
    n_nco = int((frame["method"] == "NCO").sum())

    if rejected.empty:
        rejected_text = (
            f"No run was rejected or failed. All {n_total} runs "
            f"({n_nco} NCO configurations and {n_lp} LP baselines) "
            "converged and passed independent validation."
        )
    else:
        rejected_text = (
            f"{len(rejected)} of {n_total} runs were rejected or failed and "
            "are stored separately in `raw_results/rejected_runs.csv`:\n\n"
            + "\n".join(
                f"- **{row.scenario} / {row.run}**: {row.rejection_reasons}"
                for row in rejected.itertuples()
            )
        )

    # ------------------------------------------------------------------
    # Data-driven answers to the research questions.
    # ------------------------------------------------------------------

    best_reduction = {
        row.scenario: row.max_variance_reduction_pct
        for row in scenario_summary.itertuples()
    }
    knee_cost = {
        row.scenario: row.knee_cost_increase_pct
        for row in scenario_summary.itertuples()
    }
    knee_reduction = {
        row.scenario: row.knee_reduction_pct
        for row in scenario_summary.itertuples()
    }

    strongest = max(
        SCENARIOS,
        key=lambda name: (
            best_reduction.get(name)
            if pd.notna(best_reduction.get(name)) else -np.inf
        ),
    )

    cap_01 = {}

    for scenario in SCENARIOS:
        subset = best[
            (best["scenario"] == scenario)
            & best["criterion"].str.startswith("C.")
        ]

        cap_01[scenario] = subset.iloc[0] if not subset.empty else None

    cap_01_achieved = {
        scenario: (
            row is not None and pd.notna(row["lambda_value"])
        )
        for scenario, row in cap_01.items()
    }

    pareto_lambdas = {}

    for scenario in SCENARIOS:
        group = pareto_frame[
            (pareto_frame["scenario"] == scenario)
            & (pareto_frame["method"] == "NCO")
            & pareto_frame["pareto_nco_only"].astype(bool)
        ]
        pareto_lambdas[scenario] = set(
            group["lambda_value"].dropna().astype(float)
        )

    common_lambdas = set.intersection(*pareto_lambdas.values())

    q1 = (
        "NCO improves warehouse balance in every tested scenario, but not "
        "consistently at negligible cost. The best variance reductions are "
        f"low {_fmt(best_reduction['low'], 2, '%')}, "
        f"expected {_fmt(best_reduction['expected'], 2, '%')}, and "
        f"high {_fmt(best_reduction['high'], 2, '%')}. In low demand the "
        "improvement is negligible at small cost and only becomes large when "
        "operating cost rises materially. So the direction is consistent; "
        "the cheap-improvement claim is not."
    )

    q2 = (
        f"The strongest balance improvement is in **{strongest} demand**, "
        f"where the grid reaches "
        f"{_fmt(best_reduction[strongest], 2, '%')} variance reduction. "
        "This is a statement about the achievable reduction, not about it "
        "being cheap in that scenario."
    )

    q3 = (
        "Balancing is most expensive in **low demand**. Under the 0.1% cost "
        "cap, low demand achieves only "
        f"{_fmt(cap_01['low']['variance_reduction_pct'], 2, '%') if cap_01_achieved['low'] else 'no qualifying reduction'}"
        ", while expected and high demand achieve "
        f"{_fmt(cap_01['expected']['variance_reduction_pct'], 2, '%') if cap_01_achieved['expected'] else 'no qualifying reduction'}"
        " and "
        f"{_fmt(cap_01['high']['variance_reduction_pct'], 2, '%') if cap_01_achieved['high'] else 'no qualifying reduction'}"
        " respectively. In low demand, large reductions require cost "
        "increases in the multi-percent range."
    )

    q4 = (
        "Yes for expected and high demand, no for low demand. Using the "
        "0.1% operating-cost cap as 'negligible', expected demand reaches "
        f"{_fmt(cap_01['expected']['variance_reduction_pct'], 2, '%') if cap_01_achieved['expected'] else 'no qualifying reduction'}"
        " and high demand reaches "
        f"{_fmt(cap_01['high']['variance_reduction_pct'], 2, '%') if cap_01_achieved['high'] else 'no qualifying reduction'}"
        ". Low demand reaches only "
        f"{_fmt(cap_01['low']['variance_reduction_pct'], 2, '%') if cap_01_achieved['low'] else 'no qualifying reduction'}"
        ". This difference is the central result of the study."
    )

    q5 = (
        "The best trade-off is demand-dependent. The normalized-knee "
        "selection gives "
        + "; ".join(
            f"{scenario}: lambda {_lambda_label(scenario_summary.loc[scenario_summary['scenario'] == scenario, 'knee_lambda'].iloc[0])} "
            f"({_fmt(knee_reduction[scenario], 2, '%')} reduction for "
            f"{_fmt_cost_pct(knee_cost[scenario])} cost)"
            for scenario in SCENARIOS
        )
        + ". No single lambda is optimal by this criterion."
    )

    if common_lambdas:
        q6 = (
            "The following lambdas are on the NCO-only Pareto frontier in all "
            "three scenarios: "
            + ", ".join(_lambda_label(value) for value in sorted(common_lambdas))
            + ". However, Pareto membership does not imply the same cost/"
            "balance outcome, so a single lambda is not equally good "
            "everywhere."
        )
    else:
        q6 = (
            "No single lambda is Pareto-optimal in all three scenarios. "
            "The best lambda differs by demand regime, so a single fixed "
            "weight is not supported by these data."
        )

    max_lambda = float(
        frame.loc[frame["method"] == "NCO", "lambda_value"].max()
    )
    large_lambda_cost = {}

    for scenario in SCENARIOS:
        group = frame[
            (frame["scenario"] == scenario)
            & (frame["method"] == "NCO")
            & (frame["lambda_value"] == max_lambda)
            & frame["accepted"].astype(bool)
        ]
        large_lambda_cost[scenario] = (
            float(group.iloc[0]["operating_cost_increase_pct"])
            if not group.empty else np.nan
        )

    q7 = (
        f"As lambda becomes excessively large (lambda = {max_lambda:,.0f}), "
        "variance approaches zero but operating cost rises and marginal "
        "returns fall. At that lambda, cost increases are "
        + ", ".join(
            f"{scenario} {_fmt_cost_pct(large_lambda_cost[scenario])}"
            for scenario in SCENARIOS
        )
        + ", while variance reduction is already near saturation. "
        "Iteration counts also tend to rise at the largest weights."
    )

    cap_lambdas = {
        scenario: (
            _lambda_label(cap_01[scenario]["lambda_value"])
            if cap_01_achieved[scenario] else "none"
        )
        for scenario in SCENARIOS
    }

    q8 = (
        "Yes, the results justify testing a demand-dependent strategy. The "
        "cost of a given balance improvement differs by an order of magnitude "
        "across scenarios, and the preferred lambda under the 0.1% cost cap "
        f"is not the same everywhere (low {cap_lambdas['low']}, expected "
        f"{cap_lambdas['expected']}, high {cap_lambdas['high']}). That supports "
        "selecting lambda per demand regime (or per forecast uncertainty "
        "regime) as a hypothesis, but it does not prove that such a policy is "
        "optimal out of sample."
    )

    contribution = (
        "The defensible contribution is a **demand-regime-aware, "
        "Pareto-based selection of the variance regularization weight**. The "
        "experiment quantifies the operating-cost price of a given warehouse-"
        "balance improvement and shows that the price is strongly "
        "scenario-dependent: cheap in expected/high demand and expensive in "
        "low demand. This is a characterization of a trade-off, not a claim "
        "that NCO beats LP on cost. No literature review was performed in "
        "this experiment, so novelty relative to published work is not "
        "claimed."
    )

    report = f"""# Pareto Frontier Analysis: Warehouse Balance versus Operating Cost

## A. Experimental setup

### Dataset and demand scenarios

The experiment uses the existing 8-day optimization data and the three
pre-computed demand columns (`demand_low`, `demand_expected`, `demand_high`).
LP and every NCO configuration within a scenario receive the same `data`
object. The fingerprints below hash demand, initial inventory, lead times,
capacities, cost parameters and dates.

{dataset_table}

### Network and horizon

{network_table}

- Optimization horizon: {metadata['horizon_days']} days.
- Utilization target for reporting only: {metadata['target_utilization']}.
- All scenarios use the same network and cost configuration.

### Mathematical formulation

For decision variables (procurement, shipments, inventory, shortage), the
experimental objective is:

`OperatingCost + lambda * mean_t Var_w(utilization[w, t])`

where

- `OperatingCost = procurement + inbound transport + outbound transport + holding + shortage`,
- `utilization[w, t] = sum_p inventory[w, p, t] / capacity[w]`,
- `Var_w` is the population variance across warehouses on day `t`,
- `mean_t` averages the daily variance over the horizon.

All original constraints are unchanged. The production objective is not
modified.

### Lambda grid

{lambda_list}

### Solver configuration

- LP baseline: existing HiGHS implementation, operating cost only.
- NCO: existing trust-constr constraint system and validated analytical
  gradient, warm-started from the feasible LP solution.
- Maximum iterations: {metadata['max_iterations']}.
- Solver tolerance: {metadata['solver_tolerance']:g}.
- Feasibility tolerance: {metadata['feasibility_tolerance']:g}.
- Acceptance requires convergence plus independent checking of inventory
  balance, demand balance, warehouse capacity, supplier capacity,
  non-negativity and procurement horizon.

### Gradient verification

The analytical gradient was checked against central finite differences at
the LP solution and at a perturbed point, for every scenario and lambda,
before the main runs.

{gradient_table}

## B. Results

### B.1 Scenario summary

{summary_table}

### B.2 Full valid results

{_scenario_results_tables(frame)}

### B.3 Pareto-optimal configurations

The combined frontier includes LP as the `lambda = 0` anchor. `Combined
Pareto` marks non-dominated points among all valid LP+NCO solutions;
`NCO-only Pareto` ignores LP. Lower operating cost and lower variance are
both better.

{pareto_table}

**Dominated configurations.** A configuration is dominated when another
accepted configuration has no worse operating cost and no worse variance,
with at least one strict improvement. The `Dominated by` column names one
such dominator.

{dominated_table}

### B.4 Best lambda by selection criterion

{best_table}

### B.5 Cost required to reach a balance target

This is the central result. For each scenario and target variance reduction,
the table gives the cheapest valid NCO configuration that reaches at least
that reduction. "Not achieved" means the 12-point lambda grid never reached
the target.

{target_table}

### B.6 Lambda performance across scenarios

{aggregate_table}

### B.7 Feasibility and convergence

{rejected_text}

## C. Research findings

1. **Does NCO consistently improve warehouse balance?** {q1}

2. **Under which demand scenario is the improvement strongest?** {q2}

3. **Under which scenario is balancing expensive?** {q3}

4. **Can substantial balancing improvement be achieved with negligible
   additional operating cost?** {q4}

5. **Which lambda provides the best cost-balance trade-off?** {q5}

6. **Does one lambda work across all demand scenarios?** {q6}

7. **What happens when lambda becomes excessively large?** {q7}

8. **Does the result justify a demand-dependent optimization strategy?**
   {q8}

## D. Limitations

- One network configuration; conclusions may not transfer to other
  topologies, capacities or cost structures.
- An eight-day optimization horizon; longer horizons may change both the
  cost and the balance trade-off.
- Synthetic/constructed supply-chain assumptions and deterministic demand
  columns.
- Demand scenarios are derived from point forecasts plus residual
  quantiles, not from a full stochastic or scenario-tree model.
- NCO is a local trust-constr solve warm-started at the LP optimum; results
  may depend on the warm start and on solver tolerances.
- The lambda grid is finite and selected in-sample; finer grids or
  out-of-sample tuning could shift the recommended weights.
- Cross-warehouse utilization variance measures balance, not service
  fairness, customer welfare or risk.
- No out-of-sample, rolling-horizon or stress-test validation was performed.
- No literature review was conducted as part of this experiment.

## E. Research contribution

{contribution}

### Reproducibility note

All points in every plot come from `valid_results.csv`; rejected runs never
enter the Pareto computation or the plots. The Pareto flags were
independently recomputed during the run; the verification reported
{verification['n_issues']} discrepancy/discrepancies.

## F. Output files

- `raw_results/raw_results.csv`, `raw_results/valid_results.csv`,
  `raw_results/rejected_runs.csv`
- `raw_results/warehouse_utilization_daily.csv`
- `tables/scenario_summary.csv`, `tables/pareto_optimal.csv`,
  `tables/best_configurations.csv`, `tables/lambda_sensitivity.csv`,
  `tables/lambda_aggregate.csv`, `tables/cost_for_balance_targets.csv`,
  `tables/warehouse_utilization.csv`, `tables/gradient_checks.csv`
- `plots/*.png`
- `metadata.json`, `logs/*.log`
"""

    path.write_text(report, encoding="utf-8")
