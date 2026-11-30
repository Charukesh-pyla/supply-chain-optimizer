from pathlib import Path
import json

import pandas as pd
import streamlit as st
import altair as alt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

FORECAST_DIR = ROOT / "artifacts" / "forecasting"
SIMULATION_DIR = ROOT / "artifacts" / "simulation"
OPTIMIZATION_DIR = ROOT / "artifacts" / "optimization" / "8_day_sparse"

TABLE_DIR = ROOT / "reports" / "final_results" / "tables"
FIGURE_DIR = ROOT / "reports" / "final_results" / "figures"

FORECAST_REPORT = (
    ROOT / "reports" / "forecasting" / "final_forecasting_report.json"
)
OPTIMIZATION_REPORT = OPTIMIZATION_DIR / "optimization_report.json"
BASELINE_REPORT = TABLE_DIR / "baseline_simulation_summary.json"

st.set_page_config(
    page_title="Multi-Warehouse Supply Chain Optimizer",
    page_icon="📦",
    layout="wide",
)


# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================

@st.cache_data
def load_json(path):
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            st.warning(f"Could not read {path.name}: {e}")
    return None


@st.cache_data
def load_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            st.warning(f"Could not read {path.name}: {e}")
    return None


def load_first_available(*paths):
    for path in paths:
        if path.exists():
            return load_csv(path)
    return None


def show_missing(filename):
    st.warning(f"Saved result not found: {filename}")


def show_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)


# ============================================================
# LOAD SAVED EXPERIMENT RESULTS
# ============================================================

forecast_report = load_json(FORECAST_REPORT)
optimization_report = load_json(OPTIMIZATION_REPORT)
baseline_report = load_json(BASELINE_REPORT)

# Forecasting artifacts
forecasts = load_first_available(
    FORECAST_DIR / "future_demand_forecasts.csv",
    FORECAST_DIR / "future_forecasts.csv",
)

forecast_metrics = load_first_available(
    FORECAST_DIR / "validation_metrics.csv",
    TABLE_DIR / "forecasting_model_comparison.csv",
)

feature_importance = load_first_available(
    FORECAST_DIR / "final_feature_importance.csv",
    FORECAST_DIR / "feature_importance.csv",
)

# Simulation artifacts
baseline_daily = load_csv(
    SIMULATION_DIR / "baseline_daily_metrics.csv"
)

# Optimization and evaluation tables
lp_comparison = load_csv(
    TABLE_DIR / "lp_vs_nonconvex_comparison.csv"
)

# IMPORTANT: Use the same variable name throughout the app.
sensitivity = load_csv(
    TABLE_DIR / "regularization_sensitivity.csv"
)

utilization = load_csv(
    TABLE_DIR / "warehouse_utilization_comparison.csv"
)

model_comparison = load_csv(
    TABLE_DIR / "forecasting_model_comparison.csv"
)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📦 Supply Chain Optimizer")
st.sidebar.caption("Research Project Dashboard")

page = st.sidebar.radio(
    "Navigate",
    [
        "Project Overview",
        "Demand Forecasting",
        "Supply Chain Simulation",
        "Optimization Results",
        "Sensitivity Analysis",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Decision-Aware Non-Convex Optimization")
st.sidebar.caption("M5 Dataset | PySpark | LightGBM | SciPy")

st.sidebar.divider()
st.sidebar.caption("Results are loaded from saved experiment artifacts.")
st.sidebar.caption(
    "No model training or optimization is triggered by this dashboard."
)


# ============================================================
# 1. PROJECT OVERVIEW
# ============================================================

if page == "Project Overview":

    st.title("📦 Multi-Warehouse Supply Chain Optimizer")

    st.markdown(
        """
        **Decision-Aware Non-Convex Optimization for Multi-Warehouse
        Supply Chain Management Under Demand and Supply Uncertainty**

        This project combines big data processing, demand forecasting,
        uncertainty modeling, supply-chain simulation, and constrained
        non-convex optimization.
        """
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric("Stores", "4")

    with c2:
        show_metric("Products", "8")

    with c3:
        show_metric("Warehouses", "3")

    with c4:
        show_metric("Forecast horizon", "28 days")

    st.divider()

    st.subheader("Project Pipeline")

    st.markdown(
        """
        1. **Data Processing:** M5 retail data processed using PySpark.
        2. **Demand Forecasting:** LightGBM predicts future demand.
        3. **Uncertainty Modeling:** Empirical validation residuals
           generate low, expected, and high demand scenarios.
        4. **Supply Chain Simulation:** A synthetic multi-warehouse
           network evaluates baseline operations.
        5. **Optimization:** LP and non-convex models determine
           procurement, shipments, inventory, and shortages.
        6. **Evaluation:** Operating costs, warehouse utilization,
           constraints, and regularization sensitivity are compared.
        """
    )

    st.info(
        "The M5 dataset provides retail sales, calendar, and price information. "
        "Supplier, warehouse, inventory, and logistics parameters are "
        "synthetic assumptions used to construct the supply-chain network."
    )

    st.subheader("Research Components")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Big Data Analytics")
        st.markdown(
            """
            - PySpark-based data processing
            - Feature engineering
            - LightGBM demand forecasting
            - Empirical demand scenarios
            """
        )

    with col2:
        st.markdown("### Non-Convex Optimization")
        st.markdown(
            """
            - Multi-period inventory decisions
            - Supplier and warehouse constraints
            - Non-convex utilization regularization
            - Linear programming baseline comparison
            """
        )


# ============================================================
# 2. DEMAND FORECASTING
# ============================================================

elif page == "Demand Forecasting":

    st.title("📈 Demand Forecasting")

    if forecast_report:

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_metric(
                "Model",
                forecast_report.get("model", "N/A"),
            )

        with c2:
            show_metric(
                "Training days",
                forecast_report.get("training_days", "N/A"),
            )

        with c3:
            show_metric(
                "Forecast horizon",
                f'{forecast_report.get("forecast_horizon_days", "N/A")} days',
            )

        with c4:
            show_metric(
                "Forecast records",
                forecast_report.get("forecast_rows", "N/A"),
            )

        st.divider()

        # Forecast dataset
        st.subheader("Forecast Dataset")

        if forecasts is not None:

            st.write(f"Total records: {len(forecasts):,}")

            st.dataframe(
                forecasts.head(20),
                use_container_width=True,
            )

            required_columns = {
                "date",
                "demand_low",
                "demand_expected",
                "demand_high",
            }

            if required_columns.issubset(forecasts.columns):

                daily = forecasts.copy()
                daily["date"] = pd.to_datetime(daily["date"])

                daily = (
                    daily.groupby("date")[
                        [
                            "demand_low",
                            "demand_expected",
                            "demand_high",
                        ]
                    ]
                    .sum()
                    .sort_index()
                )

                st.subheader("Daily Demand Scenarios")
                st.line_chart(daily)

                st.caption(
                    "Scenarios are generated using empirical validation "
                    "residuals. They are not statistically guaranteed "
                    "prediction intervals."
                )

        else:
            show_missing(
                "artifacts/forecasting/future_demand_forecasts.csv"
            )

        # Forecast validation
        st.divider()
        st.subheader("Forecast Validation")

        validation_data = (
            model_comparison
            if model_comparison is not None
            else forecast_metrics
        )

        if validation_data is not None:
            st.dataframe(
                validation_data,
                use_container_width=True,
            )
        else:
            show_missing("Forecast validation metrics")

        # Feature importance
        st.divider()
        st.subheader("Feature Importance")

        if feature_importance is not None:

            st.dataframe(
                feature_importance,
                use_container_width=True,
            )

            if {"feature", "importance"}.issubset(
                feature_importance.columns
            ):

                importance_chart = (
                    feature_importance
                    .sort_values("importance", ascending=False)
                    .set_index("feature")[["importance"]]
                )

                st.bar_chart(importance_chart)

        else:
            show_missing("Feature importance CSV")

    else:
        show_missing(
            "reports/forecasting/final_forecasting_report.json"
        )


# ============================================================
# 3. BASELINE SUPPLY CHAIN SIMULATION
# ============================================================

elif page == "Supply Chain Simulation":

    st.title("🏭 Baseline Supply Chain Simulation")

    if baseline_report:

        total_demand = baseline_report.get("total_demand", 0)
        fulfilled = baseline_report.get("total_fulfilled", 0)
        shortage = baseline_report.get("total_shortage", 0)

        fulfilment_rate = baseline_report.get(
            "overall_fulfilment_rate", 0
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_metric("Total demand", f"{total_demand:,.2f}")

        with c2:
            show_metric("Fulfilled demand", f"{fulfilled:,.2f}")

        with c3:
            show_metric("Unmet demand", f"{shortage:,.2f}")

        with c4:
            show_metric("Fulfilment rate", f"{fulfilment_rate:.2%}")

        st.divider()

        # Operating cost breakdown
        st.subheader("Operating Cost Breakdown")

        cost_data = pd.DataFrame(
            {
                "Cost Component": [
                    "Procurement",
                    "Inbound Transport",
                    "Outbound Transport",
                    "Holding",
                    "Shortage",
                ],
                "Cost": [
                    baseline_report.get("total_procurement_cost", 0),
                    baseline_report.get("total_inbound_transport_cost", 0),
                    baseline_report.get("total_outbound_transport_cost", 0),
                    baseline_report.get("total_holding_cost", 0),
                    baseline_report.get("total_shortage_cost", 0),
                ],
            }
        )

        st.bar_chart(
            cost_data.set_index("Cost Component")
        )

        st.dataframe(
            cost_data,
            use_container_width=True,
        )

    else:
        show_missing("baseline_simulation_summary.json")

    # Daily simulation results
    st.divider()
    st.subheader("Daily Simulation Metrics")

    if baseline_daily is not None:

        st.dataframe(
            baseline_daily,
            use_container_width=True,
        )

        daily = baseline_daily.copy()

        if "date" in daily.columns:
            daily["date"] = pd.to_datetime(daily["date"])
            daily = daily.set_index("date")

        demand_columns = [
            col
            for col in [
                "demand",
                "fulfilled_demand",
                "shortage",
            ]
            if col in daily.columns
        ]

        if demand_columns:
            st.subheader("Daily Demand vs Fulfilled Demand")
            st.line_chart(daily[demand_columns])

        if "ending_inventory" in daily.columns:
            st.subheader("Daily Ending Inventory")
            st.line_chart(daily[["ending_inventory"]])

        if "fulfilment_rate" in daily.columns:
            st.subheader("Daily Fulfilment Rate")
            st.line_chart(daily[["fulfilment_rate"]])

    else:
        show_missing(
            "artifacts/simulation/baseline_daily_metrics.csv"
        )


# ============================================================
# 4. LP VS NON-CONVEX OPTIMIZATION
# ============================================================

elif page == "Optimization Results":

    st.title("⚙️ LP vs Non-Convex Optimization")

    if optimization_report:

        st.subheader("Solver Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            show_metric(
                "Solver",
                optimization_report.get("solver", "N/A"),
            )

        with c2:
            show_metric(
                "Iterations",
                optimization_report.get("iterations", "N/A"),
            )

        with c3:
            runtime = optimization_report.get(
                "execution_time_seconds", 0
            )
            show_metric("Runtime", f"{runtime:.2f} sec")

        validation = optimization_report.get("validation", {})
        validation_passed = validation.get("overall_pass", False)

        if optimization_report.get("success") and validation_passed:
            st.success(
                "Solver completed successfully. All reported "
                "constraint validation checks passed."
            )
        else:
            st.warning(
                "Solver success or constraint validation needs attention."
            )

        # Objective components
        st.divider()
        st.subheader("Objective Components")

        components = optimization_report.get(
            "objective_components", {}
        )

        if components:

            component_df = pd.DataFrame(
                {
                    "Component": list(components.keys()),
                    "Value": list(components.values()),
                }
            )

            st.dataframe(
                component_df,
                use_container_width=True,
            )

        # LP comparison
        st.divider()
        st.subheader("LP vs Non-Convex Comparison")

        if lp_comparison is not None:
            st.dataframe(
                lp_comparison,
                use_container_width=True,
            )
        else:
            show_missing("lp_vs_nonconvex_comparison.csv")

        # Warehouse utilization
        st.divider()
        st.subheader("Warehouse Utilization Comparison")

        if utilization is not None:

            st.dataframe(
                utilization,
                use_container_width=True,
            )

            if {
                "Warehouse",
                "LP_mean_utilization",
                "NonConvex_mean_utilization",
            }.issubset(utilization.columns):

                chart_data = utilization.set_index("Warehouse")[
                    [
                        "LP_mean_utilization",
                        "NonConvex_mean_utilization",
                    ]
                ]

                st.bar_chart(chart_data)

        # Constraint validation
        st.divider()
        st.subheader("Constraint Validation")

        checks = validation.get("checks", {})

        if checks:
            for name, passed in checks.items():

                label = name.replace("_", " ").title()

                if passed:
                    st.success(f"{label}: Passed")
                else:
                    st.error(f"{label}: Failed")

        max_error = validation.get(
            "max_inventory_balance_error",
            "N/A",
        )

        st.write(
            "Maximum inventory balance error:",
            max_error,
        )

        st.caption(
            "The reported optimization uses an 8-day horizon. "
            "The baseline simulation uses a 28-day horizon; their "
            "total costs should not be compared directly."
        )

    else:
        show_missing(
            "artifacts/optimization/8_day_sparse/optimization_report.json"
        )


# ============================================================
# 5. REGULARIZATION SENSITIVITY ANALYSIS
# ============================================================

elif page == "Sensitivity Analysis":

    st.title("📊 Regularization Sensitivity Analysis")

    st.markdown(
        """
        The non-convex regularizer encourages warehouse utilization
        toward a target utilization level. This section compares the
        effect of different regularization weights.
        """
    )

    # Use the correctly loaded variable: sensitivity
    if sensitivity is not None:

        sensitivity_data = sensitivity.copy()

        # Normalize column names
        sensitivity_data.columns = [
            str(col).strip().lower()
            for col in sensitivity_data.columns
        ]

        required_columns = {
            "regularization_weight",
            "operating_cost",
            "regularization_cost",
            "mean_distance_from_target",
        }

        if required_columns.issubset(sensitivity_data.columns):

            sensitivity_data = sensitivity_data.sort_values(
                "regularization_weight"
            )

            st.subheader("Sensitivity Results")

            st.dataframe(
                sensitivity_data,
                use_container_width=True,
            )

            st.caption(
                "The tested regularization weights are 0.1, 1, 10, and 100."
            )

            # Shared logarithmic X-axis
            x_axis = alt.X(
                "regularization_weight:Q",
                title="Regularization Weight (log scale)",
                scale=alt.Scale(
                    type="log",
                    domain=[0.1, 100],
                ),
                axis=alt.Axis(
                    values=[0.1, 1, 10, 100],
                    format="g",
                ),
            )

            # Operating cost chart
            st.divider()
            st.subheader("Operating Cost vs Regularization Weight")

            operating_chart = (
                alt.Chart(sensitivity_data)
                .mark_line(point=True)
                .encode(
                    x=x_axis,
                    y=alt.Y(
                        "operating_cost:Q",
                        title="Operating Cost",
                        scale=alt.Scale(zero=False),
                    ),
                    tooltip=[
                        "regularization_weight",
                        "operating_cost",
                    ],
                )
                .properties(height=320)
            )

            st.altair_chart(
                operating_chart,
                use_container_width=True,
            )

            # Regularization cost chart
            st.divider()
            st.subheader("Regularization Cost vs Weight")

            regularization_chart = (
                alt.Chart(sensitivity_data)
                .mark_line(point=True)
                .encode(
                    x=x_axis,
                    y=alt.Y(
                        "regularization_cost:Q",
                        title="Regularization Cost",
                    ),
                    tooltip=[
                        "regularization_weight",
                        "regularization_cost",
                    ],
                )
                .properties(height=320)
            )

            st.altair_chart(
                regularization_chart,
                use_container_width=True,
            )

            # Distance from target utilization chart
            st.divider()
            st.subheader("Distance from Target Utilization")

            distance_chart = (
                alt.Chart(sensitivity_data)
                .mark_line(point=True)
                .encode(
                    x=x_axis,
                    y=alt.Y(
                        "mean_distance_from_target:Q",
                        title="Mean Distance from Target",
                    ),
                    tooltip=[
                        "regularization_weight",
                        "mean_distance_from_target",
                    ],
                )
                .properties(height=320)
            )

            st.altair_chart(
                distance_chart,
                use_container_width=True,
            )

        else:
            st.error(
                "The sensitivity CSV is missing one or more required columns."
            )

            st.write(
                "Available columns:",
                sensitivity_data.columns.tolist(),
            )

    else:
        show_missing("regularization_sensitivity.csv")


# ============================================================
# SAVED EXPERIMENT FIGURES
# ============================================================

st.divider()
st.subheader("🖼️ Saved Experiment Figures")

figure_names = [
    "01_demand_fulfilment.png",
    "02_daily_shortage.png",
    "03_baseline_inventory.png",
    "04_baseline_cost_breakdown.png",
    "05_optimized_warehouse_inventory.png",
    "06_lp_vs_nc_utilization.png",
]

existing_figures = [
    name
    for name in figure_names
    if (FIGURE_DIR / name).exists()
]

if existing_figures:

    columns = st.columns(2)

    for index, name in enumerate(existing_figures):

        with columns[index % 2]:

            st.image(
                str(FIGURE_DIR / name),
                caption=(
                    name.replace(".png", "")
                    .replace("_", " ")
                    .title()
                ),
                use_container_width=True,
            )

else:
    st.info(
        "No saved experiment figures were found in "
        "reports/final_results/figures."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Multi-Warehouse Supply Chain Optimizer | "
    "Big Data Analytics + Non-Convex Optimization"
)