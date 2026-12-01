# Decision-Aware Optimization for Multi-Warehouse Supply Chain Management

A data-driven supply-chain decision support system integrating **Big Data Analytics, demand forecasting, simulation, and constrained convex/non-convex optimization** to study multi-warehouse inventory and distribution decisions under demand uncertainty.

## 1. Project Overview

This project develops a multi-warehouse supply-chain optimization framework using historical retail sales data to forecast demand and support inventory, procurement, and distribution decisions.

The system combines:

- **Big Data Analytics:** PySpark-based processing of retail sales, calendar, and pricing data.
- **Demand Forecasting:** LightGBM forecasting with historical demand features.
- **Uncertainty Modeling:** Empirical residual-based demand scenarios.
- **Supply Chain Simulation:** Simulation of procurement, inventory, shipments, and unmet demand.
- **Convex Variance Pareto Study:** A 39-run sweep over a convex cross-warehouse utilization-variance penalty, with demand-dependent lambda selection.
- **Non-Convex Optimization:** A separate constrained model with a non-convex quartic warehouse-utilization regularizer.
- **LP Comparison:** Comparison against a linear programming baseline.
- **Visualization:** A Streamlit dashboard for exploring saved experimental results.

## 2. Problem Statement

Supply-chain decisions involve coordinating procurement, inventory allocation, warehouse capacity, and product distribution while demand is uncertain.

Traditional planning approaches may not adequately capture the interaction between demand forecasts, operational constraints, and nonlinear decision preferences.

This project investigates how data-driven demand forecasting and constrained optimization can be integrated into a multi-warehouse supply-chain decision framework.

## 3. System Architecture

The project follows this workflow:

1. **Data Processing:** Process the selected M5 retail dataset using PySpark.
2. **Demand Forecasting:** Train a LightGBM model using historical sales and engineered time-series features.
3. **Demand Scenarios:** Construct low, expected, and high demand scenarios using validation residuals.
4. **Supply Chain Simulation:** Simulate procurement, inventory movement, warehouse operations, and demand fulfilment.
5. **Optimization:** Formulate and solve constrained optimization problems (convex variance and non-convex quartic).
6. **Evaluation:** Compare the regularized models with a linear programming baseline.
7. **Visualization:** Explore forecasts, simulation results, optimization results, and sensitivity analysis through Streamlit.

## 4. Technologies Used

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Big Data processing | Apache Spark / PySpark |
| Data manipulation | Pandas, NumPy |
| Demand forecasting | LightGBM |
| Optimization | SciPy |
| Linear programming baseline | SciPy HiGHS |
| Visualization | Matplotlib, Seaborn, Streamlit, Altair |
| Model serialization | Joblib |
| Development environment | VS Code, Jupyter/Google Colab |

## 5. Dataset and Assumptions

### M5 Forecasting Dataset

The project uses a selected subset of the M5 Forecasting dataset.

- 4 stores: CA_1, CA_2, TX_1, WI_1
- 8 selected products
- 32 store-product time series
- 1,913 historical days per series
- 61,216 historical sales records
- 28-day forecasting horizon

The selected data includes retail sales, calendar information, and selling prices.

**Important:** The M5 dataset does not provide the complete supplier, warehouse, procurement, transportation, or distribution network required by this project.

Therefore, the supply-chain network and its operational parameters are modeled using synthetic assumptions. The optimization results should be interpreted as results from the constructed experimental network, not as actual Walmart operational decisions.

## 6. Methodology

### 6.1 Big Data Processing

PySpark is used to process and enrich the selected retail sales data by integrating sales, calendar, and price information.

The ETL workflow includes data validation, join checks, key checks, range checks, and output generation.

### 6.2 Demand Forecasting

A LightGBM model forecasts demand using features such as:

- Lag features: 1, 7, 14, and 28 days
- Rolling means and standard deviations
- Day index and weekday
- Month and seasonal features
- Event and SNAP indicators
- Store, item, and state identifiers

The model is evaluated against a seasonal-naive baseline using MAE, RMSE, and WAPE.

### 6.3 Demand Uncertainty

Empirical validation residuals are used to construct three demand scenarios:

- Low-demand scenario
- Expected-demand scenario
- High-demand scenario

These scenarios provide alternative demand inputs for supply-chain planning. They are empirical scenarios, not guaranteed statistical prediction intervals.

### 6.4 Supply Chain Simulation

The synthetic supply-chain network includes:

- 3 suppliers
- 3 warehouses
- 4 retail stores
- 8 products
- Supplier lead times and capacity constraints
- Warehouse storage capacities
- Procurement and transportation costs
- Inventory holding costs
- Shortage penalties

The simulation models procurement, inbound transportation, inventory movement, outbound distribution, and unmet demand.

### 6.5 Optimization Models

The optimization model determines procurement, shipment, inventory, and shortage decisions subject to operational constraints.

Two regularized formulations are evaluated:

1. **Convex cross-warehouse variance model (39-run Pareto study).** The penalty is
   `lambda * mean_t Var_w(utilization[w, t])`, which is convex in inventory for
   `lambda >= 0`. It encourages warehouses to share utilization evenly.
2. **Non-convex quartic utilization-target model (main NCO experiment).** The penalty is
   `w * sum_{w,t} (utilization[w, t]^2 - rho^2)^2`, with target `rho = 0.45`. It
   penalizes deviation from an absolute utilization level rather than imbalance
   between warehouses. The multi-weight study runs weights
   `1, 10, 100, 1,000, 10,000, 100,000` for every scenario from two feasible
   starts (LP warm start and a greedy feasible start).

The objective includes:

- Procurement cost
- Inbound transportation cost
- Outbound transportation cost
- Inventory holding cost
- Shortage cost
- A utilization regularizer (convex variance or non-convex quartic, depending on the model)

The non-convex quartic regularizer is:

\[
R(z_{wt}) = (z_{wt}^{2}-\rho^{2})^{2}
\]

where:

- \(z_{wt}\) is normalized warehouse utilization.
- \(\rho = 0.45\) is the target utilization parameter.

The regularizer introduces a non-convex component into the objective function.

The optimization problem is solved using SciPy's `trust-constr` method with sparse linear constraints and a BFGS Hessian approximation.

A linear programming formulation is also solved using the HiGHS solver to provide a baseline comparison.

**Note:** The optimization is a non-convex problem. The solver's successful termination does not establish that the global optimum has been found.

## 7. Experimental Results

### Demand Forecasting

| Metric | Seasonal Naive | LightGBM |
|---|---:|---:|
| MAE | 7.6942 | 7.5663 |
| RMSE | 11.4873 | 10.8105 |
| WAPE | 40.4958% | 39.8226% |

The LightGBM model achieves a modest improvement over the seasonal-naive baseline.

### Supply Chain Simulation

| Metric | Result |
|---|---:|
| Total demand | 13,435.14 |
| Fulfilled demand | 13,295.78 |
| Unmet demand | 139.37 |
| Fulfilment rate | 98.96% |
| Total simulated cost | 42,067.28 |

These values correspond to the 28-day baseline simulation.

### Optimization Results

The quartic non-convex model and LP comparison use an 8-day optimization horizon.

| Metric | Linear Programming | Non-Convex Optimization |
|---|---:|---:|
| Operating cost (excluding regularizer) | 2,240.1238 | 2,240.1241 |
| Non-convex regularizer | 0.0000 | 0.5413 |
| Total objective value | 2,240.1238 | 2,240.6654 |

The operating costs are nearly identical. The non-convex formulation adds the warehouse-utilization regularizer to the objective.

The results demonstrate the implementation and evaluation of the non-convex formulation; they do not establish a substantial operating-cost reduction over the LP baseline.

The LP solution is the operating-cost optimum of the linear model. The quartic NCO was never claimed to beat the LP on operating cost. It is a local solution of a non-convex problem; no global optimality is claimed.

**Important distinction:** the table above is the **quartic non-convex** model
(`sum (utilization^2 - 0.45^2)^2`, weight 1.0). The separate 39-run Pareto study
uses a **convex cross-warehouse variance** regularizer
(`mean_t Var_w(utilization)`), which is a different objective. A three-model
comparison (LP, convex variance, quartic) is saved in
`artifacts/quartic_model_comparison/`. At its default weight, the quartic model
did not consistently reduce cross-warehouse variance; see that directory's
`README.md` for the measured values. The quartic formulation and its derivative
analysis are written up in `reports/non_convex_optimization_report.md`.

### Multi-Weight Quartic Study (Main NCO Experiment)

The central non-convex experiment is a multi-weight quartic target-utilization
study. It solves the LP baseline, the convex variance benchmark at the
criterion-E lambda, and the quartic model over the documented weight grid
`1, 10, 100, 1,000, 10,000, 100,000`. Every quartic run is repeated from two
independently constructed feasible starting points: the LP optimum and a greedy
feasible solution built from initial inventory with zero procurement.

Reproduce it with:

```bash
python experiments/quartic_study/run_quartic_study.py
python experiments/quartic_study/build_report.py
```

Outputs are written to `artifacts/quartic_study/`:

- `quartic_all_runs.csv`: every quartic run, including failed and unconverged runs.
- `quartic_summary.csv`: one row per scenario and weight.
- `solver_diagnostics.csv`: termination, feasibility, and optimality diagnostics.
- `three_model_comparison.csv`: LP, convex variance, and quartic comparison.
- `experiment_metadata.json`: settings, fingerprints, and run counts.
- Weight-vs-metric plots and a three-objective comparison plot.

Feasibility and first-order optimality are validated independently and reported
separately. A feasible but unconverged run is never labelled as converged, and
no global-optimality claim is made. The 39-run convex variance experiment is
preserved as a separate benchmark and is not mixed with the quartic weight sweep.
The `Quartic Study` page in the dashboard reads these generated files.

Final validation artifacts and reports: `artifacts/final_experiment_validation/`, `artifacts/final_report/`, `reports/`.

### Constraint Validation

The optimization solution passed the implemented validation checks:

- Inventory balance
- Demand balance
- Warehouse capacity
- Supplier capacity
- Non-negative decision variables

## 8. Project Structure

```text
supply-chain-optimizer/
│
├── app.py
├── configs/
│   ├── supply_chain.yaml
│   └── data_pipeline.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── subsets/
│
├── artifacts/
│   ├── forecasting/
│   ├── optimization/
│   ├── simulation/
│   ├── final_experiment_validation/
│   ├── quartic_model_comparison/
│   └── final_report/
│
├── experiments/
│   ├── nco_pareto_analysis/
│   ├── quartic_model_comparison/
│   ├── final_validation/
│   ├── high_demand_nco_improvement/
│   └── nco_balance_validation/
│
├── reports/
│   ├── final_results/
│   ├── forecasting/
│   ├── final_nco_research_report.md
│   ├── experiment_summary.md
│   ├── research_gap_analysis.md
│   ├── reproducibility_guide.md
│   ├── final_quality_check.md
│   └── final_audit.md
│
├── scripts/
│   └── run_m5_etl.py
│
├── src/
│   └── supply_chain_optimizer/
│       ├── data/
│       ├── forecasting/
│       ├── optimization/
│       └── simulation/
│
├── tests/
│
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

- `src/` contains the main project implementation.
- `data/` contains the dataset and processed data.
- `configs/` contains supply-chain configuration.
- `artifacts/` contains saved models, outputs, and experimental results.
- `reports/` contains experiment reports and validation results.
- `app.py` contains the Streamlit dashboard.

## 9. Installation and Setup

### Prerequisites

- Python 3.11
- Java JDK 17 (required for the PySpark ETL workflow)
- Git

### Clone the Repository

```bash
git clone https://github.com/Vijay-k-1554/supply-chain-optimizer.git
cd supply-chain-optimizer
```

### Create a Virtual Environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If Streamlit or Altair is not included in the installed requirements:

```bash
pip install streamlit altair
```

### Configure Java for PySpark

Set `JAVA_HOME` to your JDK 17 installation directory.

Example for Windows PowerShell:

```powershell
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-17.0.21.10002-hotspot"
$env:PATH = "$env:JAVA_HOME\bin;$env:PATH"
$env:SPARK_LOCAL_IP = "127.0.0.1"
```

Adjust the JDK path if your installation directory is different.

On Windows, PySpark also needs Hadoop's `winutils.exe` and `hadoop.dll` to launch
and write Parquet outputs. Set `HADOOP_HOME` to a directory that contains
`bin\winutils.exe` and `bin\hadoop.dll`, and add `%HADOOP_HOME%\bin` to `PATH`.
The Hadoop 3.4.x build matches this project's PySpark 4.0.5. If the files are
missing, Spark fails before the pipeline starts.

## 10. Running the Dashboard

The dashboard displays the saved experimental outputs. It does not automatically retrain the forecasting model or rerun the optimization experiments.

From the project root:

```bash
streamlit run app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

### Dashboard Sections

1. Project Overview
2. Demand Forecasting
3. Supply Chain Simulation
4. Optimization Results
5. Sensitivity Analysis

The dashboard requires the corresponding saved artifacts and reports to be present in the project directory.

## 11. Reproducibility Notes

- Use Python 3.11 for the project environment.
- Use Java 17 when executing the PySpark ETL workflow.
- Run the bundled M5 subset ETL from the project root with:

  ```bash
  python scripts/run_m5_etl.py
  ```

  The default configuration is `configs/data_pipeline.yaml`, which reads the
  bundled raw files under `data/subsets/m5_small/raw/` and writes to
  `data/subsets/m5_small/processed/`. To use an explicit configuration:

  ```bash
  python scripts/run_m5_etl.py --config configs/data_pipeline.yaml
  ```

  `configs/supply_chain.yaml` is the optimization configuration and is not an
  ETL configuration.
- The dashboard reads saved experiment outputs.
- The complete forecasting and optimization experiments are separate from dashboard execution.
- The synthetic supply-chain assumptions are defined in the project configuration and supporting data files.
- Results may vary if the data, configuration, model parameters, or optimization settings are changed.

## 12. Limitations

- The project uses a selected subset of the M5 dataset rather than the complete dataset.
- Supply-chain network parameters are synthetic assumptions; they are not real Walmart operational data.
- Forecast scenarios are based on empirical validation residuals.
- The non-convex solver does not guarantee a global optimum.
- The optimization and baseline simulation use different time horizons and should not be compared as total-cost equivalents.
- The non-convex regularizer has a small effect on operating cost in the current experiment.

## 13. Future Work

- Extend the experiments to a larger set of stores and products.
- Incorporate real supplier and transportation data.
- Explore alternative non-convex regularization functions.
- Investigate multi-period stochastic optimization.
- Evaluate robustness under additional demand scenarios.
- Explore alternative optimization algorithms and solution-quality comparisons.

## 14. Final Validation, Reports, and Final Figures

- Final validation package: `artifacts/final_experiment_validation/` (39 convex-variance runs, 0 failures, all VALID; Pareto flags verified; percent recomputation diffs 0; plot series 33/33 exact).
- Quartic model comparison: `artifacts/quartic_model_comparison/` (LP vs convex variance vs quartic on the same 8-day inputs; comparison CSV, cross-checks, metadata, solver logs, three plots).
- Final research report: `reports/final_nco_research_report.md` (45-section structure).
- Quartic non-convex report: `reports/non_convex_optimization_report.md` (formulation, derivative analysis, three-model results, limitations).
- Final experiment summary: `reports/experiment_summary.md`.
- Research gap analysis: `reports/research_gap_analysis.md`.
- Reproducibility guide: `reports/reproducibility_guide.md`.
- Final quality check: `reports/final_quality_check.md`.
- Final audit: `reports/final_audit.md`.
- Final figures: 15 publication-quality plots in `artifacts/final_report/plots/` with SHA-256 manifest in `artifacts/final_report/tables/final_plot_manifest.csv`.

## 15. Contributors

Developed as an academic team project integrating Big Data Analytics and convex/non-convex optimization.

## 16. License and Dataset Attribution

This repository is intended for academic and educational use.

The M5 Forecasting dataset is subject to its original terms of use. Users should obtain the dataset from its official source and comply with the applicable competition and dataset licensing conditions before redistributing raw data.

---

**Repository:** https://github.com/Vijay-k-1554/supply-chain-optimizer
