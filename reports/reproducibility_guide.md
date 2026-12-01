# Reproducibility Guide: NCO Supply-Chain Optimization Project

## 1. Environment

- Python 3.11.7; numpy 2.4.6; pandas 2.2.3; scipy 1.16.3; scikit-learn 1.6.1;
  lightgbm 4.6.0; joblib 1.6.0; PyYAML 6.0.3; matplotlib 3.10.0; seaborn 0.13.2;
  pyarrow 23.0.1; pyspark 4.0.5; streamlit 1.67.0; altair 6.3.0; pytest 9.2.0.

## 2. Data acquisition and preparation

- M5 retail sales subset: processed via `scripts/run_m5_etl.py`.
- Default ETL configuration: `configs/data_pipeline.yaml`, which reads the bundled
  raw files under `data/subsets/m5_small/raw/` and writes under
  `data/subsets/m5_small/processed/`. Paths are relative to the project root.
- Synthetic supply-chain parameters: `configs/supply_chain.yaml` and supporting files.
- `configs/supply_chain.yaml` is the optimization configuration; it is not an ETL
  configuration.

## 3. Commands

```bash
python scripts/run_m5_etl.py
python -m pytest tests -q
python -m compileall -q src experiments scripts tests app.py
python experiments/quartic_study/run_quartic_study.py
python experiments/quartic_study/build_report.py
python experiments/nco_pareto_analysis/run_pareto_experiment.py
python experiments/quartic_model_comparison/run_quartic_comparison.py
python artifacts/final_experiment_validation/build_final_validation.py
python experiments/final_validation/run_additional_experiments.py
python experiments/final_validation/build_final_plots.py
```

The ETL command uses `configs/data_pipeline.yaml` by default. To pass an explicit
configuration, use:

```bash
python scripts/run_m5_etl.py --config configs/data_pipeline.yaml
```

## 4. Seeds and tolerances

- Robustness seeds: 20261201+.
- Variance experiment: solver tolerance 1e-6; feasibility tolerance 1e-6; max
  iterations 1000; lambda grid 100 ... 1,000,000.
- Quartic comparison: solver tolerance 1e-6; max iterations 1000; target
  utilization 0.45; quartic weight 1.0; LP warm start.
- Multi-weight quartic study: solver tolerance 1e-6; max iterations 1000; target
  utilization 0.45; weights `1, 10, 100, 1,000, 10,000, 100,000`; two feasible
  starts (LP warm start and greedy feasible); feasibility tolerance 1e-6;
  independent first-order optimality threshold 1e-4; active-set tolerance 1e-3.
- All regularized solutions are local solutions; no global optimality is claimed,
  particularly for the non-convex quartic model.

## 5. Outputs

- Final validation (39-run convex variance experiment):
  `artifacts/final_experiment_validation/`.
- Quartic comparison (LP vs convex variance vs quartic):
  `artifacts/quartic_model_comparison/` (`comparison_summary.csv`,
  `comparison_all_runs.csv`, `fresh_runs.csv`, `cross_checks.csv`,
  `metadata.json`, solver logs, and three plots).
- Multi-weight quartic study (main NCO experiment): `artifacts/quartic_study/`
  (`quartic_all_runs.csv`, `quartic_summary.csv`, `solver_diagnostics.csv`,
  `three_model_comparison.csv`, `cross_checks.csv`, `experiment_metadata.json`,
  solver logs, and weight/comparison plots).
- Standalone quartic write-up: `reports/non_convex_optimization_report.md`
  (generated from `artifacts/quartic_study/` by
  `experiments/quartic_study/build_report.py`).
- Final report: `artifacts/final_report/`, `reports/`.

## 6. Notes

- No machine-specific absolute paths in committed scripts (legacy `/content/` paths were fixed).
- On Windows, the PySpark ETL requires Hadoop's `winutils.exe` and `hadoop.dll`; set
  `HADOOP_HOME` to a directory containing `bin/winutils.exe` and `bin/hadoop.dll`, and add
  `%HADOOP_HOME%\bin` to `PATH` before running the ETL. The Hadoop 3.4.x build matches
  PySpark 4.0.5. Without these files Spark fails before the pipeline starts.
- The quartic comparison reads the existing 39-run results read-only and preserves them
  unchanged; its summary represents the variance model by the criterion-E lambda.
- The multi-weight quartic study likewise reads the 39-run results read-only, verifies
  input fingerprints, and cross-checks fresh LP and selected-variance solves against the
  saved values. The 39-run experiment is a separate convex benchmark and is never mixed
  with the quartic weight sweep.
- No secrets or raw data committed.
