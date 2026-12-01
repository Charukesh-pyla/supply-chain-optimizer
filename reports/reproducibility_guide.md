# Reproducibility Guide: NCO Supply-Chain Optimization Project

## 1. Environment

- Python 3.11.7; numpy 2.4.6; pandas 2.2.3; scipy 1.16.3; scikit-learn 1.6.1;
  lightgbm 4.6.0; joblib 1.6.0; PyYAML 6.0.3; matplotlib 3.10.0; seaborn 0.13.2;
  pyarrow 23.0.1; pyspark 4.0.5; streamlit 1.67.0; altair 6.3.0; pytest 9.2.0.

## 2. Data acquisition and preparation

- M5 retail sales subset: processed via `scripts/run_m5_etl.py`.
- Synthetic supply-chain parameters: `configs/supply_chain.yaml` and supporting files.

## 3. Commands

```bash
python -m pytest tests -q
python -m compileall -q src experiments scripts tests app.py
python experiments/nco_pareto_analysis/run_pareto_experiment.py
python artifacts/final_experiment_validation/build_final_validation.py
python experiments/final_validation/run_additional_experiments.py
python experiments/final_validation/build_final_plots.py
```

## 4. Seeds and tolerances

- Robustness seeds: 20261201+.
- Solver tolerance: 1e-6; feasibility tolerance: 1e-6; max iterations: 1000.
- Lambda grid: 100 ... 1,000,000.

## 5. Outputs

- Final validation: `artifacts/final_experiment_validation/`.
- Final report: `artifacts/final_report/`, `reports/`.

## 6. Notes

- No machine-specific absolute paths in committed scripts (legacy `/content/` paths were fixed).
- No secrets or raw data committed.
