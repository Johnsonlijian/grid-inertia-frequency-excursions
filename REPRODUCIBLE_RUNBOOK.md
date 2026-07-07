# Reproducible runbook

This runbook records the public reproducibility route. It intentionally excludes third-party raw data archives, credentials, submission manuscripts, cover letters and internal review files.

## Environment

Use Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Key checks

```powershell
python code\nordic_entsoe_robustness.py
python code\effective_temperature_test.py
python code\render_nc_figures.py
```

Expected key outputs:

- `results/effective_temperature/effective_temperature_results.md`
- `data_derived/entsoe/nordic_entsoe_merged.parquet`
- `figures/fig1_mechanism.pdf` and `figures/fig1_mechanism.png`
- `figures/fig2_gb_confound.pdf` through `figures/fig5_regime.pdf`
- rendered figure files under `figures/`

## Notes

- This repository is a code and derived-output package, not the active submission manuscript package.
- Raw third-party source data are not redistributed unless redistribution is clearly permitted by the source. Public endpoints are listed in `DATASETS_AND_LINKS.csv`.
- Some exploratory legacy scripts may require the public source data to be re-downloaded before full end-to-end execution.
