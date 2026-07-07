# Grid inertia and frequency-excursion risk

This repository contains the reproducibility package for the manuscript:

**Grid inertia suppresses frequency-excursion risk across power systems**

The package provides the analysis scripts, selected derived analysis tables, figure-rendering code, results summaries and public data-source registry used to support the manuscript. It is intended for editor/reviewer access and later public reproducibility.

## Repository contents

- `code/`: analysis, robustness, simulation, network-manipulation and figure-rendering scripts.
- `data_derived/`: selected lightweight derived tables and results needed for review and figure checks.
- `results/`: statistical and robustness summaries.
- `figures/`: rendered figure outputs.
- `DATASETS_AND_LINKS.csv`: source registry for all third-party datasets.
- `REPRODUCIBLE_RUNBOOK.md`: reproduction route and expected outputs.
- `requirements.txt`: Python dependencies.
- `PREREGISTRATION_third_grid_2026-07-04.md`: preregistration note for the Ireland third-grid test.
- `RESULTS_nordic_entsoe_robustness.md`: Nordic ENTSO-E robustness summary.

## Data boundary

Large third-party raw downloads are not redistributed here. In particular, GB 1-second raw-frequency downloads and other large source archives are excluded. Public endpoints and retrieval notes are listed in `DATASETS_AND_LINKS.csv`; derived lightweight analysis tables are included where appropriate for reproducibility and review.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python code\render_nc_figures.py
.\.venv\Scripts\python code\effective_temperature_test.py
.\.venv\Scripts\python code\nordic_entsoe_robustness.py
```

See `REPRODUCIBLE_RUNBOOK.md` for details and expected outputs.

## Citation

Use `CITATION.cff` for software/package citation metadata. A manuscript DOI will be added after publication.

