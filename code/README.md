# Code map

This directory contains the analysis and figure-rendering scripts included in the public reproducibility package.

## Figure renderer

- `render_nc_figures.py`: current submission-facing renderer for Figures 1-5.

## Dose-response and robustness

- `confound_control.py`: GB confound-controlled Poisson GLM.
- `nordic_confound.py`: Nordic GLM and K* estimates.
- `build_ie_periods.py`, `build_ie_dose.py`, `ie_preregistered_tests.py`: Ireland period build and preregistered tests.
- `nem/analyze_nem.py`: Australian NEM analysis.
- `nordic_entsoe_robustness.py` and `entsoe/`: Nordic total-load, VRE, price and interchange robustness.
- `effective_temperature_test.py`: exploratory noise-temperature interaction test.

## Physical signatures and simulations

- `swing_manipulation.py`: stochastic swing-equation manipulation.
- `network_manip/`: IEEE 39-bus multi-machine network manipulation.
- `spectral/`: spectral-corner diagnostic scripts. These scripts require intermediate PSD/window-feature files generated from the public source data.

## Data access

Raw third-party data are not redistributed in this repository. Public source endpoints are listed in `../DATASETS_AND_LINKS.csv`.

