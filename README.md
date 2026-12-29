# Kaunas weather: gap reconstruction, seasonality, PCA and 24-hour temperature forecasting

*Data Science Project* (P170M121), Kaunas University of Technology.
Data: Open-Meteo historical weather API (ERA5 reanalysis), Kaunas, hourly 2015-2024 (87,672 rows, 8 variables).

## Research questions

1. **Interpolation** - how well do linear, cubic-spline, Lagrange and Fourier-anomaly interpolation reconstruct simulated gaps of 1-72 h?
2. **Fourier analysis** - which periods dominate temperature and how much variance do harmonics explain?
3. **PCA** - how many components describe the 8 variables? (eigen-decomposition and SVD, raw data and anomalies)
4. **Prediction** - do ridge / lasso regression and KNN beat naive baselines for horizons 1-72 h?
5. **Poisson / exponential** - are rain events a Poisson process?

## Repository structure

```
fetch\_data.py            download the data from Open-Meteo (run first)
run\_all.sh               reproduce all results
src/common.py            paths, harmonic (Fourier) regression, helpers
src/step1\_exploration.py data quality checks, descriptive statistics, figures
src/step2\_interpolation.py   masked-gap experiment, 6 methods
src/step3\_fourier.py     DFT, periodogram, harmonic regression
src/step4\_pca.py         PCA via eigendecomposition and SVD
src/step5\_prediction.py  baselines, ridge, lasso, KNN, block bootstrap
src/step6\_poisson.py     dispersion index, exponential / Weibull fits
src/make\_gantt.py        project schedule figure
results/tables, results/figures   all generated outputs
docs/project\_plan.md     objective, hypotheses, risks
data/README.md           variable dictionary and licence
```

## Quick start

```bash
python -m venv .venv \&\& source .venv/bin/activate    # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python fetch\_data.py          # \~1 minute, creates data/kaunas\_hourly\_2015\_2024.csv
bash run\_all.sh               # \~3 minutes
```

All random steps use `SEED = 42` (`src/common.py`).

## Experimental design (anti-leakage rules)

* Chronological split: train 2015-2022, validation 2023, test 2024. No shuffling.
* The Fourier climatology and all scalers are fitted on training years only.
* Hyper-parameters are chosen on 2023; the final models are refitted on 2015-2023 and scored once on 2024.

## Main results (details in the report)

|question|result|
|-|-|
|Interpolation|cubic Lagrange wins up to 3 h; Fourier-anomaly interpolation wins from 6 h on (-55 % RMSE vs linear at 24 h); degree-11 Lagrange diverges|
|Fourier|annual + diurnal harmonics explain 80.8 % of test-year variance of temperature (annual amplitude 10.8 °C, diurnal 2.7 °C)|
|PCA|PC1-PC3 explain 69.5 % of variance; 4 components 80.0 %|
|Prediction (24 h)|RMSE 2.65 °C (ridge) vs 2.74 °C (best naive baseline): 3.4 % lower, 95 % CI \[1.4, 5.2] %|
|Rain events|over-dispersed (D = 1.26), inter-event times are not exponential (CV = 1.51, KS p < 1e-30)|

## Limitations

Reanalysis (model-based) data, one location, 10 years, hourly UTC time stamps. See the report for a full discussion.

## Licence / data attribution

Code: MIT. Data: Open-Meteo (CC BY 4.0), contains modified Copernicus Climate Change Service information (ERA5).

