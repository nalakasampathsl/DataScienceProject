# Project plan (Data Science Project P170M121)

## Title
Hourly weather in Kaunas 2015-2024: gap reconstruction, seasonality, dimensionality and short-term temperature forecasting

## Idea and purpose
Hourly weather series are used for energy planning, agriculture and urban services, but sensor records often contain gaps and
short-term forecasts must beat very strong naive baselines. The project studies five connected questions with methods from the course.

## Objective (SMART)
Using the hourly record of Kaunas, build a 24-hour-ahead temperature forecast that lowers the RMSE on the untouched year 2024 by at least 5 %
relative to the strongest naive baseline, and answer four supporting questions (gap filling, seasonality, dimensionality, rain-event statistics)
within one semester, with all code reproducible from this repository.

## Hypotheses (fixed before the experiments)
| id | hypothesis | expected result | verdict (see report) |
|---|---|---|---|
| H1 | For gaps of at least 6 h, interpolating the anomaly from a Fourier climatology beats plain linear interpolation; for gaps up to 3 h, cubic polynomials beat linear by at least 10 %; a degree-11 Lagrange polynomial is unstable for long gaps | Lower RMSE | partly supported: cubic gain over linear is 3 % at 1 h (below the 10 % threshold) but 10 % at 2 h and 15 % at 3 h; (b) and (c) confirmed |
| H2 | An annual + diurnal harmonic regression explains at least 80 % of temperature variance on unseen years | R² >= 0.80 | supported (0.81) |
| H3 | Three principal components explain at least 70 % of the variance of the 8 standardised variables | cumulative >= 70 % | not supported (69.5 %) |
| H4 | Ridge/lasso or KNN beat the best naive baseline by at least 5 % RMSE at 24 h | gain >= 5 % | not supported (3.4 %) |
| H5 | Rain events are not a homogeneous Poisson process: daily counts are over-dispersed and times between events are not exponential | D > 1, CV > 1 | supported |

## Methodology
CRISP-DM: business understanding, data understanding, data preparation, modelling, evaluation, deployment (GitHub + report + talk).
Schedule: `results/figures/fig_gantt.png`.

## Risks and mitigation
| risk | probability | impact | mitigation |
|---|---|---|---|
| API unavailable / rate-limited | medium | high | download once, keep CSV, retry with back-off in `fetch_data.py` |
| Naive baselines too strong, no model gain | high | medium | report honest negative results, analyse by horizon |
| Information leakage between train and test | medium | high | chronological split, climatology and scalers fitted on training years only |
| Reanalysis is not station data | certain | medium | state limitation, do not claim station accuracy |
| Over-running scope | medium | medium | fixed weekly plan, one method family per question |
