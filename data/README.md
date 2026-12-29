# Data

`kaunas_hourly_2015_2024.csv` is downloaded with `python fetch_data.py` (repository root).

* **Source:** Open-Meteo Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api), free for non-commercial use, CC BY 4.0 licence. Underlying data: ERA5 / ERA5-Land reanalysis (ECMWF / Copernicus Climate Change Service).
* **Location:** Kaunas, Lithuania (54.8985 N, 23.9036 E). **Period:** 2015-01-01 to 2024-12-31, hourly, UTC.
* **Size:** 87,672 rows x 9 columns, no missing values.

| column | unit | meaning |
|---|---|---|
| time | UTC | timestamp (hourly) |
| temperature_2m | °C | air temperature at 2 m |
| relative_humidity_2m | % | relative humidity at 2 m |
| dew_point_2m | °C | dew point at 2 m |
| surface_pressure | hPa | pressure at the surface |
| wind_speed_10m | km/h | wind speed at 10 m |
| precipitation | mm | precipitation (rain + snow water equivalent) of the preceding hour |
| cloud_cover | % | total cloud cover |
| shortwave_radiation | W/m² | global (shortwave) solar radiation, mean of the preceding hour |

The CSV is listed in the repository only if you choose to commit it (7 MB); it can always be re-created with the script.
