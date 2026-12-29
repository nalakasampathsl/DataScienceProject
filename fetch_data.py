"""Download hourly historical weather for Kaunas from the Open-Meteo Archive API.

Usage:  python fetch_data.py
Output: data/kaunas_hourly_2015_2024.csv   (about 87,672 rows, one per hour)
Requires: pip install pandas requests
"""
import os
import time

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = 54.8985, 23.9036          # Kaunas
START_YEAR, END_YEAR = 2015, 2024
VARIABLES = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "surface_pressure", "wind_speed_10m", "precipitation",
    "cloud_cover", "shortwave_radiation",
]


def fetch_year(year: int, retries: int = 4) -> pd.DataFrame:
    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
        "hourly": ",".join(VARIABLES), "timezone": "UTC",
    }
    for attempt in range(retries):
        r = requests.get(URL, params=params, timeout=60)
        if r.status_code == 200:
            return pd.DataFrame(r.json()["hourly"])
        wait = 20 * (attempt + 1)      # back off if the free-tier rate limit is hit
        print(f"  {year}: HTTP {r.status_code}, retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"Could not download {year}: {r.text[:200]}")


def main() -> None:
    frames = []
    for year in range(START_YEAR, END_YEAR + 1):
        print(f"Downloading {year} ...")
        frames.append(fetch_year(year))
        time.sleep(2)
    df = pd.concat(frames, ignore_index=True)
    os.makedirs("data", exist_ok=True)
    out = "data/kaunas_hourly_2015_2024.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {out}")


if __name__ == "__main__":
    main()
