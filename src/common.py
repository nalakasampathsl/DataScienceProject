"""Shared helpers: paths, data loading, harmonic (Fourier) regression, plotting style."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "kaunas_hourly_2015_2024.csv"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"

VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
        "wind_speed_10m", "precipitation", "cloud_cover", "shortwave_radiation"]
SHORT = {"temperature_2m": "Temp", "relative_humidity_2m": "RH", "dew_point_2m": "DewPt",
         "surface_pressure": "Press", "wind_speed_10m": "Wind", "precipitation": "Precip",
         "cloud_cover": "Cloud", "shortwave_radiation": "Rad"}

YEAR_H = 365.2425 * 24          # mean length of the tropical year in hours
T0 = pd.Timestamp("2015-01-01")
TRAIN_END = "2022-12-31 23:00"   # training years 2015-2022
VAL_YEAR, TEST_YEAR = 2023, 2024
SEED = 42


def setup():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 9,
                         "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.autolayout": True})


def load_data(path=DATA_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time").sort_index()
    return df


def save_json(obj, name):
    with open(TAB_DIR / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def hours_since_start(index) -> np.ndarray:
    return np.asarray((index - T0) / pd.Timedelta(hours=1), dtype=float)


def harmonic_design(index, k_year=3, k_day=3, interaction=True) -> np.ndarray:
    """Design matrix of a Fourier (harmonic) regression with annual and diurnal terms.

    columns: 1, {sin,cos}(2*pi*k*t/8765.8 h) k<=k_year, {sin,cos}(2*pi*k*t/24 h) k<=k_day and,
    optionally, products of the first annual harmonic with the first two diurnal harmonics
    (the diurnal cycle has a different amplitude in summer and winter).
    """
    t = hours_since_start(index)
    cols = [np.ones_like(t)]
    for k in range(1, k_year + 1):
        cols += [np.sin(2 * np.pi * k * t / YEAR_H), np.cos(2 * np.pi * k * t / YEAR_H)]
    for k in range(1, k_day + 1):
        cols += [np.sin(2 * np.pi * k * t / 24), np.cos(2 * np.pi * k * t / 24)]
    if interaction:
        a = [np.sin(2 * np.pi * t / YEAR_H), np.cos(2 * np.pi * t / YEAR_H)]
        for k in (1, 2):
            d = [np.sin(2 * np.pi * k * t / 24), np.cos(2 * np.pi * k * t / 24)]
            cols += [x * y for x in a for y in d]
    return np.column_stack(cols)


class HarmonicModel:
    """Ordinary least squares on harmonic_design (Fourier regression, one variable)."""

    def __init__(self, k_year=3, k_day=3, interaction=True):
        self.k_year, self.k_day, self.interaction = k_year, k_day, interaction

    def fit(self, series: pd.Series):
        X = harmonic_design(series.index, self.k_year, self.k_day, self.interaction)
        self.beta_, *_ = np.linalg.lstsq(X, series.values, rcond=None)
        return self

    def predict(self, index) -> np.ndarray:
        return harmonic_design(index, self.k_year, self.k_day, self.interaction) @ self.beta_


def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))
