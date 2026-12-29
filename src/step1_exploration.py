"""Step 1 - data understanding: structure, quality checks, descriptive statistics, figures."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from common import *

setup()
df = load_data()
out = {}

# ---- structure and quality checks -------------------------------------------------------
out["n_rows"], out["n_cols"] = df.shape
out["start"], out["end"] = str(df.index[0]), str(df.index[-1])
out["duplicated_timestamps"] = int(df.index.duplicated().sum())
full = pd.date_range(df.index[0], df.index[-1], freq="h")
out["missing_hours_in_regular_grid"] = int(len(full.difference(df.index)))
out["missing_values_total"] = int(df.isna().sum().sum())
out["rh_outside_0_100"] = int(((df.relative_humidity_2m < 0) | (df.relative_humidity_2m > 100)).sum())
out["cloud_outside_0_100"] = int(((df.cloud_cover < 0) | (df.cloud_cover > 100)).sum())
out["negative_precip_or_radiation"] = int(((df.precipitation < 0) | (df.shortwave_radiation < 0)).sum())
out["dewpoint_above_temp"] = int((df.dew_point_2m > df.temperature_2m + 0.05).sum())
dT = df.temperature_2m.diff().abs()
out["max_abs_hourly_temp_change"] = float(dT.max())
out["n_hourly_temp_jumps_gt_5C"] = int((dT > 5).sum())
out["share_zero_precip"] = float((df.precipitation == 0).mean())
out["share_wet_hours_ge_0.1mm"] = float((df.precipitation >= 0.1).mean())

desc = df.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
desc["skewness"] = df.skew().round(2)
desc.to_csv(TAB_DIR / "descriptive_statistics.csv")
save_json(out, "step1_quality.json")

# ---- figures ----------------------------------------------------------------------------
# 1) correlation heatmap
corr = df.corr()
corr.round(2).to_csv(TAB_DIR / "correlation_matrix.csv")
fig, ax = plt.subplots(figsize=(6.2, 5))
sns.heatmap(corr.rename(index=SHORT, columns=SHORT), annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .8}, annot_kws={"size": 8})
ax.set_title("Pearson correlation of hourly variables, 2015-2024")
ax.grid(False)
fig.savefig(FIG_DIR / "fig_correlation.png"); plt.close(fig)

# 2) overview time series: monthly mean temperature and one example week
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw={"width_ratios": [2, 1]})
monthly = df.temperature_2m.resample("MS").mean()
axs[0].plot(monthly.index, monthly.values, color="#1f4e79")
axs[0].set_title("Monthly mean temperature"); axs[0].set_ylabel("°C")
wk = df.loc["2024-07-08":"2024-07-14", "temperature_2m"]
axs[1].plot(wk.index, wk.values, color="#c0504d")
axs[1].set_title("One week of hourly data (July 2024)"); axs[1].set_ylabel("°C")
axs[1].tick_params(axis="x", rotation=30)
fig.savefig(FIG_DIR / "fig_overview_temperature.png"); plt.close(fig)

# 3) distributions: temperature vs precipitation (zero-inflated) vs radiation
fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
axs[0].hist(df.temperature_2m, bins=60, color="#1f4e79"); axs[0].set_title("Temperature (°C)")
wet = df.precipitation[df.precipitation >= 0.1]
axs[1].hist(wet, bins=60, color="#4f81bd"); axs[1].set_yscale("log")
axs[1].set_title(f"Precipitation ≥0.1 mm/h (log y)\n{out['share_zero_precip']*100:.0f}% of hours are exactly 0")
axs[2].hist(df.shortwave_radiation, bins=60, color="#e69f00"); axs[2].set_yscale("log")
axs[2].set_title("Shortwave radiation (W/m², log y)")
fig.savefig(FIG_DIR / "fig_distributions.png"); plt.close(fig)

# 4) mean daily cycle by season (UTC hours)
d = df.copy(); d["hour"] = d.index.hour; d["season"] = d.index.month.map(
    {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
     9: "SON", 10: "SON", 11: "SON"})
fig, ax = plt.subplots(figsize=(5, 3.2))
for s, g in d.groupby("season"):
    ax.plot(g.groupby("hour").temperature_2m.mean(), label=s)
ax.set_xlabel("Hour of day (UTC)"); ax.set_ylabel("Mean temperature (°C)"); ax.legend(ncol=2)
ax.set_title("Mean daily cycle by season")
fig.savefig(FIG_DIR / "fig_daily_cycle_by_season.png"); plt.close(fig)

print(json.dumps(out, indent=1)); print(desc)
