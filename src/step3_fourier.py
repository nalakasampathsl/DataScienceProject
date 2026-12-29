"""Step 3 - Fourier analysis: periodogram, dominant periods, harmonic regression, variance explained."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

from common import *

setup()
df = load_data()
temp = df.temperature_2m
N = len(temp)
x = temp.values - temp.values.mean()

# ---- discrete Fourier transform ---------------------------------------------------------
X = np.fft.rfft(x)
freq = np.fft.rfftfreq(N, d=1.0)               # cycles per hour
amp = 2 * np.abs(X) / N                        # amplitude of each sinusoid (°C)
period_h = np.r_[np.inf, 1 / freq[1:]]
# Parseval check: sum x^2 = (1/N) * sum |X|^2 over the full spectrum
parseval = (np.sum(x ** 2), np.sum(np.abs(np.fft.fft(x)) ** 2) / N)
top = np.argsort(amp)[::-1][:8]
peaks = pd.DataFrame({"period_days": period_h[top] / 24, "amplitude_C": amp[top],
                      "variance_share_pct": 100 * (amp[top] ** 2 / 2) / x.var()})
peaks.to_csv(TAB_DIR / "fourier_top_peaks.csv", index=False)
print(peaks.round(3)); print("Parseval:", parseval)

# ---- harmonic regression, variance explained for every variable (fit 2015-2022, test 2023-2024)
rows = []
cfgs = {"annual only (k=1)": dict(k_year=1, k_day=0, interaction=False),
        "daily only (k=1)": dict(k_year=0, k_day=1, interaction=False),
        "annual+daily (k=1,1)": dict(k_year=1, k_day=1, interaction=False),
        "annual+daily (k=3,3)": dict(k_year=3, k_day=3, interaction=False),
        "k=3,3 + seasonal-diurnal interaction": dict(k_year=3, k_day=3, interaction=True)}
for v in VARS:
    s = df[v]
    tr, te = s[:TRAIN_END], s[f"{VAL_YEAR}-01-01":]
    for name, cfg in cfgs.items():
        if cfg["k_year"] == 0:
            # daily only: use design without annual columns
            Xd = harmonic_design(tr.index, k_year=0, k_day=1, interaction=False)
            b, *_ = np.linalg.lstsq(Xd, tr.values, rcond=None)
            pred_te = harmonic_design(te.index, 0, 1, False) @ b
        else:
            m = HarmonicModel(**cfg).fit(tr); pred_te = m.predict(te.index)
        r2 = 1 - np.sum((te.values - pred_te) ** 2) / np.sum((te.values - te.values.mean()) ** 2)
        rows.append({"variable": v, "model": name, "test_R2": float(r2)})
r2tab = pd.DataFrame(rows).pivot(index="variable", columns="model", values="test_R2")[list(cfgs)]
r2tab.round(3).to_csv(TAB_DIR / "fourier_r2_by_variable.csv")
print(r2tab.round(3))

# number-of-harmonics sweep for temperature (test R2)
sweep = []
for kd in range(1, 7):
    for ky in (1, 2, 3, 4):
        m = HarmonicModel(ky, kd, True).fit(temp[:TRAIN_END]); te = temp[f"{VAL_YEAR}-01-01":]
        p = m.predict(te.index)
        sweep.append({"k_year": ky, "k_day": kd, "test_R2": float(1 - np.sum((te - p) ** 2) / np.sum((te - te.mean()) ** 2)),
                      "test_RMSE": rmse(te, p)})
pd.DataFrame(sweep).to_csv(TAB_DIR / "fourier_harmonic_sweep.csv", index=False)

# summary for report
hm = HarmonicModel().fit(temp[:TRAIN_END]); te = temp[f"{VAL_YEAR}-01-01":]
pte = hm.predict(te.index)
anom = temp - hm.predict(temp.index)
summary = {"parseval_time": float(parseval[0]), "parseval_freq": float(parseval[1]),
           "temp_test_R2_main_model": float(1 - np.sum((te - pte) ** 2) / np.sum((te - te.mean()) ** 2)),
           "temp_test_RMSE_main_model": rmse(te, pte),
           "anomaly_std_all": float(anom.std()),
           "annual_amplitude_C": float(amp[np.argmin(np.abs(period_h / 24 - 365.2425))]),
           "diurnal_amplitude_C": float(amp[np.argmin(np.abs(period_h - 24))]),
           "anomaly_lag1d_autocorr": float(anom.autocorr(24)), "anomaly_lag3d_autocorr": float(anom.autocorr(72)),
           "anomaly_lag1h_autocorr": float(anom.autocorr(1))}
save_json(summary, "step3_fourier_summary.json"); print(summary)

# ---- figures ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax = axs[0]
m = period_h > 0
ax.loglog(period_h[1:] / 24, amp[1:], color="#1f4e79", lw=0.6)
for p_days, lab in [(365.2425, "1 year"), (1, "24 h"), (0.5, "12 h")]:
    i = np.argmin(np.abs(period_h / 24 - p_days)); ax.plot(period_h[i] / 24, amp[i], "o", color="#c0504d")
    ax.annotate(lab, (period_h[i] / 24, amp[i]), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("Period (days)"); ax.set_ylabel("Amplitude (°C)"); ax.set_title("Amplitude spectrum of hourly temperature")
ax = axs[1]
f1, P1 = welch(temp.values - temp.mean(), fs=24, nperseg=24 * 365 * 2)       # cycles/day
f2, P2 = welch(anom.values - anom.mean(), fs=24, nperseg=24 * 365 * 2)
ax.loglog(f1[1:], P1[1:], label="raw temperature", color="#1f4e79")
ax.loglog(f2[1:], P2[1:], label="anomaly (harmonics removed)", color="#e69f00")
ax.set_xlabel("Frequency (cycles/day)"); ax.set_ylabel("PSD (°C² per cycle/day)")
ax.set_title("Welch power spectral density"); ax.legend(fontsize=8)
fig.savefig(FIG_DIR / "fig_fourier_spectrum.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
seg = slice("2024-01-01", "2024-12-31")
te_d, pte_d = te.resample("D").mean(), pd.Series(pte, index=te.index).resample("D").mean()
axs[0].plot(te_d.index, te_d.values, lw=0.7, color="grey", label="observed (daily mean)")
axs[0].plot(pte_d.index, pte_d.values, lw=1.3, color="#c0504d", label="harmonic model (daily mean)"); axs[0].legend(fontsize=8)
axs[0].set_title("Harmonic fit, test years 2023-2024"); axs[0].set_ylabel("°C"); axs[0].tick_params(axis="x", rotation=25)
wk = slice("2024-07-08", "2024-07-14")
axs[1].plot(temp[wk].index, temp[wk].values, color="grey", label="observed")
axs[1].plot(temp[wk].index, hm.predict(temp[wk].index), color="#c0504d", label="harmonic model")
axs[1].set_title("One week (July 2024)"); axs[1].legend(fontsize=8); axs[1].tick_params(axis="x", rotation=25)
fig.savefig(FIG_DIR / "fig_fourier_fit.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
order = r2tab.mean(axis=1).sort_values().index
r2tab.loc[order, ["annual only (k=1)", "annual+daily (k=1,1)", "k=3,3 + seasonal-diurnal interaction"]].rename(index=SHORT).plot.barh(ax=ax, width=0.75)
ax.set_xlabel("R² on 2023-2024"); ax.set_title("Variance explained by harmonic regression"); ax.legend(fontsize=7)
fig.savefig(FIG_DIR / "fig_fourier_r2_by_variable.png"); plt.close(fig)
