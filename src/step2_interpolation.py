"""Step 2 - gap reconstruction. Open-Meteo has no gaps, so gaps are simulated (masked) in the
test years 2023-2024 and the hidden true values are used to score each interpolation method.

Methods (lecture 'Data imputation and interpolation'):
  linear            piecewise-linear interpolation between the two gap edges
  cubic_spline      cubic spline through +-12 context hours (not-a-knot)
  lagrange_local    Lagrange polynomial of degree 3 through the 2 nearest points on each side
  lagrange_high     Lagrange polynomial of degree 11 through 6 points on each side (Runge test)
  anomaly_linear    harmonic climatology (Fourier regression fitted on 2015-2022) + linear
                    interpolation of the anomaly (observation - climatology) across the gap
  climatology       harmonic climatology only (ignores observations)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, BarycentricInterpolator

from common import *

setup()
rng = np.random.default_rng(SEED)
df = load_data()
temp = df.temperature_2m
train = temp[:TRAIN_END]
hm = HarmonicModel().fit(train)
clim_all = pd.Series(hm.predict(temp.index), index=temp.index)

y = temp.values
clim = clim_all.values
test_start = temp.index.get_loc(pd.Timestamp(f"{VAL_YEAR}-01-01"))
N = len(y)
GAPS = [1, 2, 3, 6, 12, 24, 48, 72]
TRIALS = 1000
METHODS = ["linear", "cubic_spline", "lagrange_local", "lagrange_high", "anomaly_linear", "climatology"]


def reconstruct(i0, L):
    """Return dict method -> predictions for hours i0 .. i0+L-1 (hidden)."""
    gi = np.arange(i0, i0 + L)
    left, right = i0 - 1, i0 + L
    res = {}
    # linear
    res["linear"] = np.interp(gi, [left, right], [y[left], y[right]])
    # cubic spline on a +-12 h context (gap excluded)
    ctx = np.r_[np.arange(left - 11, left + 1), np.arange(right, right + 12)]
    res["cubic_spline"] = CubicSpline(ctx, y[ctx])(gi)
    # local Lagrange (cubic): 2 points each side
    c4 = np.array([left - 1, left, right, right + 1])
    res["lagrange_local"] = BarycentricInterpolator(c4, y[c4])(gi)
    # high-degree Lagrange: 6 points each side
    c12 = np.r_[np.arange(left - 5, left + 1), np.arange(right, right + 6)]
    res["lagrange_high"] = BarycentricInterpolator(c12, y[c12])(gi)
    # anomaly interpolation: climatology + linear interpolation of anomaly
    a_l, a_r = y[left] - clim[left], y[right] - clim[right]
    res["anomaly_linear"] = clim[gi] + np.interp(gi, [left, right], [a_l, a_r])
    res["climatology"] = clim[gi]
    return res


rows, err_store = [], {}
for L in GAPS:
    starts = rng.integers(test_start + 20, N - L - 20, size=TRIALS)
    errs = {m: [] for m in METHODS}
    for i0 in starts:
        rec = reconstruct(int(i0), L)
        truth = y[i0:i0 + L]
        for m in METHODS:
            errs[m].append(rec[m] - truth)
    for m in METHODS:
        e = np.concatenate(errs[m])
        per_trial_mse = np.array([np.mean(x ** 2) for x in errs[m]])
        boot = [np.sqrt(per_trial_mse[rng.integers(0, TRIALS, TRIALS)].mean()) for _ in range(300)]
        rows.append({"gap_hours": L, "method": m, "rmse": float(np.sqrt(np.mean(e ** 2))),
                     "mae": float(np.mean(np.abs(e))), "rmse_ci_low": float(np.percentile(boot, 2.5)),
                     "rmse_ci_high": float(np.percentile(boot, 97.5))})
    err_store[L] = {m: np.array([np.mean(x ** 2) for x in errs[m]]) for m in METHODS}

res = pd.DataFrame(rows)
res.to_csv(TAB_DIR / "interpolation_rmse.csv", index=False)
piv = res.pivot(index="gap_hours", columns="method", values="rmse")[METHODS]
print(piv.round(3))

# paired tests: Wilcoxon signed-rank on per-trial MSE (best method vs linear)
from scipy.stats import wilcoxon
tests = {}
for L in GAPS:
    best = piv.loc[L].idxmin()
    d = {"best_method": best, "best_rmse": float(piv.loc[L, best]), "linear_rmse": float(piv.loc[L, "linear"])}
    if best != "linear":
        d["wilcoxon_p_vs_linear"] = float(wilcoxon(err_store[L][best], err_store[L]["linear"]).pvalue)
        d["relative_gain_vs_linear_pct"] = float(100 * (1 - piv.loc[L, best] / piv.loc[L, "linear"]))
    tests[str(L)] = d
save_json(tests, "step2_interpolation_summary.json")
print(json.dumps(tests, indent=1))

# ---- figures ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
style = {"linear": ("#7f7f7f", "o"), "cubic_spline": ("#1f77b4", "s"), "lagrange_local": ("#2ca02c", "^"),
         "lagrange_high": ("#d62728", "v"), "anomaly_linear": ("#9467bd", "D"), "climatology": ("#bcbd22", "x")}
for m in METHODS:
    ax.plot(piv.index, piv[m], marker=style[m][1], color=style[m][0], label=m)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(GAPS); ax.set_xticklabels(GAPS)
ax.set_ylim(0.3, 25)
ax.annotate("lagrange_high exceeds 25 °C\nfor gaps ≥ 12 h (off scale)", xy=(12, 24), xytext=(1.3, 12), fontsize=8, color="#d62728", arrowprops=dict(arrowstyle="->", color="#d62728"))
ax.set_xlabel("Gap length (hours)"); ax.set_ylabel("RMSE (°C)")
ax.set_title("Reconstruction error of simulated gaps (1000 gaps per length, test years)")
ax.legend(fontsize=8, ncol=2)
fig.savefig(FIG_DIR / "fig_interp_rmse_vs_gap.png"); plt.close(fig)

# one illustrative 24 h gap
i0 = temp.index.get_loc(pd.Timestamp("2024-06-10 03:00")); L = 24
rec = reconstruct(i0, L)
idx = temp.index[i0 - 24:i0 + L + 24]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(idx, y[i0 - 24:i0 + L + 24], color="black", lw=2, label="truth (hidden in gap)")
for m in ["linear", "cubic_spline", "lagrange_high", "anomaly_linear"]:
    ax.plot(temp.index[i0:i0 + L], rec[m], color=style[m][0], label=m)
ax.axvspan(temp.index[i0], temp.index[i0 + L - 1], color="grey", alpha=0.15)
seg_vals = y[i0 - 24:i0 + L + 24]
ax.set_ylim(seg_vals.min() - 6, seg_vals.max() + 6)
ax.text(0.98, 0.04, f"lagrange_high reaches {rec['lagrange_high'].min():.0f} °C (off scale)", transform=ax.transAxes, ha="right", fontsize=8, color="#d62728")
ax.set_ylabel("°C"); ax.set_title("Example: a 24-hour gap (shaded) filled by four methods")
ax.legend(fontsize=8); ax.tick_params(axis="x", rotation=25)
fig.savefig(FIG_DIR / "fig_interp_example_gap.png"); plt.close(fig)
