"""Step 5 - predict 2-m temperature h hours ahead.

Target (anomaly form): y = T(t+h) - clim(t+h), where clim is the harmonic (Fourier) climatology fitted
on 2015-2022. Final forecast = clim(t+h) + predicted anomaly.

Baselines : persistence T(t); climatology clim(t+h); anomaly persistence clim(t+h) + rho_h * a(t).
Models    : OLS / Ridge / Lasso (linear, L2 / L1 penalty) and k-nearest-neighbours regression.
Split     : train 2015-2022, validation 2023 (hyper-parameters), refit on 2015-2023, test 2024.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import *

setup()
df = load_data()
temp = df.temperature_2m
hm = HarmonicModel().fit(temp[:TRAIN_END])
clim = pd.Series(hm.predict(df.index), index=df.index)
anom = temp - clim

HORIZONS = [1, 3, 6, 12, 24, 48, 72]
H_MAIN = 24


def make_features(df):
    X = pd.DataFrame(index=df.index)
    for v in VARS:
        X[SHORT[v]] = df[v]
    for lag in (0, 3, 6, 12, 24):
        X[f"T_anom_lag{lag}"] = anom.shift(lag)
    X["Press_tend3"] = df.surface_pressure - df.surface_pressure.shift(3)
    t = hours_since_start(df.index)
    X["sin_day"], X["cos_day"] = np.sin(2 * np.pi * t / 24), np.cos(2 * np.pi * t / 24)
    X["sin_year"], X["cos_year"] = np.sin(2 * np.pi * t / YEAR_H), np.cos(2 * np.pi * t / YEAR_H)
    return X

FEATS = make_features(df)


def build(h):
    X = FEATS.copy()
    t_target = hours_since_start(df.index) + h
    X["sin_day_target"], X["cos_day_target"] = np.sin(2 * np.pi * t_target / 24), np.cos(2 * np.pi * t_target / 24)
    y_target = temp.shift(-h)
    clim_target = clim.shift(-h)
    data = X.assign(y=y_target - clim_target, y_abs=y_target, clim_t=clim_target, T_now=temp, a_now=anom).dropna()
    return data


def split(data):
    tr = data.index <= pd.Timestamp(TRAIN_END)
    va = (data.index.year == VAL_YEAR)
    te = (data.index.year == TEST_YEAR)
    return tr, va, te


def knn_predictions(Xtr, ytr, Xq, ks, weights=("uniform", "distance")):
    nn = NearestNeighbors(n_neighbors=max(ks), algorithm="auto", n_jobs=-1).fit(Xtr)
    dist, ind = nn.kneighbors(Xq)
    out = {}
    for k in ks:
        d, i = dist[:, :k], ind[:, :k]
        out[(k, "uniform")] = ytr[i].mean(axis=1)
        w = 1.0 / np.maximum(d, 1e-9); w /= w.sum(axis=1, keepdims=True)
        out[(k, "distance")] = (ytr[i] * w).sum(axis=1)
    return out


def block_bootstrap_gain(err_model, err_base, index, n_boot=2000, block_days=7, seed=SEED):
    """95% CI for relative RMSE gain 1 - RMSE_model/RMSE_base using resampled 7-day blocks."""
    rng = np.random.default_rng(seed)
    blk = ((index - index[0]) / pd.Timedelta(days=block_days)).astype(int)
    sm = pd.Series(err_model ** 2).groupby(blk).agg(["sum", "count"]).values
    sb = pd.Series(err_base ** 2).groupby(blk).agg(["sum", "count"]).values
    B = len(sm); gains = []
    for _ in range(n_boot):
        j = rng.integers(0, B, B)
        gains.append(1 - np.sqrt(sm[j, 0].sum() / sm[j, 1].sum()) / np.sqrt(sb[j, 0].sum() / sb[j, 1].sum()))
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


ALPHAS_R = np.logspace(-2, 4, 13)
ALPHAS_L = np.logspace(-4, 0, 9)
KS = [5, 10, 20, 40, 80, 160, 320]

rows, tuning, extras = [], {}, {}
for h in HORIZONS:
    data = build(h)
    tr, va, te = split(data)
    feat_cols = [c for c in data.columns if c not in ("y", "y_abs", "clim_t", "T_now", "a_now")]
    Xtr, Xva, Xte = data.loc[tr, feat_cols], data.loc[va, feat_cols], data.loc[te, feat_cols]
    ytr, yva, yte = data.loc[tr, "y"].values, data.loc[va, "y"].values, data.loc[te, "y"].values
    sc = StandardScaler().fit(Xtr)
    Ztr, Zva = sc.transform(Xtr), sc.transform(Xva)

    # baselines (on test year) ------------------------------------------------------------
    abs_te = data.loc[te, "y_abs"].values
    pers = data.loc[te, "T_now"].values
    clim_te = data.loc[te, "clim_t"].values
    rho = float((data.loc[tr, "a_now"] * ytr).sum() / (data.loc[tr, "a_now"] ** 2).sum())
    preds = {"persistence": pers, "climatology": clim_te,
             "anomaly_persistence": clim_te + rho * data.loc[te, "a_now"].values}

    # tune on validation --------------------------------------------------------------------
    r_val = {a: rmse(yva, Ridge(alpha=a).fit(Ztr, ytr).predict(Zva)) for a in ALPHAS_R}
    l_val = {a: rmse(yva, Lasso(alpha=a, max_iter=5000).fit(Ztr, ytr).predict(Zva)) for a in ALPHAS_L}
    kp = knn_predictions(Ztr, ytr, Zva, KS)
    k_val = {kk: rmse(yva, p) for kk, p in kp.items()}
    best_a_r, best_a_l = min(r_val, key=r_val.get), min(l_val, key=l_val.get)
    best_k = min(k_val, key=k_val.get)
    tuning[h] = {"ridge": r_val, "lasso": l_val, "knn": {f"{k}|{w}": v for (k, w), v in k_val.items()},
                 "best_ridge_alpha": float(best_a_r), "best_lasso_alpha": float(best_a_l), "best_knn": list(best_k)}

    # refit on 2015-2023, evaluate on 2024 --------------------------------------------------
    trva = tr | va
    sc2 = StandardScaler().fit(data.loc[trva, feat_cols])
    Ztv, Zte = sc2.transform(data.loc[trva, feat_cols]), sc2.transform(Xte)
    ytv = data.loc[trva, "y"].values
    ols = LinearRegression().fit(Ztv, ytv)
    ridge = Ridge(alpha=best_a_r).fit(Ztv, ytv)
    lasso = Lasso(alpha=best_a_l, max_iter=5000).fit(Ztv, ytv)
    knn = knn_predictions(Ztv, ytv, Zte, [best_k[0]])[(best_k[0], best_k[1])]
    preds["ols"] = clim_te + ols.predict(Zte)
    preds["ridge"] = clim_te + ridge.predict(Zte)
    preds["lasso"] = clim_te + lasso.predict(Zte)
    preds["knn"] = clim_te + knn
    for m, p in preds.items():
        rows.append({"horizon_h": h, "method": m, "test_rmse": rmse(abs_te, p),
                     "test_mae": float(np.mean(np.abs(abs_te - p))), "n_test": int(te.sum())})
    if h == H_MAIN:
        idx_te = data.index[te]
        e = {m: abs_te - p for m, p in preds.items()}
        ci = {m: block_bootstrap_gain(e[m], e["anomaly_persistence"], idx_te) for m in ("ridge", "lasso", "knn", "ols")}
        ci["knn_vs_ridge"] = block_bootstrap_gain(e["knn"], e["ridge"], idx_te)
        extras = {"rho_24": rho, "ci_gain_vs_anomaly_persistence": ci,
                  "ridge_alpha": float(best_a_r), "lasso_alpha": float(best_a_l), "knn_k": int(best_k[0]), "knn_weights": best_k[1],
                  "lasso_nonzero": int((lasso.coef_ != 0).sum()), "n_features": len(feat_cols)}
        coefs = pd.DataFrame({"ridge": ridge.coef_, "lasso": lasso.coef_, "ols": ols.coef_}, index=feat_cols)
        coefs.round(4).to_csv(TAB_DIR / "prediction_coefficients_h24.csv")
        main = dict(idx=idx_te, obs=abs_te, preds=preds, coefs=coefs)
    print(h, {m: round(rmse(abs_te, p), 3) for m, p in preds.items()}, best_a_r, best_a_l, best_k, flush=True)

res = pd.DataFrame(rows)
res.to_csv(TAB_DIR / "prediction_test_rmse.csv", index=False)
piv = res.pivot(index="horizon_h", columns="method", values="test_rmse")
base = piv[["persistence", "climatology", "anomaly_persistence"]].min(axis=1)
gain = pd.DataFrame({m: 100 * (1 - piv[m] / piv["anomaly_persistence"]) for m in ["ols", "ridge", "lasso", "knn"]})
gain.round(2).to_csv(TAB_DIR / "prediction_gain_vs_anomaly_persistence.csv")
print(piv.round(3)); print(gain.round(2))
extras["best_baseline_rmse_h24"] = float(base[H_MAIN])
save_json(extras, "step5_prediction_summary.json")
save_json({str(h): v for h, v in tuning.items()}, "step5_tuning.json")
print(json.dumps(extras, indent=1, default=float))

# ---- figures ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.7))
sty = {"persistence": ("#7f7f7f", "--"), "climatology": ("#bcbd22", "--"), "anomaly_persistence": ("#8c564b", "--"),
       "ridge": ("#1f77b4", "-"), "lasso": ("#2ca02c", "-"), "knn": ("#d62728", "-")}
for m, (c, ls) in sty.items():
    axs[0].plot(piv.index, piv[m], color=c, ls=ls, marker="o", ms=3, label=m)
axs[0].set_xscale("log"); axs[0].set_xticks(HORIZONS); axs[0].set_xticklabels(HORIZONS)
axs[0].set_xlabel("Forecast horizon (h)"); axs[0].set_ylabel("Test RMSE 2024 (°C)"); axs[0].legend(fontsize=7)
axs[0].set_title("Forecast error vs horizon")
for m in ["ridge", "lasso", "knn"]:
    axs[1].plot(gain.index, gain[m], color=sty[m][0], marker="o", ms=3, label=m)
axs[1].axhline(0, color="grey", lw=0.8); axs[1].axhline(5, color="grey", ls=":", lw=0.8)
axs[1].set_xscale("log"); axs[1].set_xticks(HORIZONS); axs[1].set_xticklabels(HORIZONS)
axs[1].set_ylim(-15, 15)
axs[1].annotate(f"KNN at 1 h: {gain.loc[1, 'knn']:.0f}% (off scale)", xy=(1, -14.5), xytext=(1.3, -12), fontsize=8, color="#d62728")
axs[1].set_xlabel("Forecast horizon (h)"); axs[1].set_ylabel("RMSE gain over anomaly persistence (%)")
axs[1].set_title("Relative skill"); axs[1].legend(fontsize=8)
fig.savefig(FIG_DIR / "fig_pred_rmse_vs_horizon.png"); plt.close(fig)

# tuning curves at 24 h
t24 = tuning[H_MAIN]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
axs[0].semilogx(list(t24["ridge"].keys()), list(t24["ridge"].values()), "o-", color="#1f77b4"); axs[0].set_title("Ridge: validation RMSE"); axs[0].set_xlabel("alpha")
axs[1].semilogx(list(t24["lasso"].keys()), list(t24["lasso"].values()), "o-", color="#2ca02c"); axs[1].set_title("Lasso: validation RMSE"); axs[1].set_xlabel("alpha")
for w, c in [("uniform", "#d62728"), ("distance", "#ff7f0e")]:
    axs[2].semilogx(KS, [t24["knn"][f"{k}|{w}"] for k in KS], "o-", color=c, label=w)
axs[2].set_title("KNN: validation RMSE"); axs[2].set_xlabel("k"); axs[2].legend(fontsize=8)
for a in axs: a.set_ylabel("RMSE (°C)")
fig.savefig(FIG_DIR / "fig_pred_tuning_h24.png"); plt.close(fig)

# diagnostics at 24 h
best_m = "ridge" if piv.loc[H_MAIN, "ridge"] <= piv.loc[H_MAIN, "knn"] else "knn"
p, o, idx = main["preds"][best_m], main["obs"], main["idx"]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.3))
axs[0].scatter(o, p, s=2, alpha=0.3, color="#1f4e79"); lim = [o.min(), o.max()]
axs[0].plot(lim, lim, color="#c0504d"); axs[0].set_xlabel("Observed (°C)"); axs[0].set_ylabel("Predicted (°C)")
axs[0].set_title(f"{best_m}, 24 h ahead, 2024")
axs[1].hist(o - p, bins=60, color="#4f81bd"); axs[1].set_title("Residuals (°C)")
mon = pd.Series((o - p) ** 2, index=idx).groupby(idx.month).mean() ** 0.5
mon.round(3).to_csv(TAB_DIR / "prediction_rmse_by_month_h24.csv", header=["rmse"])
axs[2].bar(mon.index, mon.values, color="#4f81bd"); axs[2].set_xlabel("Month"); axs[2].set_ylabel("RMSE (°C)"); axs[2].set_title("Error by month")
fig.savefig(FIG_DIR / "fig_pred_diagnostics_h24.png"); plt.close(fig)

cf = main["coefs"][["ridge", "lasso"]]
cf = cf.reindex(cf.abs().max(axis=1).sort_values().index).tail(14)
fig, ax = plt.subplots(figsize=(6.2, 4))
cf.plot.barh(ax=ax, width=0.8, color=["#1f77b4", "#2ca02c"]); ax.set_xlabel("Coefficient (standardised features)")
ax.set_title("Largest coefficients, 24 h model"); ax.legend(fontsize=8)
fig.savefig(FIG_DIR / "fig_pred_coefficients.png"); plt.close(fig)
