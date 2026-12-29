"""Step 6 - are rain events a Poisson process?  (Poisson counts / exponential inter-arrival times)

Wet hour  : precipitation >= 0.1 mm.  Rain event = onset of a wet spell (wet hour after a dry hour).
Under a homogeneous Poisson process the daily counts are Poisson(lambda) (variance = mean) and the
times between events are Exponential(lambda) (CV = 1, memoryless).
"""
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from common import *

setup()
rng = np.random.default_rng(SEED)
df = load_data()
wet = (df.precipitation >= 0.1).values
onset = wet & ~np.r_[False, wet[:-1]]
t_on = np.flatnonzero(onset).astype(float)               # event times in hours since start
gaps = np.diff(t_on)                                     # inter-event times (hours)
dry = []                                                 # lengths of dry spells
run = 0
for w in wet:
    if not w: run += 1
    else:
        if run > 0: dry.append(run)
        run = 0
dry = np.array(dry)
wet_len = np.array([len(list(g)) for k, g in itertools.groupby(wet) if k])

out = {"n_events": int(onset.sum()), "events_per_day": float(onset.sum() / (len(df) / 24)),
       "mean_gap_h": float(gaps.mean()), "median_gap_h": float(np.median(gaps)), "cv_gap": float(gaps.std(ddof=1) / gaps.mean()),
       "mean_wet_spell_h": float(wet_len.mean()), "mean_dry_spell_h": float(dry.mean()), "max_dry_spell_h": int(dry.max())}

# ---- (a) counts per day: index of dispersion ---------------------------------------------
daily = pd.Series(onset.astype(int), index=df.index).resample("D").sum()
m, v = daily.mean(), daily.var(ddof=1)
D = v / m; n = len(daily)
chi2 = (n - 1) * D
out.update({"daily_mean": float(m), "daily_var": float(v), "dispersion_index": float(D),
            "dispersion_chi2": float(chi2), "dispersion_p_greater": float(stats.chi2.sf(chi2, n - 1))})
# conditioning on month removes the seasonal change of the rate
bymon = daily.groupby(daily.index.month).agg(["mean", "var"])
bymon["D"] = bymon["var"] / bymon["mean"]
bymon.round(3).to_csv(TAB_DIR / "poisson_daily_counts_by_month.csv")
out["dispersion_index_by_month_min"] = float(bymon.D.min()); out["dispersion_index_by_month_max"] = float(bymon.D.max())
dof = n - 12
out["pooled_within_month_dispersion"] = float(sum(((g - g.mean()) ** 2).sum() / g.mean() for _, g in daily.groupby(daily.index.month)) / dof)
# observed vs Poisson frequencies of daily counts
kmax = 8
obs = np.array([(daily == k).sum() for k in range(kmax)] + [(daily >= kmax).sum()]) / n
pm = stats.poisson.pmf(np.arange(kmax), m); pm = np.r_[pm, 1 - pm.sum()]
out["share_days_no_event_obs"], out["share_days_no_event_poisson"] = float(obs[0]), float(pm[0])

# ---- (b) inter-event times vs exponential -------------------------------------------------
gj = gaps + rng.uniform(-0.5, 0.5, len(gaps))            # undo the 1-hour rounding
gj = gj[gj > 0]
lam = 1 / gj.mean()
ks_exp = stats.kstest(gj, "expon", args=(0, 1 / lam))
wb = stats.weibull_min.fit(gj, floc=0); gm = stats.gamma.fit(gj, floc=0); ln = stats.lognorm.fit(gj, floc=0)
ll = {"exponential": stats.expon.logpdf(gj, 0, 1 / lam).sum(),
      "weibull": stats.weibull_min.logpdf(gj, *wb).sum(), "gamma": stats.gamma.logpdf(gj, *gm).sum(),
      "lognormal": stats.lognorm.logpdf(gj, *ln).sum()}
npar = {"exponential": 1, "weibull": 2, "gamma": 2, "lognormal": 2}
aic = {k: float(2 * npar[k] - 2 * ll[k]) for k in ll}
ks_wb = stats.kstest(gj, "weibull_min", args=wb)
out.update({"lambda_per_hour": float(lam), "ks_exp_stat": float(ks_exp.statistic), "ks_exp_p": float(ks_exp.pvalue),
            "weibull_shape": float(wb[0]), "weibull_scale_h": float(wb[2]), "gamma_shape": float(gm[0]), "aic": aic,
            "ks_weibull_stat": float(ks_wb.statistic), "ks_weibull_p": float(ks_wb.pvalue)})
# memorylessness: P(T > s + t | T > s) vs P(T > t)
mem = {}
for s, t in [(12, 12), (24, 24), (48, 24)]:
    mem[f"s{s}_t{t}"] = {"P(T>t)": float((gj > t).mean()), "P(T>s+t|T>s)": float((gj > s + t).sum() / max((gj > s).sum(), 1))}
out["memoryless"] = mem

# seasonal rate (events per day) -- JJA vs DJF and homogeneity test on 12 monthly rates
season_rate = daily.groupby(daily.index.month).mean()
out["rate_month_min"], out["rate_month_max"] = float(season_rate.min()), float(season_rate.max())
out["rate_month_min_name"], out["rate_month_max_name"] = int(season_rate.idxmin()), int(season_rate.idxmax())
# restrict to one month: July only -- exponential fit of its inter-event times
jul = daily[daily.index.month == 7]
t_july = t_on[pd.DatetimeIndex(df.index[t_on.astype(int)]).month == 7]
g_july = np.diff(t_july); g_july = g_july[g_july < 24 * 10]          # drop jumps between different Julys
gjj = g_july + rng.uniform(-0.5, 0.5, len(g_july)); gjj = gjj[gjj > 0]
out["july_cv_gap"] = float(gjj.std(ddof=1) / gjj.mean()); out["july_ks_exp_p"] = float(stats.kstest(gjj, "expon", args=(0, gjj.mean())).pvalue)
out["july_weibull_shape"] = float(stats.weibull_min.fit(gjj, floc=0)[0])
save_json(out, "step6_poisson_summary.json"); print(json.dumps(out, indent=1, default=float))

# ---- figures ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
ax = axs[0]
x = np.arange(kmax + 1); w = 0.4
ax.bar(x - w / 2, obs, w, label="observed", color="#1f4e79"); ax.bar(x + w / 2, pm, w, label=f"Poisson(λ={m:.2f})", color="#e69f00")
ax.set_xticks(x); ax.set_xticklabels([str(i) for i in range(kmax)] + [f"≥{kmax}"]); ax.set_xlabel("rain events per day")
ax.set_ylabel("share of days"); ax.set_title(f"Daily counts, dispersion index = {D:.2f}"); ax.legend(fontsize=8)
ax = axs[1]
bins = np.arange(0, 120, 4)
ax.hist(gj, bins=bins, density=True, color="#4f81bd", alpha=0.8, label="observed")
xx = np.linspace(0.5, 118, 400)
ax.plot(xx, stats.expon.pdf(xx, 0, 1 / lam), color="#c0504d", lw=2, label=f"exponential (CV=1)")
ax.plot(xx, stats.weibull_min.pdf(xx, *wb), color="#2ca02c", lw=2, label=f"Weibull (shape={wb[0]:.2f})")
ax.set_xlabel("time between rain events (h)"); ax.set_ylabel("density"); ax.set_title("Inter-event times"); ax.legend(fontsize=8)
ax = axs[2]
q = np.linspace(0.01, 0.99, 99)
ax.plot(stats.expon.ppf(q, 0, 1 / lam), np.quantile(gj, q), "o", ms=3, color="#1f4e79")
lim = [0, max(np.quantile(gj, 0.99), stats.expon.ppf(0.99, 0, 1 / lam))]; ax.plot(lim, lim, color="#c0504d")
ax.set_xlabel("exponential quantiles (h)"); ax.set_ylabel("observed quantiles (h)"); ax.set_title("Q-Q plot against exponential")
fig.savefig(FIG_DIR / "fig_poisson_overview.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.bar(season_rate.index, season_rate.values, color="#4f81bd"); ax.set_xlabel("Month"); ax.set_ylabel("rain events per day")
ax.set_title("Seasonal change of the event rate λ"); ax.set_xticks(range(1, 13))
fig.savefig(FIG_DIR / "fig_poisson_seasonal_rate.png"); plt.close(fig)
