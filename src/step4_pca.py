"""Step 4 - PCA of the 8 standardised weather variables, via covariance eigen-decomposition and via SVD.
Run on (a) raw values and (b) anomalies (harmonic seasonal/diurnal cycle removed)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import *

setup()
df = load_data()
n = len(df)


def pca(Z):
    """Z: standardised (n x p) matrix. Returns eigenvalues, eigenvectors, scores, and checks."""
    C = np.cov(Z, rowvar=False)                       # p x p covariance (= correlation, since standardised)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]; w, V = w[order], V[:, order]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)   # same result through SVD
    sv_eig = S ** 2 / (len(Z) - 1)
    # fix signs so that the largest-|loading| of every component is positive
    for j in range(V.shape[1]):
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] *= -1
    check = {"max_abs_diff_eigenvalues_vs_svd": float(np.max(np.abs(w - sv_eig))),
             "orthonormal_check": float(np.max(np.abs(V.T @ V - np.eye(V.shape[1]))))}
    return w, V, Z @ V, check


def standardise(M):
    return (M - M.mean(0)) / M.std(0, ddof=1)

# (a) raw data
Z_raw = standardise(df[VARS].values)
w, V, scores, chk = pca(Z_raw)
ratio = w / w.sum()
tab = pd.DataFrame({"eigenvalue": w, "explained_pct": 100 * ratio, "cumulative_pct": 100 * np.cumsum(ratio)},
                   index=[f"PC{i+1}" for i in range(len(w))])
tab.round(3).to_csv(TAB_DIR / "pca_explained_variance_raw.csv")
load = pd.DataFrame(V[:, :4], index=[SHORT[v] for v in VARS], columns=[f"PC{i+1}" for i in range(4)])
load.round(3).to_csv(TAB_DIR / "pca_loadings_raw.csv")
print(tab.round(2)); print(load.round(2)); print(chk)

# (b) anomalies: remove harmonic climatology of every variable (fit on training years)
anom = pd.DataFrame(index=df.index)
for v in VARS:
    anom[v] = df[v] - HarmonicModel().fit(df[v][:TRAIN_END]).predict(df.index)
Z_an = standardise(anom.values)
wa, Va, sa, chka = pca(Z_an)
ratio_a = wa / wa.sum()
tab_a = pd.DataFrame({"eigenvalue": wa, "explained_pct": 100 * ratio_a, "cumulative_pct": 100 * np.cumsum(ratio_a)},
                     index=[f"PC{i+1}" for i in range(len(wa))])
tab_a.round(3).to_csv(TAB_DIR / "pca_explained_variance_anomaly.csv")
load_a = pd.DataFrame(Va[:, :4], index=[SHORT[v] for v in VARS], columns=[f"PC{i+1}" for i in range(4)])
load_a.round(3).to_csv(TAB_DIR / "pca_loadings_anomaly.csv")
print(tab_a.round(2)); print(load_a.round(2))

# stability: loadings fitted on 2015-2022 vs 2023-2024 (cosine similarity of PC1..PC3)
tr = df.index <= pd.Timestamp(TRAIN_END)
_, V1, _, _ = pca(standardise(df[VARS].values[tr])); _, V2, _, _ = pca(standardise(df[VARS].values[~tr]))
stab = [float(abs(V1[:, j] @ V2[:, j])) for j in range(4)]

# Kaiser criterion and reconstruction error
kaiser = int((w > 1).sum())
rec_err = {}
for k in (1, 2, 3, 4, 5):
    Zk = (Z_raw @ V[:, :k]) @ V[:, :k].T
    rec_err[k] = float(np.sqrt(np.mean((Z_raw - Zk) ** 2)))
summary = {"raw_cum_pct_pc1": float(tab.cumulative_pct.iloc[0]), "raw_cum_pct_pc2": float(tab.cumulative_pct.iloc[1]),
           "raw_cum_pct_pc3": float(tab.cumulative_pct.iloc[2]), "raw_cum_pct_pc4": float(tab.cumulative_pct.iloc[3]),
           "anomaly_cum_pct_pc3": float(tab_a.cumulative_pct.iloc[2]),
           "kaiser_components_raw": kaiser, "kaiser_components_anomaly": int((wa > 1).sum()),
           "loading_stability_cosine_pc1_to_pc4": stab, "reconstruction_rmse_std_units": rec_err,
           "svd_vs_eig_raw": chk, "svd_vs_eig_anomaly": chka}
save_json(summary, "step4_pca_summary.json"); print(summary)

# ---- figures ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, t, ttl in [(axs[0], tab, "Raw data"), (axs[1], tab_a, "Anomalies")]:
    ax.bar(range(1, 9), t.explained_pct, color="#4f81bd")
    ax.plot(range(1, 9), t.cumulative_pct, "o-", color="#c0504d")
    ax.axhline(70, ls=":", color="grey"); ax.set_xlabel("Component"); ax.set_ylabel("% of variance")
    ax.set_title(f"Scree plot: {ttl}"); ax.set_ylim(0, 105)
import seaborn as sns
sns.heatmap(load_a if False else load, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axs[2], cbar=False, annot_kws={"size": 7})
axs[2].set_title("Loadings (raw data)"); axs[2].grid(False)
fig.savefig(FIG_DIR / "fig_pca_scree_loadings.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9.5, 4))
rng = np.random.default_rng(SEED); idx = rng.choice(n, 6000, replace=False)
season = df.index.month.map(lambda m: {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2}.get(m, 3))
names = ["DJF", "MAM", "JJA", "SON"]; cols = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
for s in range(4):
    j = idx[np.asarray(season)[idx] == s]
    axs[0].scatter(scores[j, 0], scores[j, 1], s=4, alpha=0.5, c=cols[s], label=names[s])
for i, v in enumerate(VARS):
    axs[0].arrow(0, 0, V[i, 0] * 4, V[i, 1] * 4, color="black", head_width=0.1)
    axs[0].text(V[i, 0] * 4.3, V[i, 1] * 4.3, SHORT[v], fontsize=8)
axs[0].set_xlabel(f"PC1 ({ratio[0]*100:.1f}%)"); axs[0].set_ylabel(f"PC2 ({ratio[1]*100:.1f}%)")
axs[0].set_title("Biplot (raw data, coloured by season)"); axs[0].legend(markerscale=3, fontsize=8)
hour = df.index.hour
for h, c in [(0, "#1f4e79"), (12, "#e69f00")]:
    j = rng.choice(np.flatnonzero(hour == h), 2500, replace=False)
    axs[1].scatter(sa[j, 0], sa[j, 1], s=4, alpha=0.5, c=c, label=f"{h:02d} UTC")
for i, v in enumerate(VARS):
    axs[1].arrow(0, 0, Va[i, 0] * 4, Va[i, 1] * 4, color="black", head_width=0.1)
    axs[1].text(Va[i, 0] * 4.3, Va[i, 1] * 4.3, SHORT[v], fontsize=8)
axs[1].set_xlabel(f"PC1 ({ratio_a[0]*100:.1f}%)"); axs[1].set_ylabel(f"PC2 ({ratio_a[1]*100:.1f}%)")
axs[1].set_title("Biplot of anomalies"); axs[1].legend(markerscale=3, fontsize=8)
fig.savefig(FIG_DIR / "fig_pca_biplot.png"); plt.close(fig)
