"""
umap_supervised_meanshift_pca.py
==================================
Supervised UMAP visualization, replacing clustering_analysis.py's unsupervised
plot4_umap(). Two changes from the original:

1. Cluster labels come from MeanShift on PCA-reduced features (not Ward on
   the raw winsorized/scaled matrix). Same PCA (90% variance) + MeanShift
   (estimate_bandwidth, quantile=0.2, bin_seeding=True) config used in
   alt_clustering_methods.py.
2. UMAP is run in *supervised* mode -- passing the MeanShift labels as `y` to
   UMAP.fit_transform(), which uses label information to shape the embedding
   (pulling same-label points together) rather than an unsupervised embedding
   that ignores cluster identity entirely.

Embedding is computed on the same PCA-reduced feature space MeanShift
actually clustered on (Xs_pca), not the original Xs -- so what you see
spatially is consistent with what MeanShift saw when it assigned labels.

Does not touch clustering_analysis.py's own plot4_umap() or its outputs
(outputs/plot4_umap/<type>.png, Ward-based) -- this writes to a separate
directory so both are available side by side.

Usage: python3 umap_supervised_meanshift_pca.py
Writes: outputs/plot4_umap_supervised_meanshift_pca/<type>.png
        outputs/cluster_assignments_meanshift_pca/<type>.csv
"""
import sys
sys.path.insert(0, "/Users/haileyduan/Documents/datarunningforproject")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MeanShift, estimate_bandwidth

import clustering_analysis as ca

PCA_VARIANCE = 0.90
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.1

# Matches the swatch palette already used for Figures 4/5's cluster stat-panels
# in the "Deviance analysis — BDSP figures" artifact, so old and new cluster
# figures on that page read as one consistent color system.
BDSP_PALETTE = ["#2a78d6", "#eb6834", "#3f8a5b", "#b6791f", "#7a6ba8", "#c3c2b7", "#c9467a"]

# Same predictor display names as Figures 3/4/5 in the BDSP artifact -- top_drivers()
# returns raw column names (e.g. "Hist_central_apnea_long"); this maps them to the
# names already used everywhere else on that page (e.g. "Central apnea hist. (long)")
# so a cluster's legend label reads consistently with the rest of the document.
PRETTY_NAME = {
    "N1": "N1", "N2": "N2", "N3": "N3", "R": "R",
    "Supine": "Supine", "RxSupine": "REM × supine",
    "TimeOfDayRadian": "Time of night", "SleepDepth": "Sleep depth (CAISR P(N3))",
    "HeartRate": "Heart rate", "HRV_SDNN": "HRV (SDNN)", "SpO2": "SpO2",
    "Hist_obstructive_apnea_short": "Obst. apnea hist. (short)",
    "Hist_obstructive_apnea_long": "Obst. apnea hist. (long)",
    "Hist_central_apnea_short": "Central apnea hist. (short)",
    "Hist_central_apnea_long": "Central apnea hist. (long)",
    "Hist_hypopnea_short": "Hypopnea hist. (short)",
    "Hist_hypopnea_long": "Hypopnea hist. (long)",
    "Hist_arousal_short": "Arousal hist. (short)",
    "Hist_arousal_long": "Arousal hist. (long)",
    "Hist_spindle_short": "Spindle hist. (short)",
    "Hist_spindle_long": "Spindle hist. (long)",
}

OUTCOME_TITLE = {"apnea_hypopnea": "Apnea/hypopnea", "apnea": "Apnea", "hypopnea": "Hypopnea",
                 "obstructive_apnea": "Obstructive apnea", "central_apnea": "Central apnea"}

df = pd.read_csv(ca.CSV_PATH)

import umap  # slow to import; do it once up front

for t in ca.APNEA_TYPES:
    print("=" * 100)
    print(f"APNEA TYPE: {t}")
    print("=" * 100)

    X, keep_ids, rep = ca.clean_matrix(df, t)
    Xw = ca.winsorize(X.to_numpy(), *ca.WINSOR_PCT)
    Xs = RobustScaler().fit_transform(Xw)
    n = Xs.shape[0]

    pca = PCA(n_components=PCA_VARIANCE, random_state=ca.RANDOM_STATE)
    Xs_pca = pca.fit_transform(Xs)
    print(f"  PCA: {Xs_pca.shape[1]} components retain {pca.explained_variance_ratio_.sum():.1%} of variance")

    bandwidth = estimate_bandwidth(Xs_pca, quantile=0.2, n_samples=min(1000, n),
                                    random_state=ca.RANDOM_STATE)
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    labels = ms.fit_predict(Xs_pca)
    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    print(f"  MeanShift: k={len(uniq)}, sizes={counts[order].tolist()}")

    # cluster assignments
    adir = ca._ensure("cluster_assignments_meanshift_pca")
    pd.DataFrame({"BDSPPatientID": X.index, "cluster": labels}).to_csv(
        f"{adir}/{t}.csv", index=False
    )

    # per-cluster label = top-1 add-one driver (same convention as the BDSP artifact's
    # old Ward stat-panels), except the single largest cluster -- which is just the
    # population-typical majority, not a distinct profile -- labeled "Mixed / low-signal"
    largest_cluster_id = int(uniq[order][0])
    driver_labels = {}
    for c in uniq[order]:
        c = int(c)
        n_c = int((labels == c).sum())
        if c == largest_cluster_id:
            driver_labels[c] = "Mixed / low-signal"
        elif n_c >= 2:
            raw = ca.top_drivers(X, labels, c, n=1)[0]
            driver_labels[c] = PRETTY_NAME.get(raw, raw)
        else:
            driver_labels[c] = "singleton"
    pd.DataFrame({"cluster": list(driver_labels.keys()), "label": list(driver_labels.values())}) \
        .to_csv(f"{adir}/{t}_labels.csv", index=False)
    print(f"  driver labels: {driver_labels}")

    # supervised UMAP: labels guide the embedding
    emb = umap.UMAP(random_state=ca.RANDOM_STATE, n_neighbors=UMAP_N_NEIGHBORS,
                     min_dist=UMAP_MIN_DIST).fit_transform(Xs_pca, y=labels)

    # Top 6 clusters by size get the BDSP palette (same order/colors as Figures 4/5's
    # cluster swatches); anything beyond that shares one muted "other" tone so it
    # never gets mistaken for a real cluster of its own.
    RESIDUAL_COLOR = "#9a978c"
    colors, is_residual = {}, {}
    for i, lab in enumerate(uniq[order]):
        lab = int(lab)
        if i < len(BDSP_PALETTE):
            colors[lab] = BDSP_PALETTE[i]
            is_residual[lab] = False
        else:
            colors[lab] = RESIDUAL_COLOR
            is_residual[lab] = True

    fig, ax = plt.subplots(figsize=(7, 6))
    residual_n = 0
    legend_rows = []   # exactly what the legend shows, for the artifact's side panel
    for c in uniq[order]:
        c = int(c)
        m = labels == c
        if is_residual[c]:
            residual_n += int(m.sum())
            ax.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.6, color=colors[c])
        else:
            ax.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.7,
                       color=colors[c], label=f"{driver_labels[c]} (n={m.sum()})")
            legend_rows.append((driver_labels[c], int(m.sum()), colors[c]))
    if residual_n:
        ax.scatter([], [], s=10, alpha=0.6, color=RESIDUAL_COLOR,
                   label=f"{len(uniq) - len(BDSP_PALETTE)} smaller clusters (n={residual_n})")
        legend_rows.append((f"{len(uniq) - len(BDSP_PALETTE)} smaller clusters", residual_n, RESIDUAL_COLOR))
    pd.DataFrame(legend_rows, columns=["label", "n", "color"]).to_csv(f"{adir}/{t}_legend.csv", index=False)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"{OUTCOME_TITLE.get(t, t)}: supervised UMAP (labels = MeanShift on PCA-reduced features)", fontsize=10)
    ax.legend(frameon=False, fontsize=7, ncol=2 if len(uniq) > 6 else 1)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out_dir = ca._ensure("plot4_umap_supervised_meanshift_pca")
    out = f"{out_dir}/{t}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"  wrote {out}")

print("\nDone.")
