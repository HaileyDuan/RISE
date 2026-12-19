"""
Correlation + clustering (Ward hierarchical, UMAP, pie chart) on the BDSP
partial-export workbook (deviance_results_partial_with_figure_marks.xlsx),
mirroring the same four-figure methodology as correlation_matrix.py /
hierarchical_dendrogram.py / umap_addone_clustering.py / cluster_pie_chart.py
in this project, but applied to this dataset's own feature set: the 20
full-model add-one predictors for the apnea_hypopnea (combined) outcome --
the outcome analogous to the local h5 pipeline's single respiratory-event
target. RxSupine_add and the two all-null Hist_plm_*_add columns are
excluded (RxSupine_add has much lower coverage -- most subjects spend the
whole night in one position bucket, same "nothing for a dummy to contrast
against" case feat_position already drops for the local pipeline; PLM
history never fit for anyone in this outcome, entirely NaN).

Complete-case subjects only (all 20 predictors present): n=248 of the
partial export's 387 sessions with any model output at all.

Writes: bdsp_correlation_matrix.png, bdsp_hierarchical_dendrogram.png,
bdsp_umap_clusters.png, bdsp_cluster_pie_chart.png, plus prints the stats
needed for the artifact's stat panels.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
import umap

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
XLSX_PATH = f"{PROJECT_DIR}/deviance_results_partial_with_figure_marks.xlsx"

df = pd.read_excel(XLSX_PATH, sheet_name="deviance_results2")

PREFIX = ("apnea_hypopnea|stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+"
          "history_apnea+history_arousal+history_plm+history_spindle(RxSupine)_")
LABELS = {
    "N1_add": "N1", "N2_add": "N2", "N3_add": "N3", "R_add": "R",
    "Supine_add": "Supine", "TimeOfDayRadian_add": "Time of night",
    "SleepDepth_add": "Sleep depth (CAISR P(N3))", "HeartRate_add": "Heart rate", "HRV_SDNN_add": "HRV (SDNN)",
    "SpO2_add": "SpO2",
    "Hist_obstructive_apnea_short_add": "Obst. apnea hist. (short)",
    "Hist_obstructive_apnea_long_add":  "Obst. apnea hist. (long)",
    "Hist_central_apnea_short_add":     "Central apnea hist. (short)",
    "Hist_central_apnea_long_add":      "Central apnea hist. (long)",
    "Hist_hypopnea_short_add":          "Hypopnea hist. (short)",
    "Hist_hypopnea_long_add":           "Hypopnea hist. (long)",
    "Hist_arousal_short_add":           "Arousal hist. (short)",
    "Hist_arousal_long_add":            "Arousal hist. (long)",
    "Hist_spindle_short_add":           "Spindle hist. (short)",
    "Hist_spindle_long_add":            "Spindle hist. (long)",
}
cols = [PREFIX + k for k in LABELS]
X_full = df[cols].copy()
X_full.columns = list(LABELS.values())
X = X_full.dropna()
n = len(X)
print(f"{n} complete-case subjects, {X.shape[1]} full-model add-one predictors (apnea_hypopnea outcome)")

subject_ids = df.loc[X.index, "BDSPPatientID"].astype(str).values

# ---------------------------------------------------------------- correlation
CLINICAL = ["AHI", "OAI", "CAI", "HypI", "ArI", "TotalSleepTimeInHours", "SleepEfficiency"]
corr_df = pd.concat([X, df.loc[X.index, CLINICAL]], axis=1)
corr = corr_df.corr(method="spearman")

# hierarchical-reorder the correlation matrix so correlated blocks sit adjacent
corr_link = linkage(pdist(corr.values, metric="euclidean"), method="average")
corr_order = dendrogram(corr_link, no_plot=True)["leaves"]
corr_reordered = corr.iloc[corr_order, corr_order]

fig, ax = plt.subplots(figsize=(9.5, 9.5))
im = ax.imshow(corr_reordered.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_reordered))); ax.set_xticklabels(corr_reordered.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr_reordered))); ax.set_yticklabels(corr_reordered.columns, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman r")
ax.set_title(f"BDSP apnea/hypopnea full-model predictors + clinical metrics (n={n})", fontsize=10)
fig.tight_layout()
fig.savefig(f"{PROJECT_DIR}/bdsp_correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.close(fig)

pairs = []
cvals = corr.values
names = corr.columns.tolist()
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        pairs.append((names[i], names[j], cvals[i, j]))
pairs.sort(key=lambda t: -abs(t[2]))
print("\nTop 10 |correlation| pairs:")
for a, b, r in pairs[:10]:
    print(f"  {r:+.2f}  {a} <-> {b}")

# ---------------------------------------------------------------- hierarchical (Ward)
Z = linkage(X.values, method="ward")
best_cut, best_width = None, -1
for lo in np.arange(Z[:, 2].min(), Z[:, 2].max(), (Z[:, 2].max() - Z[:, 2].min()) / 200):
    labels = fcluster(Z, t=lo, criterion="distance")
    k = len(set(labels))
    if k == 2:
        width = 0
        hi = lo
        while True:
            hi2 = hi + (Z[:, 2].max() - Z[:, 2].min()) / 400
            if hi2 > Z[:, 2].max() or len(set(fcluster(Z, t=hi2, criterion="distance"))) != 2:
                break
            hi = hi2
        width = hi - lo
        if width > best_width:
            best_width, best_cut = width, (lo + hi) / 2

cutoff = round(best_cut, -1) if best_cut else float(np.median(Z[:, 2]))
cluster_labels = fcluster(Z, t=cutoff, criterion="distance")
sizes = pd.Series(cluster_labels).value_counts().sort_index()
print(f"\nWard cutoff {cutoff:.0f}: {len(sizes)} clusters -> sizes {dict(sizes)}")

fig, ax = plt.subplots(figsize=(11, 4.5))
dendrogram(Z, ax=ax, truncate_mode="lastp", p=40, color_threshold=cutoff, no_labels=True)
ax.axhline(cutoff, color="#898781", linestyle="--", linewidth=1)
ax.set_title(f"Ward hierarchical clustering, BDSP apnea/hypopnea add-one profile (n={n}), cutoff={cutoff:.0f}", fontsize=10)
ax.set_ylabel("Ward distance")
fig.tight_layout()
fig.savefig(f"{PROJECT_DIR}/bdsp_hierarchical_dendrogram.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- UMAP (colored by Ward cluster)
reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=42)
emb = reducer.fit_transform(X.values)

palette = ["#2a78d6", "#eb6834", "#3f8a5b", "#b6791f", "#7a6ba8", "#c3c2b7"]
fig, ax = plt.subplots(figsize=(7, 6))
for i, cl in enumerate(sorted(set(cluster_labels))):
    mask = cluster_labels == cl
    ax.scatter(emb[mask, 0], emb[mask, 1], s=14, alpha=0.75, color=palette[i % len(palette)],
               label=f"Cluster {cl} (n={mask.sum()})")
ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
ax.set_title(f"UMAP embedding, colored by Ward cluster (n={n})", fontsize=10)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(f"{PROJECT_DIR}/bdsp_umap_clusters.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- pie chart
fig, ax = plt.subplots(figsize=(5.5, 5.5))
colors = [palette[i % len(palette)] for i in range(len(sizes))]
wedges, _ = ax.pie(sizes.values, colors=colors, startangle=90,
                    wedgeprops={"edgecolor": "white", "linewidth": 1.5})
for w, (cl, cnt) in zip(wedges, sizes.items()):
    ang = (w.theta1 + w.theta2) / 2
    x, y = 0.72 * np.cos(np.radians(ang)), 0.72 * np.sin(np.radians(ang))
    ax.text(x, y, f"Cluster {cl}\n{cnt} ({cnt/n*100:.0f}%)", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
ax.set_title(f"Cluster share of cohort (n={n})", fontsize=10)
fig.tight_layout()
fig.savefig(f"{PROJECT_DIR}/bdsp_cluster_pie_chart.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# cluster mean profile (top distinguishing features)
prof = X.groupby(cluster_labels).mean()
print("\nCluster mean add-one profile (top 3 features per cluster):")
for cl in prof.index:
    top3 = prof.loc[cl].sort_values(ascending=False).head(3)
    print(f"  Cluster {cl}: " + ", ".join(f"{k}={v:.1f}" for k, v in top3.items()))

print("\nDone.")
