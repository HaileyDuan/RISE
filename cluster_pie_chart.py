"""
Pie chart of cluster size percentages, from the Ward clusters computed by
hierarchical_dendrogram.py and propagated through umap_addone_clustering.py
(cluster ids remapped there so the dendrogram's outlier group reads as -1,
same convention this chart already used for HDBSCAN noise).

Reads umap_addone_clusters.csv (one row per subject: subject, umap_x,
umap_y, cluster, full_model_dev_exp, AHI) rather than recomputing the
clustering, so this stays a quick, independent view of "how big is each
cluster" without re-running UMAP/Ward. Run umap_addone_clustering.py first
so this file reflects the current Ward clustering, not a stale one.
"""
import pandas as pd
import matplotlib.pyplot as plt

CLUSTERS_PATH = "/Users/haileyduan/Documents/Project Folder/umap_addone_clusters.csv"
OUT_DIR = "/Users/haileyduan/Documents/Project Folder"

# Same descriptive names as umap_addone_clustering.py's legend, derived
# directly from each cluster's raw (unstandardized) mean add-one profile
# (kept in sync by hand -- re-derive both if you rerun with different data,
# since cluster numbering isn't stable across runs).
CLUSTER_NAMES = {
    -1: "time-of-night driven (unusual event timing)",
    0: "apnea/arousal driven (lighter limb/arousal history)",
    1: "apnea/arousal/limb history driven (pronounced)",
}

df = pd.read_csv(CLUSTERS_PATH)

counts = df["cluster"].value_counts().sort_index()
labels = [CLUSTER_NAMES.get(c, f"cluster {c}") for c in counts.index]
sizes = counts.values
total = sizes.sum()

# Same color convention as umap_addone_clustering.py's scatter plot: noise
# in light gray, clusters 0..n indexed directly into tab20 (not tab10 --
# with 11 real clusters, tab10's 10 colors would wrap and give cluster 10
# the exact same color as cluster 0), so the two figures read as one system
# rather than picking colors independently.
palette = plt.cm.tab20(range(20))
colors = ["lightgray" if c == -1 else palette[c % 20] for c in counts.index]

import numpy as np

# Slices above this share get their percentage/count drawn inside the
# wedge as usual; small slices next to each other would just overlap
# there, so those get pulled out to a leader-line callout instead (see
# below) rather than fighting for the same cramped space.
INSIDE_LABEL_THRESHOLD_PCT = 8.0

fig, ax = plt.subplots(figsize=(11.5, 6.5))
pcts = sizes / total * 100
wedges, _ = ax.pie(sizes, colors=colors, startangle=90)

small_wedges = []
for wedge, pct, size in zip(wedges, pcts, sizes):
    ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
    x, y = np.cos(ang), np.sin(ang)
    text = f"{pct:.1f}%\n({size})"
    if pct >= INSIDE_LABEL_THRESHOLD_PCT:
        ax.annotate(text, xy=(0.7 * x, 0.7 * y), ha="center", va="center", fontsize=12)
    else:
        small_wedges.append((ang, x, y, text))

# Small-slice callouts: split by which side of the pie each wedge actually
# falls on (not assumed to all be upper-left -- with more clusters, small
# slices can land anywhere around the circle), stack each side's labels
# top-to-bottom BY THE WEDGE'S ACTUAL VERTICAL (y) POSITION -- not by
# angle. Angle-based sorting broke once enough small wedges bunched
# together at odd angles (e.g. all clustered on one side spanning top to
# bottom): the sort direction that avoided crossings for a symmetric
# handful of wedges started producing crossed leader lines once the
# wedges' angular order didn't line up with a simple ascending/descending
# split anymore. Sorting directly by y sidesteps that -- a wedge higher on
# the pie always gets a higher label, regardless of angle, on either side.
left = sorted((w for w in small_wedges if w[1] < 0), key=lambda w: -w[2])
right = sorted((w for w in small_wedges if w[1] >= 0), key=lambda w: -w[2])
for side, label_x, ha in [(left, -1.55, "right"), (right, 1.3, "left")]:
    n = len(side)
    for i, (ang, x, y, text) in enumerate(side):
        label_y = 1.0 - i * (2.0 / max(n - 1, 1)) if n > 1 else 0.0
        ax.annotate(
            text,
            xy=(x, y), xycoords="data",
            xytext=(label_x, label_y), textcoords="data",
            ha=ha, va="center", fontsize=10.5,
            arrowprops=dict(arrowstyle="-", color="gray", linewidth=0.8,
                             connectionstyle="arc3,rad=0.1"),
        )

ax.legend(wedges, labels, title="Cluster", fontsize=11, title_fontsize=12,
          loc="center left", bbox_to_anchor=(1.12, 0, 0.5, 1))
ax.set_title(f"Cluster sizes\n({total} subjects)", fontsize=15)
ax.axis("equal")
ax.set_xlim(-2.05, 1.9)
ax.set_ylim(-1.3, 1.3)
fig.subplots_adjust(top=0.90, bottom=0.03)

plot_path = f"{OUT_DIR}/cluster_pie_chart.png"
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to {plot_path}")

print("\nCluster breakdown:")
for label, size in zip(labels, sizes):
    print(f"  {label}: {size} subjects ({size / total * 100:.1f}%)")

plt.show()
