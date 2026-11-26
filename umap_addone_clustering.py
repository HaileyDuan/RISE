"""
UMAP visualization of add-one predictor-level deviance explained, one point
per subject.

Each subject in RESULTS_PATH has 44 "full_model_<predictor>_add" columns --
each predictor's share of the full joint model's total explained deviance,
fit alone (see deviance_analysis.py's deviance_analysis() docstring). This
script treats those 44 values as a per-subject feature vector and reduces
it to 2D with UMAP purely for visualization.

Cluster coloring/labels come from hierarchical_dendrogram.py's Ward
clustering (hierarchical_clusters.csv), not from clustering this UMAP
embedding independently -- run that script first. Sharing one cluster
assignment across the UMAP scatter and cluster_pie_chart.py means both
figures describe the same groups instead of two different, potentially
disagreeing partitions of the same subjects.

Feature set uses the interpretable merged columns (individual cardinal-
spline history knots collapsed into one summed value per history group --
same treatment as correlation_matrix.py / hierarchical_dendrogram.py)
rather than all 44 raw columns, matching the feature set the Ward
clustering itself was computed on.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap

RESULTS_PATH = "/Users/haileyduan/Documents/Project Folder/deviance_results_combined_123456789_10_11.csv"
OUT_DIR = "/Users/haileyduan/Documents/Project Folder"

SPLINE_KNOT_PATTERN = re.compile(r"^(ApneaHistory_(short|long)|ArousalHistory|LimbHistory)_t")
HISTORY_GROUPS = {
    "Apnea hist. (short)": re.compile(r"^full_model_ApneaHistory_short_t.*_add$"),
    "Apnea hist. (long)":  re.compile(r"^full_model_ApneaHistory_long_t.*_add$"),
    "Limb history":        re.compile(r"^full_model_LimbHistory_t.*_add$"),
    "Arousal history":     re.compile(r"^full_model_ArousalHistory_t.*_add$"),
}

# ── Load & select features ────────────────────────────────────────────────

df = pd.read_csv(RESULTS_PATH)
add_cols = [c for c in df.columns if c.startswith("full_model_") and c.endswith("_add")
            and not SPLINE_KNOT_PATTERN.match(re.sub(r"^full_model_|_add$", "", c))]
print(f"{df.shape[0]} subjects, {len(add_cols)} individual add-one predictors "
      f"+ {len(HISTORY_GROUPS)} summed history groups")

# A handful of subjects are missing chin1-chin2 (ChinEMG_tone_add is NaN for
# those); median-impute rather than drop them, since it's a small fraction
# of the features, not a systematic gap.
X = df[add_cols].copy()
for name, pattern in HISTORY_GROUPS.items():
    knot_cols = [c for c in df.columns if pattern.match(c)]
    X[name] = df[knot_cols].sum(axis=1, min_count=1)
X = X.fillna(X.median())

feature_labels = {c: re.sub(r"^full_model_|_add$", "", c) for c in add_cols}

# No standardization here (deliberately removed) -- UMAP's distance metric
# runs on the raw add-one percentages, so it's dominated by whichever
# predictors explain the largest absolute share of deviance (apnea/
# arousal/limb history, NREM), same as the field means in practice. The
# near-zero-variance columns (SO_power, ChinEMG_tone, HeartRate, HRV_RMSSD,
# SpO2_baseline, TimeOfNight -- all ~0-1% for nearly every subject) barely
# move the embedding at all now: a trivial absolute difference between
# subjects on those columns is genuinely trivial, not an artifact worth
# amplifying the way z-scoring did (a tiny absolute SO_power gap was
# previously inflated to a large z-score swing purely because SO_power's
# own cross-subject std is so small -- see the "SO power driven (typical)"
# cluster this produced, which was ~all subjects with unremarkable AHI and
# no other dominant predictor, not a group SO power actually mattered for).
X_values = X.values

# ── UMAP embedding ─────────────────────────────────────────────────────────

reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
embedding = reducer.fit_transform(X_values)

# ── Cluster labels: borrowed from the Ward dendrogram, not computed here ────
# Merged on subject (not positional) so row order mismatches between
# RESULTS_PATH and hierarchical_clusters.csv can't silently misassign
# labels. The dendrogram's designated outlier group is remapped to -1 and
# the remaining Ward clusters renumbered 0..k-1, so this plot's existing
# noise-vs-cluster styling (light-gray scattered points for -1, colored
# KDE stipple clouds for everyone else) applies to the outlier group
# exactly like it did for HDBSCAN noise before.
ward_df = pd.read_csv(f"{OUT_DIR}/hierarchical_clusters.csv").set_index("subject")
raw_cluster = df["subject"].map(ward_df["ward_cluster"])
if raw_cluster.isna().any():
    raise ValueError(f"{raw_cluster.isna().sum()} subjects missing from hierarchical_clusters.csv -- "
                      f"re-run hierarchical_dendrogram.py on the same RESULTS_PATH first")
outlier_ward_id = ward_df.loc[ward_df["is_outlier"], "ward_cluster"].iloc[0]
non_outlier_ids = sorted(c for c in ward_df["ward_cluster"].unique() if c != outlier_ward_id)
remap = {c: i for i, c in enumerate(non_outlier_ids)}
remap[outlier_ward_id] = -1
cluster_labels = raw_cluster.map(remap).values

n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
n_noise = (cluster_labels == -1).sum()
print(f"{n_clusters} Ward clusters + outlier group, {n_noise} subjects in the outlier group")
for label in sorted(set(cluster_labels)):
    count = (cluster_labels == label).sum()
    name = "outlier group" if label == -1 else f"cluster {label}"
    print(f"  {name}: {count} subjects")

# ── Save per-subject results ────────────────────────────────────────────────

out_df = pd.DataFrame({
    "subject": df["subject"],
    "umap_x": embedding[:, 0],
    "umap_y": embedding[:, 1],
    "cluster": cluster_labels,
    "full_model_dev_exp": df["full_model_model_dev_exp"],
    "AHI": df["AHI"],
})
out_csv = f"{OUT_DIR}/umap_addone_clusters.csv"
out_df.to_csv(out_csv, index=False)
print(f"Saved per-subject UMAP coordinates + cluster labels to {out_csv}")

# ── Per-cluster mean profile (which predictors distinguish each cluster) ───

cluster_means = X.groupby(cluster_labels).mean()
cluster_means.index.name = "cluster"
top_features_path = f"{OUT_DIR}/umap_addone_cluster_profiles.csv"
cluster_means.rename(columns=feature_labels).to_csv(top_features_path)
print(f"Saved per-cluster mean add-one profile to {top_features_path}")

# ── Plot ─────────────────────────────────────────────────────────────────────
# Each real cluster is drawn as a stipple cloud: many small dots randomly
# resampled from that cluster's fitted 2D KDE (not the raw data points
# directly, so a 22-subject cluster and a 600-subject cluster both render
# as an equally dense-looking cloud rather than one looking sparse), which
# together read as one clustered group at a glance without either a hard
# geometric outline or a continuous blurred fill. Noise has no distribution
# worth resampling -- by definition those points don't share a dense
# neighborhood with anyone -- so it stays as the real scattered data points.

from scipy.stats import gaussian_kde

N_STIPPLE_POINTS = 500  # synthetic dots drawn per cluster, independent of that cluster's real subject count

# Descriptive legend names, derived directly from each cluster's mean
# add-one profile (umap_addone_cluster_profiles.csv): the outlier group
# still stands out on TimeOfNight (mean ~40%, vs ~1.5% in both real
# clusters). After batch9 was added the dendrogram's stable cut dropped
# from 3 real clusters to 2 (see hierarchical_dendrogram.py's WARD_
# DISTANCE_CUTOFF comment) -- the previous "light/balanced/heavy" 3-way
# limb-history split collapsed into a 2-way one: cluster 0 is lower on
# limb history (~30%), arousal history (~34%), and NREM (~12%) than
# cluster 1 (~47%, ~40%, ~17% respectively), which is now both the
# largest group and the one with the more pronounced apnea/arousal/limb
# signal. Re-derive by hand if you rerun with different data, since
# cluster numbering isn't stable across runs.
CLUSTER_NAMES = {
    -1: "time-of-night driven (unusual event timing)",
    0: "apnea/arousal driven (lighter limb/arousal history)",
    1: "apnea/arousal/limb history driven (pronounced)",
}

from scipy.spatial import ConvexHull

fig, ax = plt.subplots(figsize=(9, 7))
# Indexed directly into tab20 (not tab10's 10 colors sampled via linspace)
# so this matches cluster_pie_chart.py's exact color-per-cluster-number
# convention -- with 11 real clusters, tab10 would either wrap (repeating
# a color) or interpolate two adjacent clusters into near-identical hues.
palette = plt.cm.tab20(range(20))
rng = np.random.default_rng(42)

# Dot count per cluster scales with that cluster's actual spatial area
# (convex hull of its real points) rather than a fixed count for every
# cluster -- otherwise the same N points spread over a visually large
# cluster (e.g. 600 widely-spread subjects) look sparse next to a small
# tight cluster with the same N packed into a fraction of the area.
DOTS_PER_UNIT_AREA = 40
MIN_DOTS, MAX_DOTS = 150, 1500

for label in sorted(set(cluster_labels)):
    mask = cluster_labels == label
    pts = embedding[mask]
    if label == -1:
        # Same on-plot dot size as the cluster stipple dots below (s=4),
        # so noise doesn't read as a visually distinct/bigger dot type.
        ax.scatter(pts[:, 0], pts[:, 1], s=4, c="lightgray", label=CLUSTER_NAMES.get(-1, "noise"), alpha=0.6, zorder=1)
        continue

    color = palette[label % len(palette)]
    area = ConvexHull(pts).volume if len(pts) >= 3 else 1.0  # 'volume' is the polygon area in 2D
    n_dots = int(np.clip(DOTS_PER_UNIT_AREA * area, MIN_DOTS, MAX_DOTS))

    kde = gaussian_kde(pts.T)
    kde.set_bandwidth(kde.factor * 1.1)  # slightly tighter so the stipple cloud hugs the real cluster shape
    stipple = kde.resample(n_dots, seed=rng).T
    ax.scatter(stipple[:, 0], stipple[:, 1], s=4, color=color, alpha=0.5, linewidths=0,
               label=CLUSTER_NAMES.get(label, f"cluster {label}"), zorder=2)

ax.set_xlim(embedding[:, 0].min() - 1, embedding[:, 0].max() + 1)
ax.set_ylim(embedding[:, 1].min() - 1, embedding[:, 1].max() + 1)
ax.set_title(f"UMAP of add-one predictor-level deviance explained\n({df.shape[0]} subjects)")
ax.set_xlabel("UMAP-1")
ax.set_ylabel("UMAP-2")
legend = ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
# Every on-plot dot (noise and all clusters) is the same tiny s=4, which
# would be nearly invisible as a legend swatch -- bump every handle up to
# the same larger, still-small size uniformly, rather than markerscale
# (which would apply before this and leave them merely proportional, not
# matched to a specific readable size).
for handle in legend.legend_handles:
    handle.set_sizes([15])
fig.tight_layout()

plot_path = f"{OUT_DIR}/umap_addone_clusters.png"
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"Saved plot to {plot_path}")

plt.show()
