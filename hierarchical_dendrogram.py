"""
Hierarchical (agglomerative, Ward-linkage) clustering dendrogram of
add-one predictor-level deviance explained, one leaf per subject.

Independent of umap_addone_clustering.py's HDBSCAN result -- this builds
its own cluster structure directly from the raw (unstandardized) 16-feature
add-one matrix via Ward linkage, rather than clustering the 2D UMAP
embedding. A full dendrogram (one leaf per subject) is unreadable, so the
plot is truncated to the last 40 merges (truncate_mode="lastp"); the
underlying linkage matrix still reflects every subject, only the display
is truncated.
"""
import re
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

RESULTS_PATH = "/Users/haileyduan/Documents/Project Folder/deviance_results_combined_123456789_10_11.csv"
OUT_DIR = "/Users/haileyduan/Documents/Project Folder"
N_LEAVES_SHOWN = 40  # truncated display width; see module docstring

# Re-swept again after adding batch10 (307 subjects) on top of batch1-9+11:
# 400 (stable for the 2640-subject cohort) now sits in a narrower 400-495
# plateau (3-group split: 2012/793/142) rather than disappearing outright.
# The mathematically WIDEST plateau at this cohort size is actually
# 500-680ish (2-group split, [2154, 793]) -- wider than 400-495 -- but
# checking that split's cluster mean profile shows why it's the wrong
# choice: the small time-of-night-driven outlier group (142 subjects,
# TimeOfNight ~31% at cutoff 400) gets absorbed into the larger cluster at
# cutoff 500, diluting that cluster's mean TimeOfNight share down to
# ~3.5% -- i.e. the interpretable outlier signal disappears into the
# average rather than reflecting a real change in the data. 400-495 is
# the widest plateau that still preserves 2 real clusters (heavier/
# lighter limb+arousal history, same split as before) plus that distinct
# outlier group, so 450 (its midpoint) is used instead of the wider but
# less interpretable 2-cluster plateau. Re-sweep again if the cohort
# grows further, and re-check the profile means, not just plateau width,
# before trusting whichever cutoff looks widest.
WARD_DISTANCE_CUTOFF = 450

# Individual cardinal-spline history knots excluded -- collapsed into one
# summed value per history group instead (HISTORY_GROUPS), see
# correlation_matrix.py. Sleep-stage levels (NREM, REM, N1, N2, N3, R) are
# kept as individual columns.
SPLINE_KNOT_PATTERN = re.compile(r"^(ApneaHistory_(short|long)|ArousalHistory|LimbHistory)_t")
HISTORY_GROUPS = {
    "Apnea hist. (short)": re.compile(r"^full_model_ApneaHistory_short_t.*_add$"),
    "Apnea hist. (long)":  re.compile(r"^full_model_ApneaHistory_long_t.*_add$"),
    "Limb history":        re.compile(r"^full_model_LimbHistory_t.*_add$"),
    "Arousal history":     re.compile(r"^full_model_ArousalHistory_t.*_add$"),
}

# ── Load & prepare the same feature matrix as umap_addone_clustering.py ────

df = pd.read_csv(RESULTS_PATH)
add_cols = [c for c in df.columns if c.startswith("full_model_") and c.endswith("_add")
            and not SPLINE_KNOT_PATTERN.match(re.sub(r"^full_model_|_add$", "", c))]
print(f"{df.shape[0]} subjects, {len(add_cols)} individual add-one predictors "
      f"+ {len(HISTORY_GROUPS)} summed history groups")

feature_labels = {c: re.sub(r"^full_model_|_add$", "", c) for c in add_cols}
X = df[add_cols].copy()
for name, pattern in HISTORY_GROUPS.items():
    knot_cols = [c for c in df.columns if pattern.match(c)]
    X[name] = df[knot_cols].sum(axis=1, min_count=1)
    feature_labels[name] = name
X = X.fillna(X.median())
# No standardization (deliberately removed, matches umap_addone_clustering.py)
# -- Ward linkage now runs on raw add-one percentages, so it groups subjects
# by absolute-magnitude similarity in the predictors that actually explain
# meaningful deviance (apnea/arousal/limb history, NREM), rather than being
# dominated by relative swings in near-zero-variance columns (SO_power,
# ChinEMG_tone, HeartRate, HRV_RMSSD, SpO2_baseline, TimeOfNight).
X_values = X.values

# ── Hierarchical clustering ─────────────────────────────────────────────────

Z = linkage(X_values, method="ward")

fig, ax = plt.subplots(figsize=(12, 7))
dendrogram(
    Z,
    truncate_mode="lastp",
    p=N_LEAVES_SHOWN,
    show_leaf_counts=True,
    leaf_rotation=90,
    leaf_font_size=8,
    ax=ax,
)
ax.axhline(WARD_DISTANCE_CUTOFF, color="crimson", linestyle="--", linewidth=1.2,
           label=f"cutoff = {WARD_DISTANCE_CUTOFF}")
ax.legend(loc="upper right", fontsize=9)
ax.set_title(
    f"Hierarchical clustering of add-one predictor-level deviance explained\n"
    f"({df.shape[0]} subjects, Ward linkage, last {N_LEAVES_SHOWN} merges shown)"
)
ax.set_xlabel("Subjects per merged leaf (or subject index)")
ax.set_ylabel("Ward distance")
fig.tight_layout()

plot_path = f"{OUT_DIR}/hierarchical_dendrogram.png"
fig.savefig(plot_path, dpi=150)
print(f"Saved plot to {plot_path}")

# ── Cut the tree at the fixed Ward distance above ───────────────────────────
cluster_labels = fcluster(Z, t=WARD_DISTANCE_CUTOFF, criterion="distance")

sizes = pd.Series(cluster_labels).value_counts()
outlier_id = sizes.idxmin()
n_real_clusters = len(sizes) - 1
print(f"\nWard distance cutoff {WARD_DISTANCE_CUTOFF}: {n_real_clusters} clusters "
      f"+ 1 outlier group ({sizes[outlier_id]} subjects, cluster id {outlier_id})")

out_df = pd.DataFrame({"subject": df["subject"], "ward_cluster": cluster_labels})
out_df["is_outlier"] = out_df["ward_cluster"] == outlier_id
out_csv = f"{OUT_DIR}/hierarchical_clusters.csv"
out_df.to_csv(out_csv, index=False)
print(f"Saved per-subject Ward cluster assignment (cutoff={WARD_DISTANCE_CUTOFF}) to {out_csv}")

print("\nCluster sizes at this cut:")
print(out_df["ward_cluster"].value_counts().sort_index().to_string())

plt.show()
