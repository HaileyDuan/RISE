"""
Silhouette-based Ward-cutoff robustness check, restricted to k>=3.

Companion to hierarchical_dendrogram.py: same 16-feature raw (unstandardized)
add-one matrix, same Ward linkage. A collaborator flagged that an unrestricted
silhouette scan trivially picks k=2 for every outcome (it just peels off the
one small, tight time-of-night-driven group and calls the rest one cluster),
and that group's bootstrap Jaccard stability is only 0.28-0.48 -- so this
script forces the scan to consider k>=3 only, to see whether a richer,
still-defensible split exists once the trivial 2-cluster answer is excluded.

Does not touch the manuscript or the primary hierarchical_dendrogram.py
pipeline/output (WARD_DISTANCE_CUTOFF=450, 2 clusters + 1 outlier) -- this is
an independent robustness check, run and reported separately.

Usage: python3 silhouette_cutoff_scan.py
Writes: silhouette_cutoff_scan.png, prints the best k>=3 cutoff and its
cluster sizes.
"""
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score

RESULTS_PATH = "/Users/haileyduan/Documents/Project Folder/deviance_results_combined_123456789_10_11.csv"
OUT_DIR = "/Users/haileyduan/Documents/Project Folder"

MIN_K = 3          # the whole point of this script -- exclude the trivial k=2
MAX_K = 10
N_CUTOFF_CANDIDATES = 400

# Same feature construction as hierarchical_dendrogram.py / umap_addone_clustering.py
SPLINE_KNOT_PATTERN = re.compile(r"^(ApneaHistory_(short|long)|ArousalHistory|LimbHistory)_t")
HISTORY_GROUPS = {
    "Apnea hist. (short)": re.compile(r"^full_model_ApneaHistory_short_t.*_add$"),
    "Apnea hist. (long)":  re.compile(r"^full_model_ApneaHistory_long_t.*_add$"),
    "Limb history":        re.compile(r"^full_model_LimbHistory_t.*_add$"),
    "Arousal history":     re.compile(r"^full_model_ArousalHistory_t.*_add$"),
}

df = pd.read_csv(RESULTS_PATH)
add_cols = [c for c in df.columns if c.startswith("full_model_") and c.endswith("_add")
            and not SPLINE_KNOT_PATTERN.match(re.sub(r"^full_model_|_add$", "", c))]

X = df[add_cols].copy()
for name, pattern in HISTORY_GROUPS.items():
    knot_cols = [c for c in df.columns if pattern.match(c)]
    X[name] = df[knot_cols].sum(axis=1, min_count=1)
X = X.fillna(X.median())
X_values = X.values

print(f"{df.shape[0]} subjects, {X_values.shape[1]} features (same matrix as "
      f"hierarchical_dendrogram.py)")

Z = linkage(X_values, method="ward")

# ── Scan cutoffs, compute silhouette only where MIN_K <= k <= MAX_K ─────────
lo, hi = Z[:, 2].min(), Z[:, 2].max()
candidates = np.linspace(lo, hi, N_CUTOFF_CANDIDATES)

by_k = {}  # k -> best (silhouette, cutoff, labels) seen for that k
for c in candidates:
    labels = fcluster(Z, t=c, criterion="distance")
    k = len(set(labels))
    if k < MIN_K or k > MAX_K:
        continue
    score = silhouette_score(X_values, labels)
    if k not in by_k or score > by_k[k][0]:
        by_k[k] = (score, c, labels)

if not by_k:
    raise SystemExit(f"No cutoff in the scanned range produced {MIN_K} <= k <= {MAX_K} clusters.")

ks = sorted(by_k)
scores = [by_k[k][0] for k in ks]
best_k = ks[int(np.argmax(scores))]
best_score, best_cutoff, best_labels = by_k[best_k]

print(f"\nSilhouette score by k (k>={MIN_K} only):")
for k, s in zip(ks, scores):
    marker = "  <- best" if k == best_k else ""
    print(f"  k={k}: silhouette={s:.4f}, cutoff={by_k[k][1]:.1f}{marker}")

sizes = pd.Series(best_labels).value_counts().sort_values(ascending=False)
print(f"\nBest k>={MIN_K} solution: k={best_k}, cutoff={best_cutoff:.1f}, "
      f"silhouette={best_score:.4f}")
print("Cluster sizes:")
for cid, n in sizes.items():
    print(f"  cluster {cid}: {n} ({n / len(best_labels):.1%})")

# For comparison, what does the unrestricted (k>=2) scan pick?
by_k_unrestricted = {}
for c in candidates:
    labels = fcluster(Z, t=c, criterion="distance")
    k = len(set(labels))
    if k < 2 or k > MAX_K:
        continue
    score = silhouette_score(X_values, labels)
    if k not in by_k_unrestricted or score > by_k_unrestricted[k][0]:
        by_k_unrestricted[k] = (score, c, labels)
unrestricted_best_k = max(by_k_unrestricted, key=lambda k: by_k_unrestricted[k][0])
print(f"\nFor comparison, unrestricted scan (k>=2) picks k={unrestricted_best_k} "
      f"(silhouette={by_k_unrestricted[unrestricted_best_k][0]:.4f}) -- "
      f"confirms the trivial-k=2 behavior the caveat described."
      if unrestricted_best_k == 2 else
      f"\nFor comparison, unrestricted scan (k>=2) actually picks k={unrestricted_best_k}, "
      f"not k=2, on this run.")

# ── Plot ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(ks, scores, marker="o", color="#2a78d6")
ax.axvline(best_k, color="crimson", linestyle="--", linewidth=1, label=f"best k>={MIN_K}: {best_k}")
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Silhouette score")
ax.set_title(f"Silhouette score vs. k, restricted to k>={MIN_K}\n({df.shape[0]} subjects, Ward linkage)")
ax.set_xticks(ks)
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out_png = f"{OUT_DIR}/silhouette_cutoff_scan.png"
fig.savefig(out_png, dpi=150)
print(f"\nSaved plot to {out_png}")
