"""
alt_clustering_methods.py
==========================
Try three alternative scikit-learn clustering methods --
AffinityPropagation, MeanShift, and Birch -- on the same cleaned,
winsorized + robust-scaled add-one feature matrix that clustering_analysis.py's
cluster() builds and cuts with Ward linkage, for each of the 5 apnea types.

Unlike Ward + silhouette (which forces a choice of k), all three of these
methods pick their own number of clusters from the data:
  - AffinityPropagation: message-passing based on pairwise similarity; number
    of clusters emerges from the data and the `preference` parameter (default:
    median of pairwise similarities).
  - MeanShift: finds density modes via kernel density estimation; bandwidth
    estimated from the data (sklearn's estimate_bandwidth, quantile=0.2).
  - Birch: builds a CF-tree and reads off leaf subclusters; threshold and
    branching_factor control granularity.

For each method x apnea type: number of clusters found, cluster sizes,
silhouette score (only meaningful for k in [2, n-1]), and top-3 drivers per
cluster (reusing clustering_analysis.py's top_drivers()).

Usage: python3 alt_clustering_methods.py
"""
import sys
sys.path.insert(0, "/Users/haileyduan/Documents/datarunningforproject")
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AffinityPropagation, MeanShift, Birch, estimate_bandwidth
from sklearn.metrics import silhouette_score

import clustering_analysis as ca

USE_PCA = True             # PCA-reduce the winsorized/robust-scaled matrix before clustering
PCA_VARIANCE = 0.90        # retain components explaining this much variance
OUT_SUFFIX = "_pca" if USE_PCA else ""

df = pd.read_csv(ca.CSV_PATH)

results_rows = []

for t in ca.APNEA_TYPES:
    print("=" * 100)
    print(f"APNEA TYPE: {t}")
    print("=" * 100)
    X, keep_ids, rep = ca.clean_matrix(df, t)
    Xw = ca.winsorize(X.to_numpy(), *ca.WINSOR_PCT)
    Xs = RobustScaler().fit_transform(Xw)
    n = Xs.shape[0]
    print(f"n={n} subjects, {Xs.shape[1]} features (same cleaned/scaled matrix as cluster())")

    if USE_PCA:
        pca = PCA(n_components=PCA_VARIANCE, random_state=ca.RANDOM_STATE)
        Xs = pca.fit_transform(Xs)
        print(f"  PCA: {Xs.shape[1]} components retain {pca.explained_variance_ratio_.sum():.1%} "
              f"of variance (target {PCA_VARIANCE:.0%})")

    methods = {}

    # ---- AffinityPropagation ----
    ap = AffinityPropagation(random_state=ca.RANDOM_STATE)
    ap_labels = ap.fit_predict(Xs)
    methods["AffinityPropagation"] = ap_labels

    # ---- MeanShift ----
    bandwidth = estimate_bandwidth(Xs, quantile=0.2, n_samples=min(1000, n),
                                    random_state=ca.RANDOM_STATE)
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    ms_labels = ms.fit_predict(Xs)
    methods["MeanShift"] = ms_labels

    # ---- Birch ----
    # n_clusters=None: skip the final agglomerative step, report the CF-tree's
    # own leaf subclusters directly (Birch's "natural" granularity).
    birch = Birch(n_clusters=None, threshold=0.5, branching_factor=50)
    birch_labels = birch.fit_predict(Xs)
    methods["Birch (natural, threshold=0.5)"] = birch_labels

    for method_name, labels in methods.items():
        uniq, counts = np.unique(labels, return_counts=True)
        k = len(uniq)
        noise_note = ""
        valid_mask = labels >= 0  # AffinityPropagation/Birch/MeanShift don't label noise as -1, but guard anyway
        if k >= 2 and k <= n - 1:
            sil = silhouette_score(Xs, labels)
        else:
            sil = float("nan")
        sizes_sorted = sorted(counts, reverse=True)
        print(f"\n  [{method_name}] k={k}{noise_note}  silhouette={sil:.3f}"
              if not np.isnan(sil) else f"\n  [{method_name}] k={k}{noise_note}  silhouette=n/a")
        print(f"    sizes: {sizes_sorted[:10]}{' ...' if len(sizes_sorted) > 10 else ''}")
        results_rows.append({
            "apnea_type": t, "method": method_name, "n_subjects": n,
            "k_found": k, "silhouette": sil,
            "largest_cluster": sizes_sorted[0], "smallest_cluster": sizes_sorted[-1],
            "sizes": sizes_sorted,
        })
        # top-3 drivers for up to the 5 largest clusters (avoid huge output when k is large)
        label_ser = pd.Series(labels, index=X.index)
        top_clusters = label_ser.value_counts().head(5).index
        for c in top_clusters:
            n_c = int((label_ser == c).sum())
            drivers = ca.top_drivers(X, label_ser.values, c) if n_c >= 2 else ["(n=1, skipped)"]
            print(f"      cluster {c} (n={n_c}): top-3 drivers = {drivers}")

summary = pd.DataFrame(results_rows)
out_csv = f"{ca.HERE}/outputs/alt_clustering_summary{OUT_SUFFIX}.csv"
summary.drop(columns=["sizes"]).to_csv(out_csv, index=False)
print("\n" + "=" * 100)
print(f"Wrote summary to {out_csv}")
print(summary.drop(columns=["sizes"]).to_string(index=False))
