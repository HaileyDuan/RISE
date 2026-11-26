"""
alt_clustering_tuned.py
========================
Follow-up to alt_clustering_methods.py: the untuned defaults were degenerate
for two of the three methods --
  - AffinityPropagation: default preference (median similarity) over-segments
    into 130-176 tiny, near-zero-silhouette clusters.
  - Birch: default threshold=0.5 is far too tight for this scaled feature
    space's actual distance scale, so almost nothing merges (k approx n).
This script scans the controlling parameter for each (preference for AP,
threshold for Birch) across a range informed by the data's own distance
scale, and reports the best silhouette solution in a comparable k in [2,10]
range to Ward/MeanShift -- plus the full scan curve, so the choice is
visible rather than a single cherry-picked number.

MeanShift is not re-tuned here: it already gave non-degenerate results (its
bandwidth is already data-driven via estimate_bandwidth), and the interesting
central_apnea k=2 result stands on its own.

Usage: python3 alt_clustering_tuned.py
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
from sklearn.cluster import AffinityPropagation, Birch
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances

import clustering_analysis as ca

USE_PCA = True             # PCA-reduce the winsorized/robust-scaled matrix before clustering
PCA_VARIANCE = 0.90        # retain components explaining this much variance
OUT_SUFFIX = "_pca" if USE_PCA else ""

df = pd.read_csv(ca.CSV_PATH)

K_LO, K_HI = 2, 10  # comparable range to the Ward/MeanShift scans already reported
AP_N_PREF = 25
BIRCH_N_THRESH = 25

summary_rows = []

for t in ca.APNEA_TYPES:
    print("=" * 100)
    print(f"APNEA TYPE: {t}")
    print("=" * 100)
    X, keep_ids, rep = ca.clean_matrix(df, t)
    Xw = ca.winsorize(X.to_numpy(), *ca.WINSOR_PCT)
    Xs = RobustScaler().fit_transform(Xw)
    n = Xs.shape[0]

    if USE_PCA:
        pca = PCA(n_components=PCA_VARIANCE, random_state=ca.RANDOM_STATE)
        Xs = pca.fit_transform(Xs)
        print(f"  PCA: {Xs.shape[1]} components retain {pca.explained_variance_ratio_.sum():.1%} "
              f"of variance (target {PCA_VARIANCE:.0%})")

    # ---------------------------------------------------------------
    # AffinityPropagation: scan `preference` as percentiles of the
    # off-diagonal similarity (-squared euclidean distance) distribution.
    # Lower preference -> fewer exemplars -> fewer, larger clusters.
    # ---------------------------------------------------------------
    D2 = euclidean_distances(Xs, squared=True)
    S = -D2  # AffinityPropagation's own default similarity for affinity="euclidean"
    off_diag = S[~np.eye(n, dtype=bool)]
    # default preference is the median; scan well below it to force fewer clusters,
    # plus a bit above for context
    percentiles = np.linspace(0.5, 60, AP_N_PREF)
    ap_results = []
    for pct in percentiles:
        pref = np.percentile(off_diag, pct)
        ap = AffinityPropagation(affinity="precomputed", preference=pref,
                                  damping=0.9, max_iter=500, random_state=ca.RANDOM_STATE)
        try:
            labels = ap.fit_predict(S)
        except Exception as e:
            continue
        k = len(np.unique(labels))
        sil = silhouette_score(Xs, labels) if 2 <= k <= n - 1 else np.nan
        ap_results.append((pct, pref, k, sil))
        print(f"  [AP] pctile={pct:5.1f}  preference={pref:10.1f}  k={k:4d}  silhouette={sil:.4f}"
              if not np.isnan(sil) else f"  [AP] pctile={pct:5.1f}  preference={pref:10.1f}  k={k:4d}  silhouette=n/a")

    ap_in_range = [r for r in ap_results if K_LO <= r[2] <= K_HI and not np.isnan(r[3])]
    if ap_in_range:
        best_ap = max(ap_in_range, key=lambda r: r[3])
        best_pref = best_ap[1]
        ap_final = AffinityPropagation(affinity="precomputed", preference=best_pref,
                                        damping=0.9, max_iter=500, random_state=ca.RANDOM_STATE)
        ap_labels_final = ap_final.fit_predict(S)
        sizes = sorted(pd.Series(ap_labels_final).value_counts().tolist(), reverse=True)
        print(f"  -> BEST AP in k[{K_LO},{K_HI}]: pctile={best_ap[0]:.1f}, k={best_ap[2]}, "
              f"silhouette={best_ap[3]:.4f}, sizes={sizes}")
        label_ser = pd.Series(ap_labels_final, index=X.index)
        for c in label_ser.value_counts().index:
            n_c = int((label_ser == c).sum())
            drivers = ca.top_drivers(X, label_ser.values, c) if n_c >= 2 else ["(n=1)"]
            print(f"      cluster {c} (n={n_c}): top-3 drivers = {drivers}")
        summary_rows.append({"apnea_type": t, "method": "AffinityPropagation (tuned)",
                              "k": best_ap[2], "silhouette": best_ap[3], "sizes": sizes})
    else:
        print(f"  -> no AP solution found with k in [{K_LO},{K_HI}]")
        summary_rows.append({"apnea_type": t, "method": "AffinityPropagation (tuned)",
                              "k": None, "silhouette": None, "sizes": None})

    # plot AP scan
    fig, ax = plt.subplots(figsize=(7, 4))
    pcts = [r[0] for r in ap_results]
    ks = [r[2] for r in ap_results]
    sils = [r[3] for r in ap_results]
    ax2 = ax.twinx()
    ax.plot(pcts, ks, "o-", color="#2a78d6", label="k")
    ax2.plot(pcts, sils, "s--", color="crimson", label="silhouette")
    ax.set_xlabel("preference percentile of pairwise similarity")
    ax.set_ylabel("k (clusters found)", color="#2a78d6")
    ax2.set_ylabel("silhouette", color="crimson")
    ax.set_title(f"{t}: AffinityPropagation preference scan")
    fig.tight_layout()
    fig.savefig(f"{ca.HERE}/outputs/diagnostics/{t}_affinity_preference_scan{OUT_SUFFIX}.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------
    # Birch: scan `threshold` relative to the data's own distance scale.
    # ---------------------------------------------------------------
    sample_idx = np.random.RandomState(ca.RANDOM_STATE).choice(n, size=min(500, n), replace=False)
    typical_dist = np.median(euclidean_distances(Xs[sample_idx]))
    print(f"\n  typical pairwise distance in Xs (median, n=500 sample): {typical_dist:.3f}")
    thresholds = np.linspace(0.05, 3.0, BIRCH_N_THRESH) * typical_dist
    birch_results = []
    for thr in thresholds:
        birch = Birch(n_clusters=None, threshold=thr, branching_factor=50)
        try:
            labels = birch.fit_predict(Xs)
        except Exception:
            continue
        k = len(np.unique(labels))
        sil = silhouette_score(Xs, labels) if 2 <= k <= n - 1 else np.nan
        birch_results.append((thr, k, sil))
        print(f"  [Birch] threshold={thr:7.3f} ({thr/typical_dist:.2f}x median)  k={k:4d}  "
              f"silhouette={sil:.4f}" if not np.isnan(sil) else
              f"  [Birch] threshold={thr:7.3f} ({thr/typical_dist:.2f}x median)  k={k:4d}  silhouette=n/a")

    birch_in_range = [r for r in birch_results if K_LO <= r[1] <= K_HI and not np.isnan(r[2])]
    if birch_in_range:
        best_birch = max(birch_in_range, key=lambda r: r[2])
        best_thr = best_birch[0]
        birch_final = Birch(n_clusters=None, threshold=best_thr, branching_factor=50)
        birch_labels_final = birch_final.fit_predict(Xs)
        sizes = sorted(pd.Series(birch_labels_final).value_counts().tolist(), reverse=True)
        print(f"  -> BEST Birch in k[{K_LO},{K_HI}]: threshold={best_thr:.3f} "
              f"({best_thr/typical_dist:.2f}x median), k={best_birch[1]}, "
              f"silhouette={best_birch[2]:.4f}, sizes={sizes}")
        label_ser = pd.Series(birch_labels_final, index=X.index)
        for c in label_ser.value_counts().index:
            n_c = int((label_ser == c).sum())
            drivers = ca.top_drivers(X, label_ser.values, c) if n_c >= 2 else ["(n=1)"]
            print(f"      cluster {c} (n={n_c}): top-3 drivers = {drivers}")
        summary_rows.append({"apnea_type": t, "method": "Birch (tuned)",
                              "k": best_birch[1], "silhouette": best_birch[2], "sizes": sizes})
    else:
        print(f"  -> no Birch solution found with k in [{K_LO},{K_HI}]")
        summary_rows.append({"apnea_type": t, "method": "Birch (tuned)",
                              "k": None, "silhouette": None, "sizes": None})

    fig, ax = plt.subplots(figsize=(7, 4))
    thrs = [r[0] / typical_dist for r in birch_results]
    ks = [r[1] for r in birch_results]
    sils = [r[2] for r in birch_results]
    ax2 = ax.twinx()
    ax.plot(thrs, ks, "o-", color="#2a78d6", label="k")
    ax2.plot(thrs, sils, "s--", color="crimson", label="silhouette")
    ax.set_xlabel("threshold (x median pairwise distance)")
    ax.set_ylabel("k (clusters found)", color="#2a78d6")
    ax2.set_ylabel("silhouette", color="crimson")
    ax.set_title(f"{t}: Birch threshold scan")
    fig.tight_layout()
    fig.savefig(f"{ca.HERE}/outputs/diagnostics/{t}_birch_threshold_scan{OUT_SUFFIX}.png", dpi=150)
    plt.close(fig)
    print()

summary = pd.DataFrame(summary_rows)
out_csv = f"{ca.HERE}/outputs/alt_clustering_tuned_summary{OUT_SUFFIX}.csv"
summary.to_csv(out_csv, index=False)
print("=" * 100)
print(f"Wrote {out_csv}")
print(summary.to_string(index=False))
