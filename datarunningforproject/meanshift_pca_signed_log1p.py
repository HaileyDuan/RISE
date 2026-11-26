"""
meanshift_pca_signed_log1p.py
===============================
Same PCA(90%) + MeanShift(estimate_bandwidth q=0.2, bin_seeding=True) pipeline
used throughout this session, but with a signed-log1p transform applied to
the raw cleaned feature matrix BEFORE winsorize + RobustScaler:

    signed_log1p(x) = sign(x) * log1p(|x|) = sign(x) * ln(1 + |x|)

This is the statistically correct direction for compressing this data's
heavy right tail (some columns have medians ~8 but maxima in the hundreds/
thousands) -- unlike exp(), which was considered and rejected (it expands
the tail further and would be dominated by the same outliers winsorizing
already suppresses). log1p leaves near-zero values almost unchanged
(log1p(x) ~ x for small x) while compressing large-magnitude outliers
logarithmically; the sign() wrapper makes it well-defined for the negative
deviance-explained values present in this data (plain log() would not be).

Compare results here against the untransformed PCA+MeanShift baseline
already on record (outputs/alt_clustering_summary_pca.csv):
  apnea_hypopnea    k=14 silhouette=0.255
  apnea             k=3  silhouette=0.315
  hypopnea          k=14 silhouette=0.249
  obstructive_apnea k=3  silhouette=0.295
  central_apnea     k=3  silhouette=0.464

Usage: python3 meanshift_pca_signed_log1p.py
Writes: outputs/meanshift_pca_signed_log1p_summary.csv
"""
import sys
sys.path.insert(0, "/Users/haileyduan/Documents/datarunningforproject")
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score

import clustering_analysis as ca

PCA_VARIANCE = 0.90


def signed_log1p(a: np.ndarray) -> np.ndarray:
    return np.sign(a) * np.log1p(np.abs(a))


df = pd.read_csv(ca.CSV_PATH)
rows = []

for t in ca.APNEA_TYPES:
    print("=" * 100)
    print(f"APNEA TYPE: {t}")
    print("=" * 100)
    X, keep_ids, rep = ca.clean_matrix(df, t)
    n = X.shape[0]

    Xt = signed_log1p(X.to_numpy())
    print(f"  before transform: min={X.to_numpy().min():.1f} max={X.to_numpy().max():.1f}")
    print(f"  after signed-log1p: min={Xt.min():.3f} max={Xt.max():.3f}")

    Xw = ca.winsorize(Xt, *ca.WINSOR_PCT)
    Xs = RobustScaler().fit_transform(Xw)

    pca = PCA(n_components=PCA_VARIANCE, random_state=ca.RANDOM_STATE)
    Xs_pca = pca.fit_transform(Xs)
    print(f"  PCA: {Xs_pca.shape[1]} components retain {pca.explained_variance_ratio_.sum():.1%} of variance")

    bandwidth = estimate_bandwidth(Xs_pca, quantile=0.2, n_samples=min(1000, n),
                                    random_state=ca.RANDOM_STATE)
    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    labels = ms.fit_predict(Xs_pca)

    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    k = len(uniq)
    sil = silhouette_score(Xs_pca, labels) if 2 <= k <= n - 1 else float("nan")
    print(f"  MeanShift: k={k}  silhouette={'n/a' if np.isnan(sil) else f'{sil:.3f}'}  "
          f"sizes={counts[order].tolist()}")

    label_ser = pd.Series(labels, index=X.index)
    for c in uniq[order][:5]:
        n_c = int((label_ser == c).sum())
        drivers = ca.top_drivers(X, label_ser.values, c) if n_c >= 2 else ["(n=1)"]
        print(f"    cluster {c} (n={n_c}): top-3 drivers = {drivers}")

    rows.append({
        "apnea_type": t, "n_subjects": n,
        "n_pca_components": Xs_pca.shape[1],
        "pca_variance_explained": pca.explained_variance_ratio_.sum(),
        "k_found": k, "silhouette": sil,
        "sizes": counts[order].tolist(),
    })

summary = pd.DataFrame(rows)
out_csv = f"{ca.HERE}/outputs/meanshift_pca_signed_log1p_summary.csv"
summary.to_csv(out_csv, index=False)
print("\n" + "=" * 100)
print(f"Wrote {out_csv}")
print(summary.drop(columns=["sizes"]).to_string(index=False))
