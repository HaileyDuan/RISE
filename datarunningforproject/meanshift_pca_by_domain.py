"""
meanshift_pca_by_domain.py
============================
Split the 21-column cleaned feature matrix (same as cluster()/alt_clustering_*)
into two separate domain-specific feature sets, and run PCA + MeanShift on
each independently (not combined), per apnea type:

  Group 1 (physiological/state): sleep stage (N1,N2,N3,R), body position
    (Supine, RxSupine), time of night (TimeOfDayRadian), sleep depth
    (SleepDepth), heart rate & HRV (HeartRate, HRV_SDNN), SpO2.
  Group 2 (history): apnea history (obstructive + central, short/long),
    arousal history (short/long), spindle history (short/long), plus
    hypopnea history (short/long) -- included here since it's thematically
    a "history" predictor like the other three and was not distinguished
    from "apnea history" in the source columns; flag if this wasn't wanted.
    PLM history (Hist_plm_short/long) is NOT included: those two columns
    are 100% missing for every subject in every apnea type (already
    confirmed earlier this session) and get dropped entirely by
    clean_matrix() before this script ever sees them -- there is no PLM
    history data in this cohort to cluster on.

Same PCA (90% variance) + MeanShift (estimate_bandwidth quantile=0.2,
bin_seeding=True) config used throughout this session's alt_clustering work.
Winsorize/RobustScaler are per-column operations, so slicing the columns
before vs. after those steps is mathematically identical -- this recomputes
them on each group's own column subset (not sliced from the full 21-col Xs),
which matters for PCA and the bandwidth estimate since both depend on which
columns are jointly present.

Usage: python3 meanshift_pca_by_domain.py
Writes: outputs/meanshift_pca_by_domain_summary.csv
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

GROUP1_COLS = ["N1", "N2", "N3", "R", "Supine", "RxSupine", "TimeOfDayRadian",
               "SleepDepth", "HeartRate", "HRV_SDNN", "SpO2"]
GROUP2_COLS = ["Hist_obstructive_apnea_short", "Hist_obstructive_apnea_long",
               "Hist_central_apnea_short", "Hist_central_apnea_long",
               "Hist_hypopnea_short", "Hist_hypopnea_long",
               "Hist_arousal_short", "Hist_arousal_long",
               "Hist_spindle_short", "Hist_spindle_long"]
# Hist_plm_short / Hist_plm_long deliberately excluded -- 100% missing, dropped by clean_matrix()

GROUPS = [
    ("physio_state (sleep stage, position, time, depth, HR/HRV, SpO2)", GROUP1_COLS),
    ("history (apnea, arousal, hypopnea, spindle -- PLM unavailable)", GROUP2_COLS),
]

df = pd.read_csv(ca.CSV_PATH)
rows = []

for t in ca.APNEA_TYPES:
    print("=" * 100)
    print(f"APNEA TYPE: {t}")
    print("=" * 100)
    X, keep_ids, rep = ca.clean_matrix(df, t)
    missing_g1 = [c for c in GROUP1_COLS if c not in X.columns]
    missing_g2 = [c for c in GROUP2_COLS if c not in X.columns]
    if missing_g1:
        print(f"  WARNING: group1 missing columns (not in cleaned X): {missing_g1}")
    if missing_g2:
        print(f"  WARNING: group2 missing columns (not in cleaned X): {missing_g2}")

    for group_name, cols in GROUPS:
        cols_present = [c for c in cols if c in X.columns]
        Xg = X[cols_present]
        n = Xg.shape[0]

        Xw = ca.winsorize(Xg.to_numpy(), *ca.WINSOR_PCT)
        Xs = RobustScaler().fit_transform(Xw)

        pca = PCA(n_components=PCA_VARIANCE, random_state=ca.RANDOM_STATE)
        Xs_pca = pca.fit_transform(Xs)

        bandwidth = estimate_bandwidth(Xs_pca, quantile=0.2, n_samples=min(1000, n),
                                        random_state=ca.RANDOM_STATE)
        ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
        labels = ms.fit_predict(Xs_pca)

        uniq, counts = np.unique(labels, return_counts=True)
        order = np.argsort(-counts)
        k = len(uniq)
        sil = silhouette_score(Xs_pca, labels) if 2 <= k <= n - 1 else float("nan")

        print(f"\n  [{group_name}] {len(cols_present)} raw cols -> "
              f"{Xs_pca.shape[1]} PCA components ({pca.explained_variance_ratio_.sum():.1%} var)")
        print(f"    MeanShift: k={k}  silhouette={'n/a' if np.isnan(sil) else f'{sil:.3f}'}  "
              f"sizes={counts[order].tolist()}")

        label_ser = pd.Series(labels, index=X.index)
        for c in uniq[order][:5]:
            n_c = int((label_ser == c).sum())
            drivers = ca.top_drivers(Xg, label_ser.values, c) if n_c >= 2 else ["(n=1)"]
            print(f"      cluster {c} (n={n_c}): top-3 within-group drivers = {drivers}")

        rows.append({
            "apnea_type": t, "group": group_name, "n_subjects": n,
            "n_raw_cols": len(cols_present), "n_pca_components": Xs_pca.shape[1],
            "pca_variance_explained": pca.explained_variance_ratio_.sum(),
            "k_found": k, "silhouette": sil,
            "sizes": counts[order].tolist(),
        })

summary = pd.DataFrame(rows)
out_csv = f"{ca.HERE}/outputs/meanshift_pca_by_domain_summary.csv"
summary.to_csv(out_csv, index=False)
print("\n" + "=" * 100)
print(f"Wrote {out_csv}")
print(summary.drop(columns=["sizes"]).to_string(index=False))
