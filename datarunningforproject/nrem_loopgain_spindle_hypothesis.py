"""
nrem_loopgain_spindle_hypothesis.py
=====================================
True Cyclic Alternating Pattern (CAP) data does not exist anywhere in this
project (confirmed: grepped every CSV header in both project directories,
zero CAP-related columns). This is the closest real, non-fabricated test of
the underlying hypothesis -- "NREM-dominant cluster = high loop-gain people;
high spindles reduce [event] probability" -- using what the master CSV
actually has: NREM/REM-split event indices (AHI_NREM, CAI_NREM, etc., a
loop-gain-adjacent proxy since central apnea burden is the direct clinical
signature of unstable ventilatory control) and real spindle density/
frequency/amplitude/duration metrics (not the add-one deviance versions
used elsewhere in this project -- these are the raw per-subject values).

Two parts:
  1. Direct hypothesis tests (Spearman correlation, whole cohort):
     - NREM-dominance (NREMPerc) vs. central-apnea burden (CAI, CAI_NREM)
     - Spindle density/amplitude/duration vs. event indices (AHI, CAI)
  2. The same PCA(90%) + MeanShift(estimate_bandwidth q=0.2, bin_seeding=True)
     pipeline used throughout this session, on a new feature domain built
     from these NREM/REM + spindle columns, to see if they produce cluster
     structure the deviance-explained predictors didn't.

Some raw values in this section of the CSV are clearly data-quality errors
(e.g. NREMPerc up to 988%, AHI_NREM up to 30,900 -- rate blow-ups from near-
zero-duration NREM/REM segments). Winsorized at the same 1st/99th percentile
used everywhere else in this project before any correlation or clustering.

Usage: python3 nrem_loopgain_spindle_hypothesis.py
"""
import sys
sys.path.insert(0, "/Users/haileyduan/Documents/datarunningforproject")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score

import clustering_analysis as ca

COLS = ["NREMPerc", "REMPerc", "AHI", "CAI", "CAI_NREM", "CAI_REM",
        "AHI_NREM", "AHI_REM", "SpindleDensity_c4-m1", "SpindleFrequency_c4-m1",
        "SpindleAmplitude_c4-m1", "SpindleDuration_c4-m1"]

df = pd.read_csv(ca.CSV_PATH)
sub = df[["BDSPPatientID"] + COLS].dropna()
sub = sub.set_index("BDSPPatientID")
print(f"Complete-case cohort for this analysis: n={len(sub)} "
      f"(of {len(df)} total, {len(df) - len(sub)} dropped for missingness on these columns)")

# winsorize the obviously-erroneous extreme values (same 1/99 pct rule as the rest of the project)
raw = sub.to_numpy()
print("\nBefore winsorizing:")
print(sub.describe().T[["min", "50%", "max"]].to_string())
winz = ca.winsorize(raw, *ca.WINSOR_PCT)
sub_w = pd.DataFrame(winz, columns=COLS, index=sub.index)
print("\nAfter winsorizing (1st/99th pct):")
print(sub_w.describe().T[["min", "50%", "max"]].to_string())

# ---------------------------------------------------------------
# Part 1: direct hypothesis tests (Spearman, on winsorized values)
# ---------------------------------------------------------------
print("\n" + "=" * 100)
print("HYPOTHESIS 1: NREM-dominance -> higher central-apnea (loop-gain-adjacent) burden")
print("=" * 100)
for target in ["CAI", "CAI_NREM"]:
    rho, p = stats.spearmanr(sub_w["NREMPerc"], sub_w[target])
    print(f"  Spearman(NREMPerc, {target}): rho={rho:+.3f}  p={p:.2e}  n={len(sub_w)}")

print("\n" + "=" * 100)
print("HYPOTHESIS 2: higher spindle activity -> lower event burden (protective)")
print("=" * 100)
for spindle_col in ["SpindleDensity_c4-m1", "SpindleFrequency_c4-m1",
                     "SpindleAmplitude_c4-m1", "SpindleDuration_c4-m1"]:
    for target in ["AHI", "CAI"]:
        rho, p = stats.spearmanr(sub_w[spindle_col], sub_w[target])
        print(f"  Spearman({spindle_col}, {target}): rho={rho:+.3f}  p={p:.2e}  n={len(sub_w)}")

# ---------------------------------------------------------------
# Part 2: PCA + MeanShift on this new feature domain
# ---------------------------------------------------------------
print("\n" + "=" * 100)
print("CLUSTERING: PCA(90%) + MeanShift on NREM/REM + spindle feature domain")
print("=" * 100)
Xs = RobustScaler().fit_transform(sub_w.to_numpy())
pca = PCA(n_components=0.90, random_state=ca.RANDOM_STATE)
Xs_pca = pca.fit_transform(Xs)
print(f"  {Xs_pca.shape[1]} PCA components retain {pca.explained_variance_ratio_.sum():.1%} of variance")

bandwidth = estimate_bandwidth(Xs_pca, quantile=0.2, n_samples=min(1000, len(sub_w)),
                                random_state=ca.RANDOM_STATE)
ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
labels = ms.fit_predict(Xs_pca)
uniq, counts = np.unique(labels, return_counts=True)
order = np.argsort(-counts)
k = len(uniq)
sil = silhouette_score(Xs_pca, labels) if 2 <= k <= len(sub_w) - 1 else float("nan")
print(f"  MeanShift: k={k}  silhouette={'n/a' if np.isnan(sil) else f'{sil:.3f}'}  "
      f"sizes={counts[order].tolist()}")

label_ser = pd.Series(labels, index=sub_w.index)
for c in uniq[order][:6]:
    n_c = int((label_ser == c).sum())
    if n_c >= 2:
        drivers = ca.top_drivers(sub_w, label_ser.values, c)
    else:
        drivers = ["(n=1)"]
    means = sub_w.loc[label_ser == c].median()
    print(f"    cluster {c} (n={n_c}): top-3 drivers={drivers} | "
          f"median NREMPerc={means['NREMPerc']:.1f} CAI={means['CAI']:.2f} "
          f"SpindleDensity={means['SpindleDensity_c4-m1']:.2f}")

out_csv = f"{ca.HERE}/outputs/nrem_loopgain_spindle_clusters.csv"
pd.DataFrame({"BDSPPatientID": sub_w.index, "cluster": labels}).to_csv(out_csv, index=False)
print(f"\nWrote {out_csv}")
