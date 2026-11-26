"""
Same silhouette-restricted-to-k>=3 robustness check as silhouette_cutoff_scan.py,
but run per-outcome against the BDSP five-outcome secondary pipeline
(deviance_results_n3072.csv, build_bdsp_full.py's own 20-column complete-case
add-one feature matrix) instead of the primary local-pipeline data -- checking
whether the "silhouette picks k=2 for every type" caveat is actually about
the 5 BDSP outcome types rather than the single-outcome local pipeline.

Mirrors build_bdsp_full.py's PREDICTOR_LABELS / CLUSTER_KEYS / complete-case /
outlier-exclusion logic exactly so the feature matrix here matches what that
pipeline's own Ward clustering (Figures 4-6, BDSP secondary artifact) uses.

Usage: python3 silhouette_cutoff_scan_bdsp.py
Writes: silhouette_cutoff_scan_bdsp.png (one panel per outcome), prints a
per-outcome table.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
CSV_PATH = f"{PROJECT_DIR}/deviance_results_n3072.csv"

MIN_K = 3
MAX_K = 10
N_CUTOFF_CANDIDATES = 400
OUTLIER_ABS_THRESHOLD = 150.0  # same as build_bdsp_full.py

OUTCOMES = [
    ("apnea_hypopnea",     "Apnea / hypopnea"),
    ("apnea",              "Apnea"),
    ("hypopnea",           "Hypopnea"),
    ("obstructive_apnea",  "Obstructive apnea"),
    ("central_apnea",      "Central apnea"),
]
FULL_STEP = (
    "stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2"
    "+history_apnea+history_arousal+history_plm+history_spindle(RxSupine)"
)
PREDICTOR_KEYS = [
    "N1_add", "N2_add", "N3_add", "R_add",
    "Supine_add", "TimeOfDayRadian_add",
    "SleepDepth_add", "HeartRate_add", "HRV_SDNN_add", "SpO2_add",
    "Hist_obstructive_apnea_short_add", "Hist_obstructive_apnea_long_add",
    "Hist_central_apnea_short_add", "Hist_central_apnea_long_add",
    "Hist_hypopnea_short_add", "Hist_hypopnea_long_add",
    "Hist_arousal_short_add", "Hist_arousal_long_add",
    "Hist_spindle_short_add", "Hist_spindle_long_add",
]  # RxSupine_add and Hist_plm_{short,long}_add excluded, matching build_bdsp_full.py

df = pd.read_csv(CSV_PATH)

def scan(X_values, min_k):
    Z = linkage(X_values, method="ward")
    lo, hi = Z[:, 2].min(), Z[:, 2].max()
    candidates = np.linspace(lo, hi, N_CUTOFF_CANDIDATES)
    by_k = {}
    for c in candidates:
        labels = fcluster(Z, t=c, criterion="distance")
        k = len(set(labels))
        if k < min_k or k > MAX_K:
            continue
        score = silhouette_score(X_values, labels)
        if k not in by_k or score > by_k[k][0]:
            by_k[k] = (score, c, labels)
    return by_k

results = {}
fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(22, 4.2), sharey=False)

for ax, (oc, label) in zip(axes, OUTCOMES):
    prefix = f"{oc}|{FULL_STEP}_"
    cols = [prefix + k for k in PREDICTOR_KEYS]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"{label}: missing columns {missing[:3]}... skipping")
        continue

    Xo = df[cols].copy()
    Xo.columns = PREDICTOR_KEYS
    Xo = Xo.dropna()
    # drop numerically-unstable outlier rows, matching build_bdsp_full.py
    Xo = Xo[(Xo.abs() <= OUTLIER_ABS_THRESHOLD).all(axis=1)]
    X_values = Xo.values
    n = len(Xo)

    by_k3 = scan(X_values, MIN_K)
    by_k2 = scan(X_values, 2)

    if not by_k3:
        print(f"{label} (n={n}): no k>={MIN_K} solution found in range")
        continue

    best_k3 = max(by_k3, key=lambda k: by_k3[k][0])
    best_k2 = max(by_k2, key=lambda k: by_k2[k][0])
    results[oc] = (n, best_k2, by_k2[best_k2][0], best_k3, by_k3[best_k3][0])

    print(f"\n{label} (n={n} complete-case):")
    print(f"  unrestricted (k>=2) best: k={best_k2}, silhouette={by_k2[best_k2][0]:.4f}")
    print(f"  restricted   (k>=3) best: k={best_k3}, silhouette={by_k3[best_k3][0]:.4f}")
    ks = sorted(by_k2)
    for k in ks:
        marker = "  <- k=2 pick" if k == best_k2 else ("  <- k>=3 pick" if k == best_k3 else "")
        print(f"    k={k}: silhouette={by_k2[k][0]:.4f}{marker}")

    ax.plot(ks, [by_k2[k][0] for k in ks], marker="o", color="#2a78d6")
    ax.axvline(best_k2, color="#999999", linestyle=":", linewidth=1, label=f"k>=2 pick: {best_k2}")
    ax.axvline(best_k3, color="crimson", linestyle="--", linewidth=1, label=f"k>=3 pick: {best_k3}")
    ax.set_title(f"{label}\n(n={n})", fontsize=10)
    ax.set_xlabel("k")
    ax.legend(fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Silhouette score")
fig.suptitle("Silhouette score vs. k, per BDSP outcome (unrestricted vs. k>=3-restricted pick)", fontsize=12)
fig.tight_layout()
out_png = f"{PROJECT_DIR}/silhouette_cutoff_scan_bdsp.png"
fig.savefig(out_png, dpi=150)
print(f"\nSaved plot to {out_png}")

print("\n=== Summary ===")
print(f"{'Outcome':<20s} {'n':>6s} {'k>=2 pick':>10s} {'k>=3 pick':>10s}")
for oc, label in OUTCOMES:
    if oc not in results:
        continue
    n, bk2, s2, bk3, s3 = results[oc]
    print(f"{label:<20s} {n:>6d} {bk2:>10d} {bk3:>10d}")
