"""
make_figS2_correlation.py
=========================
Paper version of Figure S2 (correlation matrices). Same computation as
corr_matrix_with_nrem_spindle.py (Spearman, spectral biclustering reorder,
same features, same random_state), but with:
  - no embedded title (the caption carries it); panel letters A/B/C instead
  - readable labels (Sleep efficiency, WASO, ...; "R" -> "REM"; SleepDepth -> "Sleep depth (CAISR P(N3))")
  - no "strongest pairs" side panel

Usage:  ../.venv/bin/python make_figS2_correlation.py
Writes: outputs/figS2_correlation/figS2{A,B,C}_<outcome>.{png,pdf}
        outputs/figS2_correlation/figS2_stats.json  (to re-check caption numbers)
The original outputs/plot5_corr_extended files are not touched.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralCoclustering

import clustering_analysis as ca

PANELS = [("A", "hypopnea", "Hypopnea"),
          ("B", "obstructive_apnea", "Obstructive apnea"),
          ("C", "central_apnea", "Central apnea")]

SLEEP_COLS = ["TotalSleepTimeInHours", "SleepEfficiency", "WASOInMinutes",
              "SleepLatencyInMinutes", "REMLatencyInMinutes", "AHI", "HypI",
              "NREMPerc", "REMPerc", "CAI", "CAI_NREM", "CAI_REM", "AHI_NREM", "AHI_REM",
              "SpindleDensity_c4-m1", "SpindleFrequency_c4-m1",
              "SpindleAmplitude_c4-m1", "SpindleDuration_c4-m1"]

LABEL = {
    # add-one predictors
    "N1": "N1", "N2": "N2", "N3": "N3", "R": "REM", "Supine": "Supine",
    "RxSupine": "REM × supine", "TimeOfDayRadian": "Time of night",
    "SleepDepth": "Sleep depth (CAISR P(N3))", "HeartRate": "Heart rate", "HRV_SDNN": "HRV (SDNN)",
    "SpO2": "SpO2",
    "Hist_obstructive_apnea_short": "Obst. apnea hist. (short)",
    "Hist_obstructive_apnea_long": "Obst. apnea hist. (long)",
    "Hist_central_apnea_short": "Central apnea hist. (short)",
    "Hist_central_apnea_long": "Central apnea hist. (long)",
    "Hist_hypopnea_short": "Hypopnea hist. (short)", "Hist_hypopnea_long": "Hypopnea hist. (long)",
    "Hist_arousal_short": "Arousal hist. (short)", "Hist_arousal_long": "Arousal hist. (long)",
    "Hist_spindle_short": "Spindle hist. (short)", "Hist_spindle_long": "Spindle hist. (long)",
    # clinical / sleep metrics
    "TotalSleepTimeInHours": "Total sleep time", "SleepEfficiency": "Sleep efficiency",
    "WASOInMinutes": "WASO", "SleepLatencyInMinutes": "Sleep latency",
    "REMLatencyInMinutes": "REM latency", "AHI": "AHI", "HypI": "HypI",
    "NREMPerc": "NREM %", "REMPerc": "REM %",
    "CAI": "CAI", "CAI_NREM": "CAI (NREM)", "CAI_REM": "CAI (REM)",
    "AHI_NREM": "AHI (NREM)", "AHI_REM": "AHI (REM)",
    "SpindleDensity_c4-m1": "Spindle density", "SpindleFrequency_c4-m1": "Spindle frequency",
    "SpindleAmplitude_c4-m1": "Spindle amplitude", "SpindleDuration_c4-m1": "Spindle duration",
}

df = pd.read_csv(ca.CSV_PATH)
out_dir = ca._ensure("figS2_correlation")
all_stats = {}

for letter, outcome, title in PANELS:
    X, keep_ids, rep = ca.clean_matrix(df, outcome)
    pred_cols = list(X.columns)
    sleep_df = df.set_index("BDSPPatientID").loc[X.index, SLEEP_COLS]
    feat = pd.concat([X, sleep_df], axis=1)
    feat = feat.loc[:, ~feat.columns.duplicated()]
    feat = feat.loc[:, feat.nunique(dropna=True) > 1]

    corr = feat.corr(method="spearman")
    M = np.nan_to_num(corr.to_numpy(), nan=0.0)
    n_bic = min(5, max(2, M.shape[0] // 8))
    model = SpectralCoclustering(n_clusters=n_bic, random_state=ca.RANDOM_STATE)
    model.fit(M + 1.0)
    order = np.argsort(model.row_labels_)
    Mo = M[np.ix_(order, order)]
    names = [LABEL.get(corr.columns[i], corr.columns[i]) for i in order]

    fig, ax = plt.subplots(figsize=(9, 8.4))
    im = ax.imshow(Mo, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5)
    ax.tick_params(length=2)
    ax.set_title(f"{title} (n = {len(feat):,})", loc="left", fontsize=12, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Spearman r", fontsize=10)
    fig.tight_layout()
    stem = f"{out_dir}/figS2{letter}_{outcome}"
    fig.savefig(stem + ".png", dpi=300)
    fig.savefig(stem + ".pdf")
    plt.close(fig)

    # caption numbers, recomputed
    present = feat.notna().astype(int)
    pair_n = present.T.dot(present).to_numpy()
    iu = np.triu_indices(feat.shape[1], 1)
    pred = [c for c in pred_cols if c in corr.columns]
    P = corr.loc[pred, pred].to_numpy(); ip = np.triu_indices(len(pred), 1)
    g = lambda a, b: round(float(corr.loc[a, b]), 2)
    hist = {k: g(f"Hist_{k}_short", f"Hist_{k}_long")
            for k in ["hypopnea", "obstructive_apnea", "central_apnea", "arousal", "spindle"]}
    all_stats[outcome] = {
        "n": int(len(feat)), "outliers_removed": len(rep["outlier_subject"]),
        "min_pair_n": int(pair_n[iu].min()),
        "pct_predictor_pairs_weak": round(100 * float(np.mean(np.abs(P[ip]) < 0.3))),
        "NREM_REM": g("NREMPerc", "REMPerc"),
        "AHI_AHI_NREM": g("AHI", "AHI_NREM"), "CAI_CAI_NREM": g("CAI", "CAI_NREM"),
        "AHI_AHI_REM": g("AHI", "AHI_REM"), "CAI_CAI_REM": g("CAI", "CAI_REM"),
        "SleepDepth_CAI": g("SleepDepth", "CAI"), "hist_short_long": hist,
    }

with open(f"{out_dir}/figS2_stats.json", "w") as fh:
    json.dump(all_stats, fh, indent=2)
print(json.dumps(all_stats, indent=2))
print("Wrote", out_dir)
