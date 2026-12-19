"""
corr_matrix_with_nrem_spindle.py
==================================
Regenerates the BDSP artifact's correlation matrices (one per outcome in OUTCOMES,
"Which predictors move together") using the exact same method as
clustering_analysis.py's plot5_corr() -- Spearman correlation, spectral
biclustering reorder -- but extends the feature set to include the
NREM/REM-split event indices and real spindle metrics used in Figure 7's
NREM-dominance / loop-gain analysis (CAI_NREM, AHI_NREM, SpindleDensity_c4-m1,
etc.), which were entirely absent from the original correlation matrix.

Usage: python3 corr_matrix_with_nrem_spindle.py
Writes: outputs/plot5_corr_extended/<outcome>.png
        outputs/plot5_corr_extended/<outcome>_pairs.csv
        outputs/plot5_corr_extended/<outcome>_stats.json  (numbers quoted in the figure caption)
"""
import sys
sys.path.insert(0, "/Users/haileyduan/Documents/datarunningforproject")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralCoclustering

import clustering_analysis as ca

OUTCOMES = ["hypopnea", "obstructive_apnea", "central_apnea"]
OUTCOME_TITLE = {"hypopnea": "Hypopnea", "obstructive_apnea": "Obstructive apnea",
                 "central_apnea": "Central apnea", "apnea_hypopnea": "Apnea/hypopnea", "apnea": "Apnea"}

# sleep_metric_cols(df) spans the FULL TotalSleepTimeInHours..SpindleDuration_c4-m1
# range (44 columns) -- the original artifact's correlation matrix used a curated
# 7-metric subset of these (inferred from its own strongest-pairs table: the only
# non-predictor pairs shown were TotalSleepTimeInHours<->SleepEfficiency and
# AHI<->HypI, both general/summary metrics, no NREM/REM-split or spindle metrics).
# This extends that same curated set with the 12 NREM/REM + spindle metrics used in
# Figure 7 -- not the full 44 -- so the heatmap stays a readable size and additive
# to what was there, rather than a wholesale rebuild.
ORIGINAL_7 = ["TotalSleepTimeInHours", "SleepEfficiency", "WASOInMinutes",
              "SleepLatencyInMinutes", "REMLatencyInMinutes", "AHI", "HypI"]
NEW_NREM_SPINDLE = ["NREMPerc", "REMPerc", "CAI", "CAI_NREM", "CAI_REM",
                     "AHI_NREM", "AHI_REM", "SpindleDensity_c4-m1", "SpindleFrequency_c4-m1",
                     "SpindleAmplitude_c4-m1", "SpindleDuration_c4-m1"]
SLEEP_COLS = ORIGINAL_7 + NEW_NREM_SPINDLE

PRETTY = dict(ca.__dict__.get("PRETTY_NAME", {})) if hasattr(ca, "PRETTY_NAME") else {}
PRETTY.update({
    "NREMPerc": "NREM %", "REMPerc": "REM %",
    "CAI_NREM": "CAI (NREM)", "CAI_REM": "CAI (REM)",
    "AHI_NREM": "AHI (NREM)", "AHI_REM": "AHI (REM)",
    "SpindleDensity_c4-m1": "Spindle density", "SpindleFrequency_c4-m1": "Spindle frequency",
    "SpindleAmplitude_c4-m1": "Spindle amplitude", "SpindleDuration_c4-m1": "Spindle duration",
})

df = pd.read_csv(ca.CSV_PATH)


def run(OUTCOME):
    X, keep_ids, rep = ca.clean_matrix(df, OUTCOME)
    X = X.rename(columns=lambda c: {
        "N1": "N1", "N2": "N2", "N3": "N3", "R": "R", "Supine": "Supine",
        "RxSupine": "REM × supine", "TimeOfDayRadian": "Time of night",
        "SleepDepth": "Sleep depth (CAISR P(N3))", "HeartRate": "Heart rate", "HRV_SDNN": "HRV (SDNN)",
        "SpO2": "SpO2", "Hist_obstructive_apnea_short": "Obst. apnea hist. (short)",
        "Hist_obstructive_apnea_long": "Obst. apnea hist. (long)",
        "Hist_central_apnea_short": "Central apnea hist. (short)",
        "Hist_central_apnea_long": "Central apnea hist. (long)",
        "Hist_hypopnea_short": "Hypopnea hist. (short)", "Hist_hypopnea_long": "Hypopnea hist. (long)",
        "Hist_arousal_short": "Arousal hist. (short)", "Hist_arousal_long": "Arousal hist. (long)",
        "Hist_spindle_short": "Spindle hist. (short)", "Hist_spindle_long": "Spindle hist. (long)",
    }.get(c, c))

    sleep_df = df.set_index("BDSPPatientID").loc[X.index, SLEEP_COLS].rename(columns=PRETTY)

    feat = pd.concat([X, sleep_df], axis=1)
    feat = feat.loc[:, ~feat.columns.duplicated()]
    feat = feat.loc[:, feat.nunique(dropna=True) > 1]
    print(f"Feature matrix: {feat.shape[0]} rows x {feat.shape[1]} cols "
          f"({len(X.columns)} add-one predictors + {len(ORIGINAL_7)} original clinical sleep metrics + "
          f"{len(NEW_NREM_SPINDLE)} NREM/REM + spindle metrics)")

    corr = feat.corr(method="spearman")
    M = np.nan_to_num(corr.to_numpy(), nan=0.0)

    n_bic = min(5, max(2, M.shape[0] // 8))
    model = SpectralCoclustering(n_clusters=n_bic, random_state=ca.RANDOM_STATE)
    model.fit(M + 1.0)
    order = np.argsort(model.row_labels_)
    Mo = M[np.ix_(order, order)]
    names = [corr.columns[i] for i in order]

    fig, ax = plt.subplots(figsize=(0.22 * len(names) + 3, 0.22 * len(names) + 3))
    im = ax.imshow(Mo, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6)
    ax.set_title(f"{OUTCOME_TITLE.get(OUTCOME, OUTCOME)}: Spearman correlation (add-one predictors + sleep metrics\n"
                 f"+ NREM/REM & spindle metrics), reordered by spectral biclustering", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman rho")
    fig.tight_layout()
    out_dir = ca._ensure("plot5_corr_extended")
    out_png = f"{out_dir}/{OUTCOME}.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_png}")

    # strongest pairs (upper triangle, excluding diagonal)
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], corr.iloc[i, j]))
    pairs_df = pd.DataFrame(pairs, columns=["a", "b", "r"]).dropna()
    pairs_df["abs_r"] = pairs_df["r"].abs()
    top = pairs_df.sort_values("abs_r", ascending=False).head(12)
    out_csv = f"{out_dir}/{OUTCOME}_pairs.csv"
    top.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")
    print("\nTop pairs:")
    for _, row in top.iterrows():
        print(f"  {row['a']} <-> {row['b']}: {row['r']:+.2f}")

    # specifically flag where the NEW NREM/spindle metrics land in the strongest-pairs list
    new_names = set(PRETTY.values())
    print("\nPairs involving NREM/REM or spindle metrics, any strength:")
    nrem_pairs = pairs_df[pairs_df["a"].isin(new_names) | pairs_df["b"].isin(new_names)]
    nrem_pairs = nrem_pairs.sort_values("abs_r", ascending=False).head(15)
    for _, row in nrem_pairs.iterrows():
        print(f"  {row['a']} <-> {row['b']}: {row['r']:+.2f}")

    # numbers quoted in the artifact caption
    import json
    present = feat.notna().astype(int)
    pair_n = present.T.dot(present).to_numpy()
    iu = np.triu_indices(len(cols), 1)
    absr = pairs_df["abs_r"].to_numpy()
    pred = [c for c in X.columns if c in corr.columns]
    P = corr.loc[pred, pred].to_numpy(); ip = np.triu_indices(len(pred), 1)
    get = lambda a, b: round(float(corr.loc[a, b]), 2) if a in corr.columns and b in corr.columns else None
    stats = {
        "outcome": OUTCOME, "n_subjects": int(len(feat)), "n_outlier_removed": len(rep["outlier_subject"]),
        "n_predictors": len(pred), "n_features": int(feat.shape[1]), "min_pair_n": int(pair_n[iu].min()),
        "pct_all_pairs_weak": round(100 * float(np.mean(absr < 0.3))),
        "pct_predictor_pairs_weak": round(100 * float(np.mean(np.abs(P[ip]) < 0.3))),
        "r_AHI_AHI_NREM": get("AHI", "AHI (NREM)"), "r_CAI_CAI_NREM": get("CAI", "CAI (NREM)"),
        "r_AHI_AHI_REM": get("AHI", "AHI (REM)"), "r_CAI_CAI_REM": get("CAI", "CAI (REM)"),
        "r_NREM_REM": get("NREM %", "REM %"),
    }
    with open(f"{out_dir}/{OUTCOME}_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(stats)


for _o in OUTCOMES:
    print('=' * 80, _o)
    run(_o)
