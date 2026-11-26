import numpy as np
import pandas as pd
from pathlib import Path
import pyedflib
import statsmodels.api as sm

# ── Sleep statistics ───────────────────────────────────────────────────────────

def compute_sleep_stats(ann_df, total_sec):
    """
    Compute standard PSG summary statistics from the annotation dataframe.
    All stage durations come directly from annotation durations (typically 30 s each).
    """
    stats = {}

    # ── Sleep staging ──────────────────────────────────────────────────────
    STAGE_LABELS = {"W", "N1", "N2", "N3", "R"}
    stage_anns = ann_df[ann_df["description"].isin(STAGE_LABELS)].sort_values("onset").copy()

    dur = {lbl: stage_anns.loc[stage_anns["description"] == lbl, "duration"].sum()
           for lbl in STAGE_LABELS}

    tst_sec  = dur["N1"] + dur["N2"] + dur["N3"] + dur["R"]
    nrem_sec = dur["N1"] + dur["N2"] + dur["N3"]
    rem_sec  = dur["R"]

    stats["TotalSleepTimeInHours"] = tst_sec / 3600
    stats["N1TimeInMinutes"]       = dur["N1"]  / 60
    stats["N2TimeInMinutes"]       = dur["N2"]  / 60
    stats["N3TimeInMinutes"]       = dur["N3"]  / 60
    stats["NREMTimeInMinutes"]     = nrem_sec   / 60
    stats["REMTimeInMinutes"]      = rem_sec    / 60

    if tst_sec > 0:
        stats["N1Perc"]   = dur["N1"]  / tst_sec * 100
        stats["N2Perc"]   = dur["N2"]  / tst_sec * 100
        stats["N3Perc"]   = dur["N3"]  / tst_sec * 100
        stats["NREMPerc"] = nrem_sec   / tst_sec * 100
        stats["REMPerc"]  = rem_sec    / tst_sec * 100
    else:
        for k in ["N1Perc", "N2Perc", "N3Perc", "NREMPerc", "REMPerc"]:
            stats[k] = np.nan

    # Sleep efficiency = TST / total recording time × 100 %
    stats["SleepEfficiency"] = tst_sec / total_sec * 100 if total_sec > 0 else np.nan

    # Sleep latency = time from recording start to first sleep epoch (any of N1/N2/N3/R)
    sleep_anns = stage_anns[stage_anns["description"].isin({"N1", "N2", "N3", "R"})]
    if len(sleep_anns) > 0:
        sleep_onset = sleep_anns.iloc[0]["onset"]
        stats["SleepLatency"] = sleep_onset / 60   # minutes

        # WASO = total wake time after sleep onset (minutes)
        wake_after = stage_anns[(stage_anns["description"] == "W") &
                                (stage_anns["onset"] >= sleep_onset)]
        stats["WASO"] = wake_after["duration"].sum() / 60
    else:
        stats["SleepLatency"] = np.nan
        stats["WASO"]         = np.nan

    # ── Stage-at-time lookup (binary search) ──────────────────────────────
    s_onsets = stage_anns["onset"].values
    s_ends   = (stage_anns["onset"] + stage_anns["duration"]).values
    s_labels = stage_anns["description"].values

    def stage_of(t):
        idx = np.searchsorted(s_onsets, t, side="right") - 1
        if idx >= 0 and t < s_ends[idx]:
            return s_labels[idx]
        return "unknown"

    def count_in(onsets_arr, stage_set):
        return sum(1 for t in onsets_arr if stage_of(t) in stage_set)

    tst_hr  = tst_sec  / 3600
    nrem_hr = nrem_sec / 3600
    rem_hr  = rem_sec  / 3600

    # ── Respiratory events ─────────────────────────────────────────────────
    oa_on  = ann_df.loc[ann_df["description"] == "Obstructive Apnea", "onset"].values
    ca_on  = ann_df.loc[ann_df["description"] == "Central Apnea",     "onset"].values
    ma_on  = ann_df.loc[ann_df["description"] == "Mixed Apnea",       "onset"].values
    hyp_on = ann_df.loc[ann_df["description"].isin(
                 ["Hypopnea", "Obstructive Hypopnea"]), "onset"].values
    rera_on = ann_df.loc[ann_df["description"] == "RERA", "onset"].values

    all_resp_on = np.concatenate([oa_on, ca_on, ma_on, hyp_on])

    stats["ApneaCount"]    = len(oa_on) + len(ca_on) + len(ma_on)
    stats["HypopneaCount"] = len(hyp_on)
    stats["RERACount"]     = len(rera_on)
    stats["OAI"] = len(oa_on) / tst_hr if tst_hr > 0 else np.nan   # Obstructive Apnea Index
    stats["CAI"] = len(ca_on) / tst_hr if tst_hr > 0 else np.nan   # Central Apnea Index
    stats["AHI"] = len(all_resp_on) / tst_hr if tst_hr > 0 else np.nan

    nrem_resp = count_in(all_resp_on, {"N1", "N2", "N3"})
    rem_resp  = count_in(all_resp_on, {"R"})
    stats["AHI_NREM"] = nrem_resp / nrem_hr if nrem_hr > 0 else np.nan
    stats["AHI_REM"]  = rem_resp  / rem_hr  if rem_hr  > 0 else np.nan

    # ── Arousals ───────────────────────────────────────────────────────────
    ar_on = ann_df.loc[ann_df["description"] == "Arousal", "onset"].values
    stats["ArousalCount"] = len(ar_on)
    stats["ArI"]          = len(ar_on) / tst_hr if tst_hr > 0 else np.nan

    nrem_ar = count_in(ar_on, {"N1", "N2", "N3"})
    rem_ar  = count_in(ar_on, {"R"})
    stats["ArI_NREM"] = nrem_ar / nrem_hr if nrem_hr > 0 else np.nan
    stats["ArI_REM"]  = rem_ar  / rem_hr  if rem_hr  > 0 else np.nan

    # ── Spindles ───────────────────────────────────────────────────────────
    # Annotation format: Spindle_fast@@C3M2  /  Spindle_slow@@C3M2
    # Left/right pairs per region (standard PSG 10-20 derivations).
    SPINDLE_CH = {
        "Frontal":   {"left": "F3M2",  "right": "F4M1"},
        "Central":   {"left": "C3M2",  "right": "C4M1"},
        "Occipital": {"left": "O1M2",  "right": "O2M1"},
    }
    n2n3_min = (dur["N2"] + dur["N3"]) / 60

    for speed in ("fast", "slow"):
        cap = speed.capitalize()
        for region, chs in SPINDLE_CH.items():
            n_left  = (ann_df["description"] == f"Spindle_{speed}@@{chs['left']}").sum()
            n_right = (ann_df["description"] == f"Spindle_{speed}@@{chs['right']}").sum()
            count   = (n_left + n_right) / 2.0
            stats[f"{cap}SpindleCount{region}"]   = count
            stats[f"{cap}SpindleDensity{region}"] = (
                count / n2n3_min if n2n3_min > 0 else np.nan
            )

    # Combined fast+slow spindle counts and densities
    for region in SPINDLE_CH:
        count = (stats.get(f"FastSpindleCount{region}", 0) +
                 stats.get(f"SlowSpindleCount{region}", 0))
        stats[f"SpindleCount{region}"]   = count
        stats[f"SpindleDensity{region}"] = (
            count / n2n3_min if n2n3_min > 0 else np.nan
        )

    return stats

# ── Files ─────────────────────────────────────────────────────────────────────

EDF_FILES = [
    Path("/Users/haileyduan/Documents/Project Folder/I0006-179002241-1.edf"),
    Path("/Users/haileyduan/Documents/Project Folder/I0006-179002591-1.edf"),
    Path("/Users/haileyduan/Documents/Project Folder/I0006-179014790-1.edf"),
    Path("/Users/haileyduan/Documents/Project Folder/S0001-111189075-1 (3).edf"),
    Path("/Users/haileyduan/Documents/Project Folder/S0001-111189359-1 (1).edf"),
    Path("/Users/haileyduan/Documents/Project Folder/S0001-114244692-1.edf"),
    Path("/Users/haileyduan/Documents/Project Folder/S0001-114951737-1.edf"),
    Path("/Users/haileyduan/Documents/Project Folder/S0001-115467178-1.edf"),
    Path("/Users/haileyduan/Documents/Project Folder/S0001-119374314-1.edf"),
    Path("/Users/haileyduan/Documents/Project Folder/S0001-121603266-1.edf"),
]

# ── Settings ──────────────────────────────────────────────────────────────────

BIN_SIZE       = 0.1 # or 1 [second]
#HISTORY_LAGS   = [1, 2, 4, 8, 12, 20]
#AROUSAL_WINDOW = 5
#LIMB_WINDOW    = 5
#CS_BAND        = (0.015, 0.08)
#PB_WINDOW      = 240


# ── Epoch binning ─────────────────────────────────────────────────────────────

def make_outcome(ann_df, total_sec, bin_sec):
    edges   = np.arange(0, total_sec + bin_sec, bin_sec)
    times = (edges[:-1] + edges[1:]) / 2.
    y = np.zeros_like(times)
    target    = ["Hypopnea", "Obstructive Apnea", "Central Apnea", "Mixed Apnea"]
    onsets    = ann_df.loc[ann_df["description"].isin(target), "onset"].values
    y[np.searchsorted(edges, onsets)] = 1
    return y, times


# ── Predictors ────────────────────────────────────────────────────────────────

def feat_stage_3(ann_df, times):
    """3-stage model: Wake (ref), NREM, REM → [stage_NREM, stage_REM]."""
    label_map = {"W": 0, "N1": 1, "N2": 1, "N3": 1, "R": 2}
    codes     = np.zeros(len(times), dtype=int)
    for _, row in ann_df[ann_df["description"].isin(label_map)].sort_values("onset").iterrows():
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        codes[(times >= row["onset"]) & (times < row["onset"] + dur)] = label_map[row["description"]]
    return pd.DataFrame({"NREM": (codes == 1).astype(float),
                         "REM":  (codes == 2).astype(float)})

def feat_stage_5(ann_df, times):
    """5-stage: Wake (ref), N1, N2, N3, REM → [stage_N1, stage_N2, stage_N3, stage_R].
    Drop-one comparison reverts to 3-stage rather than null."""
    label_map = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
    codes     = np.zeros(len(times), dtype=int)
    for _, row in ann_df[ann_df["description"].isin(label_map)].sort_values("onset").iterrows():
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        codes[(times >= row["onset"]) & (times < row["onset"] + dur)] = label_map[row["description"]]
    mat = np.zeros((len(times), 4))
    for j, c in enumerate([1, 2, 3, 4]):
        mat[:, j] = (codes == c)
    return pd.DataFrame(mat, columns=["N1", "N2", "N3", "R"])


# ── GLM fitting and deviance analysis ─────────────────────────────────────────

def deviance_analysis(X_full, y):
    """
    Fit null model (constant predictor), full model, add-one per predictor, and drop-one per predictor.
    % deviance explained at model level = (dev_null − dev_full) / dev_null × 100%
    % deviance explained at predictor level (add one) = (dev_null − dev_one_predictor) / (dev_null - dev_full) × 100%
    % deviance explained at predictor level (remove one) = (dev_drop_one_predictor − dev_full) / (dev_null - dev_full) × 100%
    """

    def _fit(mat):
        Xc = sm.add_constant(mat, has_constant="add")
        return sm.GLM(y, Xc, family=sm.families.Poisson()).fit(maxiter=300, disp=False)

    dev_null = _fit(np.zeros((len(y), 0))).deviance
    dev_full = _fit(X_full.values).deviance
    dev_exp_model = (dev_null - dev_full) / dev_null * 100.

    dev_exp_predictor_add_one = {}
    dev_exp_predictor_drop_one = {}
    for col in X_full.columns:
        dev_ = _fit(X_full[[col]].values).deviance
        dev_exp_predictor_add_one[col] = (dev_null - dev_) / (dev_null - dev_full) * 100
        dev_ = _fit(X_full[[x for x in X_full.columns if x!=col]].values).deviance
        dev_exp_predictor_drop_one[col] = (dev_ - dev_full) / (dev_null - dev_full) * 100

    return dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one


# ── Per-subject pipeline ──────────────────────────────────────────────────────

def run_subject(edf_path):
    sep = "=" * 66
    print(f"\n{sep}")
    print(f"  Subject : {edf_path.name}")
    print(sep)

    print("\n[1] Loading EDF …")
    signals, sig_hdrs, hdr = pyedflib.highlevel.read_edf(str(edf_path))
    ch_names = [x['label'] for x in sig_hdrs]
    ann_df    = pd.DataFrame(hdr['annotations'], columns=['onset', 'duration', 'description'])
    total_sec = len(signals[0])/sig_hdrs[0]['sample_frequency']
    print(f"  Duration : {total_sec/3600:.2f} h  |  Channels : {len(ch_names)}")

    sleep_stats = compute_sleep_stats(ann_df, total_sec)

    print(f"\n[2] Creating {BIN_SIZE}-second epochs …")

    print("\n[3] Identifying respiratory events …")
    y, times = make_outcome(ann_df, total_sec, BIN_SIZE)
    #ahi       = y.sum() / (tst / 3600)

    print(f"\n[5] Extracting predictors  ")
    steps = [
        ("stage_3", feat_stage_3),
        ("stage_5", feat_stage_5),
        ]

    dev_exp_model = {}
    dev_exp_predictor_add_one = {}
    dev_exp_predictor_drop_one = {}
    for name, fn in steps:
        print(f"  {name} …", end=" ", flush=True)
        X_full = fn(ann_df, times)
        print(f"→ {list(X_full.columns)}")
        valid    = ~X_full.isna().any(axis=1)
        X_full = X_full[valid].reset_index(drop=True)
        y      = y[valid]
        print(f"\n  Design matrix : {X_full.shape[0]} epochs × {X_full.shape[1]} features")

        print("\n[6] Fitting models …")
        dev_exp_model[name], dev_exp_predictor_add_one[name], dev_exp_predictor_drop_one[name] = deviance_analysis(X_full, y)

    return dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one, sleep_stats



# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"  {len(EDF_FILES)} subjects")

    rows = []
    for edf_path in EDF_FILES:
        if not edf_path.exists():
            print(f"\n  [SKIP] File not found: {edf_path}")
            continue
        dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one, sleep_stats = run_subject(edf_path)

        print(f"\n[7] Deviance explained : {edf_path.name}")
        row = {"subject": edf_path.name}

        # Sleep statistics columns
        row.update(sleep_stats)
        for name in dev_exp_model:
            print(f"  {name} : model = {dev_exp_model[name]:6.2f}%")
            row[f"{name}_model_dev_exp"] = dev_exp_model[name]
            for col in dev_exp_predictor_add_one[name]:
                add_one  = dev_exp_predictor_add_one[name][col]
                drop_one = dev_exp_predictor_drop_one[name][col]
                print(f"      {col:12s}  add-one = {add_one:7.2f}%   drop-one = {drop_one:7.2f}%")
            for col in dev_exp_predictor_add_one[name]:
                row[f"{name}_{col}_add"] = dev_exp_predictor_add_one[name][col]
            for col in dev_exp_predictor_drop_one[name]:
                row[f"{name}_{col}_drop"] = dev_exp_predictor_drop_one[name][col]
        rows.append(row)

    out_path = "deviance_results.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved {len(rows)} rows to {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
