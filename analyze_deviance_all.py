#!/usr/bin/env python3
"""
analyze_deviance_all.py

Runs the Poisson GLM deviance analysis on all 10 PSG recordings.

For each subject, fits three models:
  Null model     — constant rate (floor)
  Baseline model — 3-stage sleep (Wake / NREM / REM)
  Full model     — 5-stage + all available EDF predictors

Reports per-predictor % deviance explained relative to the 3-stage baseline.

Two predictors are included only when the recording supports them:
  body_position       — only if a POSITION channel exists
  limb_movement_rate  — only if "Isolated Limb Movement" annotations exist
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")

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

BIN_SIZE       = 30.0
HISTORY_LAGS   = [1, 2, 4, 8, 12, 20]
AROUSAL_WINDOW = 5
LIMB_WINDOW    = 5
CS_BAND        = (0.015, 0.08)
PB_WINDOW      = 240


# ── Data loading ──────────────────────────────────────────────────────────────

def load_edf(path):
    try:
        import mne
    except ImportError:
        sys.exit("MNE-Python not found. Install with:  pip install mne")
    return mne.io.read_raw_edf(str(path), preload=True, verbose=False)

def annotations_to_df(raw):
    return pd.DataFrame([
        {"onset": a["onset"], "duration": a["duration"], "description": a["description"]}
        for a in raw.annotations
    ])


# ── Epoch binning ─────────────────────────────────────────────────────────────

def make_bins(total_sec, bin_sec):
    edges   = np.arange(0, total_sec + bin_sec, bin_sec)
    centers = (edges[:-1] + edges[1:]) / 2
    return edges, centers

def make_outcome(ann_df, edges):
    target    = {"Hypopnea", "Obstructive Apnea", "Central Apnea",
                 "Mixed Apnea", "RERA", "Obstructive Hypopnea"}
    onsets    = ann_df.loc[ann_df["description"].isin(target), "onset"].values
    counts, _ = np.histogram(onsets, bins=edges)
    return (counts > 0).astype(float), onsets


# ── Predictors ────────────────────────────────────────────────────────────────

def feat_stage_3(ann_df, centers):
    """3-stage baseline: Wake (ref), NREM, REM → [stage_NREM, stage_REM]."""
    label_map = {"W": 0, "N1": 1, "N2": 1, "N3": 1, "R": 2}
    codes     = np.zeros(len(centers), dtype=int)
    for _, row in ann_df[ann_df["description"].isin(label_map)].sort_values("onset").iterrows():
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        codes[(centers >= row["onset"]) & (centers < row["onset"] + dur)] = label_map[row["description"]]
    return pd.DataFrame({"stage_NREM": (codes == 1).astype(float),
                         "stage_REM":  (codes == 2).astype(float)})

def feat_stage_5(ann_df, centers):
    """5-stage: Wake (ref), N1, N2, N3, REM → [stage_N1, stage_N2, stage_N3, stage_R].
    Drop-one comparison reverts to 3-stage rather than null."""
    label_map = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
    codes     = np.zeros(len(centers), dtype=int)
    for _, row in ann_df[ann_df["description"].isin(label_map)].sort_values("onset").iterrows():
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        codes[(centers >= row["onset"]) & (centers < row["onset"] + dur)] = label_map[row["description"]]
    mat = np.zeros((len(centers), 4))
    for j, c in enumerate([1, 2, 3, 4]):
        mat[:, j] = (codes == c)
    return pd.DataFrame(mat, columns=["stage_N1", "stage_N2", "stage_N3", "stage_R"])

def feat_spo2(raw, centers):
    """SpO2 epoch mean — z-scored."""
    idx = raw.ch_names.index("SPO2")
    data, times = raw[idx]; data = data.flatten(); half = BIN_SIZE / 2
    vals = np.array([np.mean(data[_sl(times, c-half, c+half)]) for c in centers])
    return pd.DataFrame({"spo2": _z(vals)})

def feat_position(raw, centers):
    """Body position — z-scored. Included only when POSITION channel exists."""
    idx = raw.ch_names.index("POSITION")
    data, times = raw[idx]; data = data.flatten()
    f = interp1d(times, data, kind="nearest",
                 bounds_error=False, fill_value=(data[0], data[-1]))
    return pd.DataFrame({"position": _z(f(centers))})

def feat_slow_osc_power(raw, centers):
    """EEG slow-oscillation power (0.5–2 Hz) from C3M2 — log z-scored."""
    idx = raw.ch_names.index("C3M2")
    data, times = raw[idx]; data = data.flatten()
    b, a = signal.butter(4, [0.5, 2.0], btype="band", fs=raw.info["sfreq"])
    filt = signal.filtfilt(b, a, data); half = BIN_SIZE / 2
    sop  = np.array([np.mean(filt[_sl(times, c-half, c+half)]**2) for c in centers])
    return pd.DataFrame({"slow_osc_power": _z(np.log1p(sop))})

def feat_apnea_history(y, lags=HISTORY_LAGS):
    """Lagged apnea counts — temporal clustering. Prefix sums, no lookahead."""
    cs  = np.concatenate([[0], np.cumsum(y)])
    mat = np.zeros((len(y), len(lags)))
    for j, lag in enumerate(lags):
        for i in range(len(y)):
            mat[i, j] = cs[i] - cs[max(0, i - lag)]
    return pd.DataFrame(mat, columns=[f"hist_lag{l}" for l in lags])

def feat_chin_emg(raw, centers):
    """Chin EMG RMS — z-scored. Returns zeros if CHIN channel absent."""
    if "CHIN" not in raw.ch_names:
        return pd.DataFrame({"chin_emg": np.zeros(len(centers))})
    idx = raw.ch_names.index("CHIN")
    data, times = raw[idx]; data = data.flatten(); half = BIN_SIZE / 2
    rms = np.array([np.sqrt(np.mean(data[_sl(times, c-half, c+half)]**2)) for c in centers])
    return pd.DataFrame({"chin_emg": _z(rms)})

def feat_arousal_rate(ann_df, edges):
    """Rolling arousal count — preceding 2.5 min, z-scored."""
    onsets    = ann_df.loc[ann_df["description"] == "Arousal", "onset"].values
    counts, _ = np.histogram(onsets, bins=edges)
    cs        = np.concatenate([[0], np.cumsum(counts)])
    rate      = np.array([cs[i] - cs[max(0, i-AROUSAL_WINDOW)] for i in range(len(counts))], float)
    return pd.DataFrame({"arousal_rate": _z(rate)})

def feat_limb_movement_rate(ann_df, edges):
    """Rolling limb movement count — preceding 2.5 min, z-scored.
    Included only when Isolated Limb Movement annotations exist."""
    target    = {"Isolated Limb Movement", "PLM", "Leg Movement", "PLMS"}
    onsets    = ann_df.loc[ann_df["description"].isin(target), "onset"].values
    counts, _ = np.histogram(onsets, bins=edges)
    cs        = np.concatenate([[0], np.cumsum(counts)])
    rate      = np.array([cs[i] - cs[max(0, i-LIMB_WINDOW)] for i in range(len(counts))], float)
    return pd.DataFrame({"limb_movement_rate": _z(rate)})

def feat_heart_rate(raw, centers):
    """Heart rate from ECG R-peaks — z-scored. Returns zeros if ECG absent."""
    if "ECG" not in raw.ch_names:
        return pd.DataFrame({"heart_rate": np.zeros(len(centers))})
    idx = raw.ch_names.index("ECG")
    data, times = raw[idx]; data = data.flatten(); sfreq = raw.info["sfreq"]
    b, a = signal.butter(4, [5.0, 15.0], btype="band", fs=sfreq)
    sq   = signal.filtfilt(b, a, data) ** 2
    peaks, _ = signal.find_peaks(sq, distance=int(0.35 * sfreq), height=np.percentile(sq, 90))
    if len(peaks) < 10:
        return pd.DataFrame({"heart_rate": np.zeros(len(centers))})
    rr = np.diff(times[peaks]); hr = 60.0 / rr; ht = times[peaks[1:]]
    ok = (hr >= 30) & (hr <= 200); hr, ht = hr[ok], ht[ok]
    if len(hr) < 5:
        return pd.DataFrame({"heart_rate": np.zeros(len(centers))})
    f = interp1d(ht, hr, kind="linear", bounds_error=False, fill_value=(hr[0], hr[-1]))
    return pd.DataFrame({"heart_rate": _z(f(centers))})

def feat_periodic_breathing(raw, centers):
    """Cheyne-Stokes band power (0.015–0.08 Hz) — log z-scored. 4-min Welch PSD on PTAF."""
    ch   = "PTAF" if "PTAF" in raw.ch_names else "AIRFLOW"
    idx  = raw.ch_names.index(ch)
    data, times = raw[idx]; data = data.flatten()
    sfreq = raw.info["sfreq"]; half = PB_WINDOW / 2; lo, hi = CS_BAND
    pb = np.zeros(len(centers))
    for i, c in enumerate(centers):
        seg = data[_sl(times, c-half, c+half)]
        if len(seg) < 64:
            continue
        ds = max(1, int(sfreq / 2.0)); seg_ds = seg[::ds]; fs_ds = sfreq / ds
        freqs, psd = signal.welch(seg_ds, fs=fs_ds, nperseg=min(len(seg_ds), 256))
        m = (freqs >= lo) & (freqs <= hi)
        if m.any():
            pb[i] = np.trapezoid(psd[m], freqs[m])
    return pd.DataFrame({"periodic_breathing": _z(np.log1p(pb))})

def feat_time_of_night(centers, total_sec):
    """Normalized time 0→1. Captures circadian trends in apnea risk."""
    return pd.DataFrame({"time_of_night": centers / total_sec})


# ── Utilities ─────────────────────────────────────────────────────────────────

def _sl(times, t0, t1):
    return np.where((times >= t0) & (times < t1))[0]

def _z(x):
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


# ── GLM fitting and deviance analysis ─────────────────────────────────────────

def deviance_analysis(X_full_df, X_baseline_df, y, col_groups):
    """
    Fit null, 3-stage baseline, full model, then drop-one per predictor.

    % deviance explained = (dev_drop − dev_full) / dev_baseline × 100%

    stage_5 special case: drop-one reverts to 3-stage, not null.
    """
    import statsmodels.api as sm

    def _fit(mat):
        Xc = sm.add_constant(mat, has_constant="add")
        return sm.GLM(y, Xc, family=sm.families.Poisson()).fit(maxiter=300, disp=False)

    null_res     = _fit(np.zeros((len(y), 1)))
    baseline_res = _fit(X_baseline_df.values)
    full_res     = _fit(X_full_df.values)
    dev_baseline = baseline_res.deviance
    dev_full     = full_res.deviance
    all_cols     = list(X_full_df.columns)
    per_pred     = {}

    for name, cols in col_groups.items():
        if name == "stage_5":
            other = [c for c in all_cols if c not in col_groups["stage_5"]]
            red   = _fit(pd.concat([X_baseline_df, X_full_df[other]], axis=1).values)
        else:
            rest = [c for c in all_cols if c not in cols]
            if not rest:
                per_pred[name] = dict(dev_drop=np.nan, dev_reduction=np.nan, pct=np.nan)
                continue
            red = _fit(X_full_df[rest].values)
        dr = red.deviance - dev_full
        per_pred[name] = dict(
            dev_drop=red.deviance, dev_reduction=dr,
            pct=100.0 * dr / dev_baseline if dev_baseline > 0 else 0.0,
        )

    return dict(
        dev_null=null_res.deviance, dev_baseline=dev_baseline, dev_full=dev_full,
        null_res=null_res, baseline_res=baseline_res, full_res=full_res,
        per_pred=per_pred,
    )

def accuracy(result, y):
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, result.fittedvalues) if 0 < y.sum() < len(y) else float("nan")
    return auc, 1.0 - result.deviance / result.null_deviance


# ── Per-subject pipeline ──────────────────────────────────────────────────────

def run_subject(edf_path):
    sep = "=" * 66
    print(f"\n{sep}")
    print(f"  Subject : {edf_path.name}")
    print(sep)

    print("\n[1] Loading EDF …")
    raw       = load_edf(edf_path)
    ann_df    = annotations_to_df(raw)
    total_sec = raw.times[-1]
    print(f"  Duration : {total_sec/3600:.2f} h  |  Channels : {len(raw.ch_names)}")

    print(f"\n[2] Creating {BIN_SIZE:.0f}-second epochs …")
    edges, centers = make_bins(total_sec, BIN_SIZE)
    print(f"  Total epochs : {len(centers)}")

    print("\n[3] Identifying respiratory events …")
    y, onsets = make_outcome(ann_df, edges)
    ahi       = len(onsets) / (total_sec / 3600)
    print(f"  Events : {len(onsets)}  (AHI = {ahi:.1f}/hr)")
    print(f"  Event epochs : {int(y.sum())} / {len(centers)}  ({100*y.mean():.1f}%)")

    print("\n[4] Building 3-stage baseline …")
    df_3stage = feat_stage_3(ann_df, centers)

    # Detect which optional predictors this recording supports.
    has_position = "POSITION" in raw.ch_names
    limb_target  = {"Isolated Limb Movement", "PLM", "Leg Movement", "PLMS"}
    has_limb     = ann_df["description"].isin(limb_target).any()

    print(f"\n[5] Extracting predictors  "
          f"(position={'yes' if has_position else 'no'}, "
          f"limb={'yes' if has_limb else 'no'}) …")

    steps = [("stage_5",            lambda: feat_stage_5(ann_df, centers))]
    steps += [("spo2",              lambda: feat_spo2(raw, centers))]
    if has_position:
        steps += [("body_position", lambda: feat_position(raw, centers))]
    steps += [
        ("slow_osc_power",     lambda: feat_slow_osc_power(raw, centers)),
        ("apnea_history",      lambda: feat_apnea_history(y)),
        ("chin_emg",           lambda: feat_chin_emg(raw, centers)),
        ("arousal_rate",       lambda: feat_arousal_rate(ann_df, edges)),
    ]
    if has_limb:
        steps += [("limb_movement_rate", lambda: feat_limb_movement_rate(ann_df, edges))]
    steps += [
        ("heart_rate",         lambda: feat_heart_rate(raw, centers)),
        ("periodic_breathing", lambda: feat_periodic_breathing(raw, centers)),
        ("time_of_night",      lambda: feat_time_of_night(centers, total_sec)),
    ]

    feat_dfs, col_groups = {}, {}
    for name, fn in steps:
        print(f"  {name} …", end=" ", flush=True)
        df = fn()
        feat_dfs[name]   = df
        col_groups[name] = list(df.columns)
        print(f"→ {list(df.columns)}")

    X_full   = pd.concat([feat_dfs[k] for k in feat_dfs], axis=1)
    valid    = ~X_full.isna().any(axis=1)
    X_full_v = X_full[valid].reset_index(drop=True)
    X_base_v = df_3stage[valid].reset_index(drop=True)
    y_v      = y[valid]
    print(f"\n  Design matrix : {X_full_v.shape[0]} epochs × {X_full_v.shape[1]} features")

    print("\n[6] Fitting models …")
    res = deviance_analysis(X_full_v, X_base_v, y_v, col_groups)

    auc_null,     pr2_null     = accuracy(res["null_res"],     y_v)
    auc_baseline, pr2_baseline = accuracy(res["baseline_res"], y_v)
    auc_full,     pr2_full     = accuracy(res["full_res"],     y_v)

    print(f"\n{'─'*66}\n  MODEL COMPARISON\n{'─'*66}")
    print(f"  {'Model':<35} {'Deviance':>10}  {'AUC':>6}  {'pR²':>6}")
    print(f"  {'─'*63}")
    print(f"  {'Null (constant rate)':<35} {res['dev_null']:>10.2f}  {auc_null:>6.3f}  {pr2_null:>6.3f}")
    print(f"  {'3-stage baseline (W/NREM/REM)':<35} {res['dev_baseline']:>10.2f}  {auc_baseline:>6.3f}  {pr2_baseline:>6.3f}")
    print(f"  {'Full (5-stage + EDF predictors)':<35} {res['dev_full']:>10.2f}  {auc_full:>6.3f}  {pr2_full:>6.3f}")

    total_gain = res["dev_baseline"] - res["dev_full"]
    pct_gain   = 100.0 * total_gain / res["dev_baseline"]
    print(f"\n  Full model reduces baseline deviance by {total_gain:.2f}  ({pct_gain:.1f}%)")

    print(f"\n{'─'*66}\n  DEVIANCE EXPLAINED PER PREDICTOR  (% of 3-stage baseline)\n{'─'*66}")
    print(f"  {'Predictor':<25} {'Dev. reduction':>15}  {'% of baseline':>15}")
    print(f"  {'─'*59}")
    sorted_pp = sorted(
        res["per_pred"].items(),
        key=lambda kv: kv[1]["pct"] if not np.isnan(kv[1]["pct"]) else -1,
        reverse=True,
    )
    for name, v in sorted_pp:
        bar = "█" * max(0, int(v["pct"] / 0.5)) if not np.isnan(v["pct"]) else ""
        print(f"  {name:<25} {v['dev_reduction']:>15.2f}  {v['pct']:>14.1f}%  {bar}")

    print(f"\n{sep}\n  SUMMARY  —  {edf_path.name}\n{sep}")
    print(f"  Duration  : {total_sec/3600:.2f} h  |  {valid.sum()} epochs × {BIN_SIZE:.0f} s")
    print(f"  AHI       : {ahi:.1f}/hr")
    print(f"  Null dev  : {res['dev_null']:.2f}")
    print(f"  Baseline  : {res['dev_baseline']:.2f}  (AUC={auc_baseline:.3f}, pR²={pr2_baseline:.3f})")
    print(f"  Full      : {res['dev_full']:.2f}  (AUC={auc_full:.3f}, pR²={pr2_full:.3f})")
    print(f"  Gain      : {pct_gain:.1f}%")
    print("\n  Predictor ranking:")
    for name, v in sorted_pp:
        bar = "█" * max(0, int(v["pct"] / 0.5)) if not np.isnan(v["pct"]) else ""
        print(f"    {name:<25}  {v['pct']:5.1f}%  {bar}")
    print(sep)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 66)
    print("  Deviance Analysis — 5-stage + EDF predictors vs 3-stage baseline")
    print(f"  {len(EDF_FILES)} subjects")
    print("=" * 66)

    for edf_path in EDF_FILES:
        if not edf_path.exists():
            print(f"\n  [SKIP] File not found: {edf_path}")
            continue
        run_subject(edf_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
