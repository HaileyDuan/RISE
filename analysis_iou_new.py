"""
analysis_iou_new.py
===================
Accuracy of a per-subject point-process model for apnea/hypopnea, scored with
IoU between the *actual* 1-second apnea trace and the *model-predicted* 1-second
apnea trace, under cross-validation.

Architecture (disk-constrained: the raw files for all subjects do not fit on
this machine, so subjects are streamed):

  PHASE 1  --build   (one subject at a time)
    1. Download the 3 source files for the subject from the BDSP S3 access point
       into a scratch dir:
         - sub-<ID>_ses-<S>.h5                       (signals, stage, spindles)
         - sub-<ID>_ses-<S>_caisr_annotations.csv    (CAISR resp/arousal/plm/P(N3))
         - sub-<ID>_ses-<S>_task-psg_annotations.csv (body position)
    2. Build the annotation frame (get_annot_df, faithful to
       example_iouanalysis_haoqi.get_annot_df) and the full-model design matrix
       via predictors.resolve_step_fn(FULL_STEP).
    3. Build the actual 1-second apnea trace for every target x event-definition:
         - "occupancy": bin overlaps a scored event
         - "onset":     the event onset falls in the bin
    4. Fit the FULL model with forward-chaining (expanding-window) CV that never
       breaks the signal's time order:
         night -> [B1 B2 B3 B4 B5]
         fold 1: train B1            -> predict B2
         fold 2: train B1+B2         -> predict B3
         fold 3: train B1+B2+B3      -> predict B4
         fold 4: train B1+B2+B3+B4   -> predict B5
       The concatenated held-out predictions form the model-predicted probability
       trace (B1 is never predicted -> left NaN).
       Model: firthmodels.adapters.statsmodels.FirthLogit  (Firth-penalised
       logistic GLM for the per-bin conditional intensity).
    5. Save the actual trace + predicted probability trace (+ metadata) to
       iou_new_traces/<subject>.npz, then DELETE the 3 downloaded files.

  PHASE 2  --cv   (from the saved traces only)
    - Grouped K-fold by subject.  For each outer fold, tune the decision
      threshold tau on the training subjects (maximise mean per-subject IoU over
      a fixed grid), then apply tau unchanged to the held-out subjects.
    - Per held-out subject: IoU (over the predicted span), a block-permutation
      null (cut the predicted trace into BLOCK_SEC chunks, permute chunk order,
      recompute IoU vs the unchanged actual trace, N_PERM times), and the
      null-normalised z = (IoU - null_mean) / null_sd.
    - Aggregate: median / IQR of raw IoU and of null-normalised IoU, overall and
      by target and event-definition; plus a pooled (concatenated-trace) IoU.

Outputs
-------
  iou_new_traces/<subject>.npz   per-subject actual + predicted traces
  iou_new_subjects.csv           one row per (subject, target, event_def)
  iou_new_summary.csv            median/IQR table
  iou_new_skipped.csv            subjects dropped in phase 1, with reason

Requires the uv-managed venv:  .venv/bin/python analysis_iou_new.py ...
(firthmodels + neurokit2 need Python >=3.10.)

Usage
-----
  .venv/bin/python analysis_iou_new.py --build --limit 5      # smoke test
  .venv/bin/python analysis_iou_new.py --build                # all subjects (resumable)
  .venv/bin/python analysis_iou_new.py --cv
  .venv/bin/python analysis_iou_new.py --build --cv
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

# Keep each worker single-threaded for BLAS/OpenMP so N parallel subjects don't
# each spawn a full core's worth of math threads and oversubscribe the machine.
# Must be set before numpy / scipy / statsmodels import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp  # noqa: E402
from collections import namedtuple  # noqa: E402

import numpy as np
import pandas as pd
import h5py

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from predictors import BIN_SIZE, resolve_step_fn  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from firthmodels.adapters.statsmodels import FirthLogit  # noqa: E402

# ── Constants ───────────────────────────────────────────────────────────────

TRACE_DIR = PROJECT_DIR / "iou_new_traces"
BP_CACHE_DIR = PROJECT_DIR / "psg_annotations_cache"     # keep the tiny csvs
S3_ACCESS_POINT = (
    "s3://arn:aws:s3:us-east-1:184438910517:accesspoint/"
    "bdsp-credentialed-access-point"
)

# Full joint model — identical to example_iouanalysis_haoqi.run_subject's last step.
FULL_STEP = (
    "stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2"
    "+history_apnea+history_arousal+history_plm+history_spindle(RxSupine)"
)

TARGETS = {
    "apnea_hypopnea":    ["hypopnea", "obstructive apnea", "central apnea", "mixed apnea"],
    "apnea":             ["obstructive apnea", "central apnea", "mixed apnea"],
    "hypopnea":          ["hypopnea"],
    "obstructive_apnea": ["obstructive apnea"],
    "central_apnea":     ["central apnea"],
}
EVENT_DEFS = ["occupancy", "onset"]

N_BLOCKS = 5                 # forward-chaining blocks (=> 4 folds)
MIN_TRAIN_POS = 3           # min positive bins to fit a fold
MIN_EVAL_POS = 3           # min actual-positive bins for a subject to score IoU

N_OUTER = 5                  # phase-2 grouped-by-subject folds (threshold tuning)
THRESHOLD_GRID = np.round(np.arange(0.02, 0.90 + 1e-9, 0.02), 4)

N_PERM = 500
BLOCK_SEC = 300
RNG_SEED = 20260826

CAISR_FS = 200              # CAISR annotation sampling rate (per haoqi)

# ── CAISR / h5 label maps (from example_iouanalysis_haoqi) ──────────────────

_RESP_MAP = {1: "obstructive apnea", 2: "central apnea", 3: "mixed apnea",
             4: "hypopnea", 5: "RERA"}
_STAGE_NUM2TXT = {5: "W", 4: "R", 3: "N1", 2: "N2", 1: "N3"}


# ── Vectorised run-length encoders ─────────────────────────────────────────

def _rle_desc_df(vals, map_num2txt, fs):
    """(onset, duration, description) rows for runs whose value is in the map."""
    vals = np.asarray(vals)
    if len(vals) == 0:
        return pd.DataFrame(columns=["onset", "duration", "description"])
    change = np.flatnonzero(np.diff(vals)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(vals)]])
    rows = [{"onset": s / fs, "duration": (e - s) / fs, "description": map_num2txt[int(vals[s])]}
            for s, e in zip(starts, ends) if int(vals[s]) in map_num2txt]
    return pd.DataFrame(rows, columns=["onset", "duration", "description"])


def _rle_value_df(vals, fs):
    """(onset, duration, value) rows, one per run of an equal value."""
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return pd.DataFrame(columns=["onset", "duration", "value"])
    change = np.flatnonzero(np.diff(vals)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(vals)]])
    return pd.DataFrame({"onset": starts / fs,
                         "duration": (ends - starts) / fs,
                         "value": vals[starts]})


# ── ECG -> HR / HRV  (from example_iouanalysis_haoqi._get_ecg_hr_hrv_df) ────

_EMPTY_VALUE_DF = pd.DataFrame(columns=["onset", "duration", "value"])


def _rolling_sdnn(r_times, signal_len_sec, bin_sec, window_sec=120.0):
    if len(r_times) < 3:
        return _EMPTY_VALUE_DF
    rr = np.diff(r_times)
    rr_end = r_times[1:]
    n_bins = int(signal_len_sec // bin_sec)
    query = np.arange(n_bins) * bin_sec
    idx_hi = np.searchsorted(rr_end, query, side="right")
    idx_lo = np.searchsorted(rr_end, query - window_sec, side="right")
    n = idx_hi - idx_lo
    cumsum = np.concatenate([[0.0], np.cumsum(rr)])
    cumsq = np.concatenate([[0.0], np.cumsum(rr ** 2)])
    s = cumsum[idx_hi] - cumsum[idx_lo]
    sq = cumsq[idx_hi] - cumsq[idx_lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        var = (sq - n * mean ** 2) / (n - 1)
    sdnn_ms = np.sqrt(np.clip(var, 0.0, None)) * 1000.0
    sdnn_ms = np.where((n >= 2) & (query >= window_sec), sdnn_ms, np.nan)
    return pd.DataFrame({"onset": query, "duration": float(bin_sec), "value": sdnn_ms})


def _get_ecg_hr_hrv_df(ecg_signal, fs, bin_sec, hrv_window_sec=120.0):
    import neurokit2 as nk
    ecg_signal = np.asarray(ecg_signal, dtype=float)
    half_window = int(1800 * fs)
    center = len(ecg_signal) // 2
    lo, hi = max(0, center - half_window), min(len(ecg_signal), center + half_window)
    try:
        _, is_inverted = nk.ecg_invert(ecg_signal[lo:hi], sampling_rate=fs)
    except Exception:
        is_inverted = False
    ecg_fixed = (-1.0 * ecg_signal + 2.0 * np.nanmean(ecg_signal)) if is_inverted else ecg_signal

    ecg_cleaned = nk.ecg_clean(ecg_fixed, sampling_rate=fs)
    try:
        _, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs, correct_artifacts=True)
        hr = nk.ecg_rate(info, sampling_rate=fs, desired_length=len(ecg_cleaned))
    except Exception:
        return _EMPTY_VALUE_DF, _EMPTY_VALUE_DF
    if not (30.0 <= np.nanmean(hr) <= 100.0):
        return _EMPTY_VALUE_DF, _EMPTY_VALUE_DF

    bin_samples = int(round(bin_sec * fs))
    n_bins = len(hr) // bin_samples
    if n_bins == 0:
        return _EMPTY_VALUE_DF, _EMPTY_VALUE_DF
    hr_binned = np.nanmean(hr[: n_bins * bin_samples].reshape(n_bins, bin_samples), axis=1)
    annot_hr = pd.DataFrame({"onset": np.arange(n_bins) * bin_sec,
                             "duration": float(bin_sec), "value": hr_binned})
    r_times = info["ECG_R_Peaks"] / fs
    annot_hrv = _rolling_sdnn(r_times, len(ecg_signal) / fs, bin_sec, window_sec=hrv_window_sec)
    return annot_hr, annot_hrv


# ── Body position from the task-psg annotations csv ─────────────────────────

def _body_position_rows(bp_csv, edf_start_time):
    """Port of the body-position branch of example_iouanalysis_haoqi.get_annot_df,
    for the ['epoch','time','duration','event'] annotation-csv layout."""
    annot_bp = pd.read_csv(bp_csv)
    empty = pd.DataFrame(columns=["onset", "duration", "description", "type"])
    if list(annot_bp.columns) == ["epoch", "time", "duration", "event"]:
        annot_bp = annot_bp[["time", "duration", "event"]].rename(
            columns={"time": "onset", "event": "description"})
    elif "StampTimeLocal" in annot_bp.columns and "Text" in annot_bp.columns:
        annot_bp["duration"] = 0
        annot_bp = annot_bp[["StampTimeLocal", "duration", "Text"]].rename(
            columns={"StampTimeLocal": "onset", "Text": "description"})
    else:
        return empty

    annot_bp["description"] = (annot_bp["description"].astype(str)
                               .str.lower().str.strip().str.replace("_", "-"))
    kw = r"(?:supine|back|\bs\b|left|lt|\bl\b|right|rt|\br\b|upright|prone|\bp\b|side|lateral)"
    mask = ((annot_bp["description"].str.len() < 30)
            & annot_bp["description"].str.contains(r"(?:pos|position|body)", regex=True)
            & annot_bp["description"].str.contains(kw, regex=True)
            & ~annot_bp["description"].str.contains(r"(?:apn|mov|req)", regex=True))
    annot_bp = annot_bp[mask].reset_index(drop=True)
    if len(annot_bp) == 0:
        return empty

    val = annot_bp["description"].str.findall(kw).str[-1]
    annot_bp["x"] = ""
    for pat, lab in [(r"(?:supine|back|\bs\b)", "supine"),
                     (r"(?:left|lt|\bl\b|right|rt|\br\b|side|lateral)", "lateral"),
                     (r"upright", "upright"), (r"prone", "prone")]:
        ids = val.str.match(pat)
        if ids.any():
            annot_bp.loc[ids, "x"] = lab
    annot_bp = annot_bp.drop(columns=["description"]).rename(columns={"x": "description"})
    annot_bp = annot_bp[annot_bp["description"] != ""].reset_index(drop=True)

    if not annot_bp["onset"].astype(str).str.match(r"^[-+]?\d*\.?\d+$").all():
        annot_bp["onset"] = pd.to_datetime(annot_bp["onset"]).apply(
            lambda x: x.replace(year=edf_start_time.year, month=edf_start_time.month,
                                day=edf_start_time.day))
        annot_bp["onset"] = (annot_bp["onset"] - edf_start_time).dt.total_seconds()
        annot_bp.loc[annot_bp["onset"] < 0, "onset"] += 86400
    annot_bp["onset"] = annot_bp["onset"].astype(float)
    annot_bp["duration"] = annot_bp["duration"].astype(float)
    annot_bp["type"] = "body_position"
    return annot_bp[["onset", "duration", "description", "type"]]


# ── get_annot_df (from local, already-downloaded files) ─────────────────────

def get_annot_df(caisr_csv, h5_path, bp_csv):
    """Faithful adaptation of example_iouanalysis_haoqi.get_annot_df that reads
    the three source files from disk (they are downloaded by process_subject)."""
    caisr = pd.read_csv(caisr_csv)
    annot_resp = _rle_desc_df(caisr["resp_caisr"].values, _RESP_MAP, CAISR_FS)
    annot_arousal = _rle_desc_df(caisr["arousal_caisr"].values, {1: "arousal"}, CAISR_FS)
    annot_limb = _rle_desc_df(caisr["plm_caisr"].values, {2: "plm"}, CAISR_FS)

    annot_prob_n3 = _rle_value_df(caisr["caisr_prob_n3"].values, CAISR_FS)
    annot_prob_n3 = annot_prob_n3[(annot_prob_n3["value"] >= 0)
                                  & (annot_prob_n3["value"] <= 1)].reset_index(drop=True)
    annot_prob_n3["description"] = "stage_prob_n3"
    del caisr

    with h5py.File(h5_path, "r") as f:
        edf_start_time = pd.to_datetime(str(f.attrs["meas_date"]))
        signal_total_sec = float(f.attrs["duration_sec"])

        st = f["annotations/expert_1/stage"]
        annot_stage = pd.DataFrame({
            "onset": st["starts"][:].astype(float),
            "duration": st["durations"][:].astype(float),
            "description": [_STAGE_NUM2TXT.get(int(x), "?") for x in st["codes"][:]],
        })
        annot_stage = annot_stage[annot_stage.description != "?"].reset_index(drop=True)

        if "features/spindles" in f:
            sp = f["features/spindles"]
            annot_spindle = pd.DataFrame({
                "onset": sp["onset"][:].astype(float),
                "duration": sp["duration"][:].astype(float),
                "description": "spindle",
                "channel": np.array([c.decode() if isinstance(c, bytes) else str(c)
                                     for c in sp["channel"][:]]),
                "frequency": sp["peak_frequency_hz"][:].astype(float),
                "amplitude": sp["amplitude_uv"][:].astype(float),
            }).sort_values("onset").reset_index(drop=True)
            annot_spindle = annot_spindle[(annot_spindle.frequency >= 11)
                                          & (annot_spindle.frequency <= 15)].reset_index(drop=True)
            annot_spindle["onset"] = annot_spindle["onset"] + annot_spindle["duration"] / 4.0
            annot_spindle["duration"] = annot_spindle["duration"] / 2.0
        else:
            annot_spindle = pd.DataFrame(columns=["onset", "duration", "description"])

        def _phys(ds):
            raw = ds[:].astype(np.float64)
            a = dict(ds.attrs)
            return a["phys_min"] + (raw - a["dig_min"]) * (a["phys_max"] - a["phys_min"]) \
                / (a["dig_max"] - a["dig_min"])

        spo2_ds = f["signals/spo2"]
        spo2 = _phys(spo2_ds)
        fs_spo2 = float(spo2_ds.attrs["fs"])
        step = max(1, int(round(fs_spo2)))            # decimate ~1 Hz before RLE
        annot_spo2 = _rle_value_df(np.round(spo2[::step], 1), fs_spo2 / step)
        annot_spo2["description"] = "spo2"

        ecg_ds = f["signals/ecg"]
        ecg_phys = _phys(ecg_ds)
        annot_hr, annot_hrv = _get_ecg_hr_hrv_df(ecg_phys, float(ecg_ds.attrs["fs"]), BIN_SIZE)
        annot_hr["description"] = "heart_rate"
        annot_hrv["description"] = "hrv_sdnn"

    annot_bp = _body_position_rows(bp_csv, edf_start_time)

    annot_stage["type"] = "stage"
    annot_resp["type"] = "resp"
    annot_arousal["type"] = "arousal"
    annot_limb["type"] = "limb"
    annot_spindle["type"] = "spindle"
    annot_prob_n3["type"] = "stage_prob_n3"
    annot_spo2["type"] = "spo2"
    annot_hr["type"] = "heart_rate"
    annot_hrv["type"] = "hrv_sdnn"
    annot_aux = pd.DataFrame([
        {"onset": 0, "duration": signal_total_sec,
         "description": "signal_total_sec", "type": "signal_total_sec"},
        {"onset": 0, "duration": 0,
         "description": edf_start_time.strftime("%Y-%m-%d %H:%M:%S"),
         "type": "edf_start_time"},
    ])
    annot = pd.concat([annot_stage, annot_resp, annot_arousal, annot_limb, annot_spindle,
                       annot_bp, annot_prob_n3, annot_spo2, annot_hr, annot_hrv, annot_aux],
                      axis=0, ignore_index=True)
    for c in ("onset", "duration", "value"):
        if c not in annot:
            annot[c] = np.nan
    return annot, signal_total_sec


# ── Outcome traces ─────────────────────────────────────────────────────────

def make_outcomes(annot, total_sec):
    n_bins = int(total_sec // BIN_SIZE)
    edges = np.arange(n_bins + 1) * BIN_SIZE
    times = edges[:-1] + BIN_SIZE / 2.0

    resp = annot[annot["type"] == "resp"]
    out = {}
    for tname, labels in TARGETS.items():
        ev = resp[resp["description"].isin(labels)]
        onset = ev["onset"].values.astype(float)
        dur = ev["duration"].values.astype(float)
        dur = np.where(dur > 0, dur, BIN_SIZE)

        y_on = np.zeros(n_bins, dtype=np.uint8)
        if len(onset):
            bi = np.clip(np.searchsorted(edges, onset, side="right") - 1, 0, n_bins - 1)
            y_on[bi] = 1
        out[(tname, "onset")] = y_on

        y_oc = np.zeros(n_bins, dtype=np.uint8)
        for s, e in zip(onset, onset + dur):
            i0 = int(np.clip(np.searchsorted(edges, s, side="right") - 1, 0, n_bins - 1))
            i1 = int(np.clip(np.searchsorted(edges, e, side="left"), i0 + 1, n_bins))
            y_oc[i0:i1] = 1
        out[(tname, "occupancy")] = y_oc
    return out, times, n_bins


# ── Design-matrix standardisation + Firth fit ──────────────────────────────

def _binary_mask(X):
    m = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        col = X[:, j]
        u = np.unique(col[~np.isnan(col)])
        m[j] = (len(u) > 0) and np.all(np.isin(u, (0.0, 1.0)))
    return m


def _fit_firth(X_tr, y_tr):
    """Standardise continuous cols on the training rows, add intercept, fit Firth.
    Returns (predict_fn) mapping a raw design block to probabilities, or None."""
    binm = _binary_mask(X_tr)
    mean = np.where(binm, 0.0, np.nanmean(X_tr, axis=0))
    sd = np.where(binm, 1.0, np.nanstd(X_tr, axis=0))
    sd = np.where(sd < 1e-8, 1.0, sd)

    # drop columns that are constant on the training rows (Firth still identified,
    # but they add nothing and can be perfectly collinear with the intercept)
    keep = ~((np.nanstd(X_tr, axis=0) < 1e-10))
    if keep.sum() == 0:
        return None

    def _design(Xraw):
        Z = (Xraw[:, keep] - mean[keep]) / sd[keep]
        return sm.add_constant(Z, has_constant="add")

    try:
        model = FirthLogit(y_tr.astype(float), _design(X_tr)).fit()
    except Exception:
        return None

    def _predict(Xraw):
        try:
            return np.asarray(model.predict(_design(Xraw)), dtype=float)
        except Exception:
            return np.full(len(Xraw), np.nan)

    return _predict


def forward_chain_predict(X, y, n_blocks=N_BLOCKS):
    """Expanding-window CV predicted-probability trace (NaN outside the predicted
    span / on NaN-feature bins)."""
    n = len(y)
    pred = np.full(n, np.nan, dtype=float)
    valid = ~np.isnan(X).any(axis=1)
    bounds = np.linspace(0, n, n_blocks + 1).astype(int)
    for k in range(1, n_blocks):
        tr = np.zeros(n, dtype=bool)
        tr[: bounds[k]] = True
        tr &= valid
        te = np.zeros(n, dtype=bool)
        te[bounds[k]: bounds[k + 1]] = True
        te &= valid
        if tr.sum() < 50 or te.sum() == 0 or int(y[tr].sum()) < MIN_TRAIN_POS:
            continue
        predict_fn = _fit_firth(X[tr], y[tr])
        if predict_fn is None:
            continue
        pred[te] = predict_fn(X[te])
    return pred


# ── S3 download helpers ────────────────────────────────────────────────────

def _s3_cp(key, dest):
    url = f"{S3_ACCESS_POINT}/{key}"
    r = subprocess.run(["aws", "s3", "cp", "--only-show-errors", url, str(dest)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not Path(dest).exists():
        raise RuntimeError(f"aws s3 cp failed for {key}: {r.stderr.strip()[:300]}")


def _s3_keys(site, pid, ses, h5_name, caisr_name):
    base = f"PSG/bids/{site}/sub-{site}{pid}/ses-{ses}/eeg"
    stem = h5_name[:-3]
    return {
        "h5": f"{base}/{h5_name}",
        "caisr": f"{base}/{caisr_name}",
        "bp": f"{base}/{stem}_task-psg_annotations.csv",
    }


# ── Phase 1: per-subject build ─────────────────────────────────────────────

def process_subject(row, keep_files=False):
    # resolve_step_fn returns a closure, which is not picklable for a spawned
    # worker, so each call builds it locally from the module-level FULL_STEP.
    feat_fn = resolve_step_fn(FULL_STEP)
    site, pid, ses = str(row.SiteID), str(row.BDSPPatientID), str(row.SessionID)
    stem = row.H5Path[:-3]
    out_npz = TRACE_DIR / f"{stem}.npz"
    if out_npz.exists():
        return "cached", stem, ""

    keys = _s3_keys(site, pid, ses, row.H5Path, row.CAISRAnnotPath)
    work = Path(tempfile.mkdtemp(prefix="iou_", dir=str(PROJECT_DIR)))
    BP_CACHE_DIR.mkdir(exist_ok=True)
    bp_local = BP_CACHE_DIR / f"{stem}_task-psg_annotations.csv"
    h5_local = work / row.H5Path
    caisr_local = work / row.CAISRAnnotPath
    try:
        t0 = time.time()
        if not bp_local.exists():
            _s3_cp(keys["bp"], bp_local)
        _s3_cp(keys["h5"], h5_local)
        _s3_cp(keys["caisr"], caisr_local)
        dl = time.time() - t0

        annot, total_sec = get_annot_df(caisr_local, h5_local, bp_local)
        outcomes, times, n_bins = make_outcomes(annot, total_sec)
        X = feat_fn(annot, times).reindex(range(n_bins)).astype(np.float64).values

        payload = {
            "subject": np.array(stem), "site": np.array(site),
            "n_bins": np.array(n_bins), "total_sec": np.array(total_sec),
            "block_bounds": np.linspace(0, n_bins, N_BLOCKS + 1).astype(int),
            "feat_cols": np.array(list(feat_fn(annot, times).columns)),
        }
        for (tname, edef), y in outcomes.items():
            pred = forward_chain_predict(X, y, N_BLOCKS)
            payload[f"act__{tname}__{edef}"] = y.astype(np.uint8)
            payload[f"pred__{tname}__{edef}"] = pred.astype(np.float32)
            payload[f"npos__{tname}__{edef}"] = np.array(int(y.sum()))

        TRACE_DIR.mkdir(exist_ok=True)
        np.savez_compressed(out_npz, **payload)
        msg = (f"bins={n_bins} dl={dl:.0f}s "
               f"AH_occ={int(outcomes[('apnea_hypopnea','occupancy')].sum())} "
               f"AH_pred_cov={np.mean(~np.isnan(payload['pred__apnea_hypopnea__occupancy'])):.2f}")
        return "ok", stem, msg
    except Exception as e:  # noqa: BLE001
        return "skip", stem, repr(e)
    finally:
        if not keep_files:
            shutil.rmtree(work, ignore_errors=True)


SubjectRow = namedtuple("SubjectRow",
                        "SiteID BDSPPatientID SessionID H5Path CAISRAnnotPath")


def _process_one(args):
    return process_subject(*args)


def run_build(limit=None, subjects=None, keep_files=False, workers=1):
    master = pd.read_csv(PROJECT_DIR / "mastersheet.csv", dtype=str)
    if subjects:
        master = master[master["H5Path"].str[:-3].isin(subjects)]

    # only hand the pool subjects that still need building (keeps `--limit`
    # meaningful and avoids spinning workers up just to return "cached").
    # Rows are plain namedtuples so they pickle to spawned workers.
    todo = [SubjectRow(r.SiteID, r.BDSPPatientID, r.SessionID, r.H5Path, r.CAISRAnnotPath)
            for r in master.itertuples(index=False)
            if not (TRACE_DIR / f"{r.H5Path[:-3]}.npz").exists()]
    n_cached = len(master) - len(todo)
    if limit:
        todo = todo[:limit]
    print(f"{len(master)} subjects: {n_cached} already cached, {len(todo)} to build, "
          f"{workers} worker(s)", flush=True)
    TRACE_DIR.mkdir(exist_ok=True)
    BP_CACHE_DIR.mkdir(exist_ok=True)

    skipped, n_ok, n_done = [], 0, 0
    tasks = ((r, keep_files) for r in todo)

    if workers <= 1:
        results = (_process_one(t) for t in tasks)
    else:
        # spawn + maxtasksperchild=1: release the ~2 GB CAISR-csv parse
        # footprint back to the OS after every subject.
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(workers, maxtasksperchild=1)
        results = pool.imap_unordered(_process_one, tasks)

    try:
        for status, stem, msg in results:
            if status == "cached":
                continue
            n_done += 1
            if status == "ok":
                n_ok += 1
                print(f"[{n_done}/{len(todo)}] ok   {stem}  {msg}", flush=True)
            else:
                skipped.append((stem, msg))
                print(f"[{n_done}/{len(todo)}] skip {stem}: {msg}", flush=True)
    finally:
        if workers > 1:
            pool.close()
            pool.join()

    if skipped:
        prev = (pd.read_csv(PROJECT_DIR / "iou_new_skipped.csv")
                if (PROJECT_DIR / "iou_new_skipped.csv").exists() else
                pd.DataFrame(columns=["subject", "reason"]))
        pd.concat([prev, pd.DataFrame(skipped, columns=["subject", "reason"])]) \
            .drop_duplicates("subject", keep="last") \
            .to_csv(PROJECT_DIR / "iou_new_skipped.csv", index=False)
    print(f"\nbuild: {n_ok} ok, {len(skipped)} skipped this run")


# ── IoU + block-permutation null ──────────────────────────────────────────

def iou_counts(actual, predicted):
    a = actual.astype(bool)
    p = predicted.astype(bool)
    tp = int(np.sum(a & p))
    fp = int(np.sum(~a & p))
    fn = int(np.sum(a & ~p))
    union = tp + fp + fn
    return tp, fp, fn, (tp / union if union > 0 else np.nan)


def block_permute_null(actual, pred_bin, rng, n_perm=N_PERM, block=BLOCK_SEC):
    n = len(pred_bin)
    if n < 2 * block or actual.sum() == 0:
        return np.nan, np.nan
    nb = int(np.ceil(n / block))
    seg = [pred_bin[i * block: min((i + 1) * block, n)] for i in range(nb)]
    vals = np.empty(n_perm)
    for k in range(n_perm):
        perm = np.concatenate([seg[i] for i in rng.permutation(nb)])
        _, _, _, vals[k] = iou_counts(actual, perm)
    return float(np.nanmean(vals)), float(np.nanstd(vals))


# ── Phase 2: CV over the saved traces ─────────────────────────────────────

def _load_traces():
    recs = []
    for npz in sorted(TRACE_DIR.glob("*.npz")):
        d = np.load(npz, allow_pickle=True)
        recs.append({"subject": str(d["subject"]), "site": str(d["site"]),
                     "path": npz, "data": d})
    return recs


def _subject_iou_at_tau(d, tname, edef, tau):
    """IoU for one subject at threshold tau, over the predicted span only."""
    act = d[f"act__{tname}__{edef}"]
    pred = d[f"pred__{tname}__{edef}"]
    m = ~np.isnan(pred)
    if m.sum() == 0:
        return None
    a, p = act[m], pred[m]
    if int(a.sum()) < MIN_EVAL_POS:
        return None
    return iou_counts(a, (p >= tau).astype(np.uint8)) + (int(a.sum()), int(m.sum()))


def _kfold_by_subject(subjects, k, rng):
    uniq = sorted(set(subjects))
    rng.shuffle(uniq)
    return [set(f) for f in np.array_split(np.array(uniq, dtype=object), k)]


def run_cv(targets, event_defs):
    recs = _load_traces()
    if not recs:
        sys.exit("no traces in iou_new_traces/ — run --build first")
    by_subj = {r["subject"]: r["data"] for r in recs}
    sites = {r["subject"]: r["site"] for r in recs}
    subjects = list(by_subj)
    print(f"{len(subjects)} subjects with saved traces")

    rng = np.random.default_rng(RNG_SEED)
    folds = _kfold_by_subject(subjects, N_OUTER, rng)

    rows = []
    pooled = {}   # (target, edef) -> [ (concat actual, concat pred_bin) ]
    for tname in targets:
        for edef in event_defs:
            pooled[(tname, edef)] = ([], [])
            for fo, test in enumerate(folds):
                train = [s for s in subjects if s not in test]

                # tune tau on training subjects
                grid_scores = np.full(len(THRESHOLD_GRID), -1.0)
                for i, tau in enumerate(THRESHOLD_GRID):
                    vv = []
                    for s in train:
                        r = _subject_iou_at_tau(by_subj[s], tname, edef, tau)
                        if r and not np.isnan(r[3]):
                            vv.append(r[3])
                    if vv:
                        grid_scores[i] = float(np.mean(vv))
                tau = float(THRESHOLD_GRID[int(np.argmax(grid_scores))])

                # apply to held-out subjects
                for s in test:
                    d = by_subj[s]
                    act = d[f"act__{tname}__{edef}"]
                    pred = d[f"pred__{tname}__{edef}"]
                    m = ~np.isnan(pred)
                    if m.sum() == 0 or int(act[m].sum()) < MIN_EVAL_POS:
                        continue
                    a = act[m]
                    pb = (pred[m] >= tau).astype(np.uint8)
                    tp, fp, fn, iou = iou_counts(a, pb)
                    nrng = np.random.default_rng(
                        RNG_SEED + abs(hash((s, tname, edef))) % 100003)
                    nm, nsd = block_permute_null(a, pb, nrng)
                    z = (iou - nm) / nsd if (nsd and nsd > 0 and not np.isnan(iou)) else np.nan
                    rows.append({
                        "subject": s, "site": sites[s], "target": tname,
                        "event_def": edef, "outer_fold": fo, "tau": tau,
                        "n_pred_bins": int(m.sum()), "n_pos_actual": int(a.sum()),
                        "n_pos_pred": int(pb.sum()), "tp": tp, "fp": fp, "fn": fn,
                        "iou": iou, "null_iou_mean": nm, "null_iou_sd": nsd, "iou_z": z,
                    })
                    pooled[(tname, edef)][0].append(a)
                    pooled[(tname, edef)][1].append(pb)
            print(f"  {tname:18s} {edef:9s}  done", flush=True)

    subj_df = pd.DataFrame(rows)
    subj_df.to_csv(PROJECT_DIR / "iou_new_subjects.csv", index=False)

    summ = []
    for edef in event_defs:
        blocks = [(t, subj_df[(subj_df.target == t) & (subj_df.event_def == edef)])
                  for t in targets]
        blocks.append(("ALL", subj_df[subj_df.event_def == edef]))
        for label, d in blocks:
            if not len(d):
                continue
            v, z = d["iou"].dropna(), d["iou_z"].dropna()
            key = (label, edef)
            if key in pooled and pooled[key][0]:
                pa = np.concatenate(pooled[key][0])
                pp = np.concatenate(pooled[key][1])
                pooled_iou = iou_counts(pa, pp)[3]
            else:
                pooled_iou = np.nan
            summ.append({
                "event_def": edef, "target": label, "n_subjects": len(d),
                "n_defined_iou": len(v),
                "iou_median": v.median() if len(v) else np.nan,
                "iou_q25": v.quantile(.25) if len(v) else np.nan,
                "iou_q75": v.quantile(.75) if len(v) else np.nan,
                "iou_mean": v.mean() if len(v) else np.nan,
                "pooled_iou": pooled_iou,
                "iou_z_median": z.median() if len(z) else np.nan,
                "iou_z_q25": z.quantile(.25) if len(z) else np.nan,
                "iou_z_q75": z.quantile(.75) if len(z) else np.nan,
            })
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(PROJECT_DIR / "iou_new_summary.csv", index=False)
    print("\n" + summ_df.to_string(index=False))
    print("\nwrote iou_new_subjects.csv, iou_new_summary.csv")


# ── main ──────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subjects", nargs="+", default=None,
                    help="build: restrict to these h5 stems")
    ap.add_argument("--keep-files", action="store_true",
                    help="build: do NOT delete the downloaded raw files")
    ap.add_argument("--workers", type=int, default=1,
                    help="build: parallel subjects (each peaks ~2-2.5 GB RAM; "
                         "3 is a safe ceiling on a 16 GB machine)")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--event-defs", nargs="+", default=EVENT_DEFS, choices=EVENT_DEFS,
                    dest="event_defs")
    args = ap.parse_args()
    if not args.build and not args.cv:
        args.build = args.cv = True

    if args.build:
        run_build(limit=args.limit,
                  subjects=set(args.subjects) if args.subjects else None,
                  keep_files=args.keep_files, workers=args.workers)
    if args.cv:
        run_cv(args.targets, args.event_defs)


if __name__ == "__main__":
    main()
