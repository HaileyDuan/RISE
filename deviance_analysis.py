from unittest import signals
import json
import io
import os
import zipfile
import multiprocessing as mp
import numpy as np
import pandas as pd
from pathlib import Path
import h5py
import mne
import statsmodels.api as sm
from scipy.signal import find_peaks

# ── Files ─────────────────────────────────────────────────────────────────────
# Every subject is a pair of .h5-format files (both files are the identical
# bundled signals + expert_1 annotations + features/spindles export -- the
# "_caisr_annotations.csv.zip" member unzips to an exact byte-for-byte copy of
# the paired .h5, just misnamed with a .csv extension by the export
# pipeline): spindles + sleep stage are read from the plain .h5, arousal +
# respiratory (apnea) + limb-movement events are read from the zipped csv
# (read straight out of the .zip in memory -- see load_csv_arousal_apnea_limb
# -- rather than extracted to disk, since a fully-extracted batch would
# roughly double its own size on disk). No EDFs are used anywhere in this
# pipeline.
#
# BATCH_NAME picks which sibling folder of .h5/.csv.zip pairs to run (e.g.
# "batch1", "batch2", ...) and, together with it, which results file to
# checkpoint to -- overridable via the DEVIANCE_BATCH env var so a second
# `python3 deviance_analysis.py` invocation can run a different batch
# concurrently without clobbering an already-running invocation's output
# file (each process reads env vars once at import time, so an
# already-running process is unaffected by this file being edited or by a
# new process's environment).
BATCH_NAME = os.environ.get("DEVIANCE_BATCH", "batch1")
BATCH1_DIR = Path(f"/Users/haileyduan/Documents/Project Folder/{BATCH_NAME}")

DATA_FILES = sorted(
    (h5_path, h5_path.with_name(h5_path.stem + "_caisr_annotations.csv.zip"))
    for h5_path in BATCH1_DIR.glob("*.h5")
    if h5_path.with_name(h5_path.stem + "_caisr_annotations.csv.zip").exists()
)

# ── Settings ──────────────────────────────────────────────────────────────────

BIN_SIZE       = 0.1 # or 1 [second]
#HISTORY_LAGS   = [1, 2, 4, 8, 12, 20]

EPOCH_SEC        = 30.0   # AASM staging epoch length used in the hypnogram annotations
STAGE_LABELS     = ["W", "N1", "N2", "N3", "R"]
# "Apnea (unspecified)" only ever appears from the h5 resp_4 event stream (its
# 4pct-rule scoring doesn't always assign an apnea subtype); EDF annotations
# never produce this string, so adding it here is a no-op for EDF subjects.
APNEA_LABELS     = ["Hypopnea", "Obstructive Apnea", "Central Apnea", "Mixed Apnea", "Apnea (unspecified)"]  # all respiratory events (outcome / apnea-history predictor)
APNEA_ONLY_LABELS = ["Obstructive Apnea", "Central Apnea", "Mixed Apnea", "Apnea (unspecified)"]              # apneas only, excludes Hypopnea (used for AHI's ApneaCount)
SHORT_DELAY_SEC  = 15.0   # no-lookahead buffer for SpO2_baseline (see feat_spo2_baseline)

# annotations/expert_1/limb's event_map, all non-"No Event" labels -- the
# scored limb-movement events (outcome-agnostic here, used only as the
# limb-history predictor's qualifying event set, see feat_limb_history).
LIMB_LABELS = [
    "Limb Movement", "Periodic Limb Movement (PLM)", "Left Leg", "Right Leg",
    "Left Leg Flex", "Right Leg Flex", "Both Legs", "Left Leg with Arousal",
    "Right Leg with Arousal", "Generic Movement",
    "Left Foot Pointing Flexing", "Right Foot Pointing Flexing",
]

# Spline-history windows (see `_event_history` / `_cardinal_spline_basis`):
# domain length of the "time since last event" curve, short/fast-dynamics
# vs. long/infraslow-dynamics, mirroring Chen et al. (PNAS 2025)'s two
# history-model extents (short-term <15 s in their Fig. 2A; extended to
# 90 s for infraslow clustering in their Fig. 2B).
SHORT_HISTORY_WINDOW_SEC = 15.0
LONG_HISTORY_WINDOW_SEC  = 90.0
HISTORY_N_KNOTS  = 8      # cardinal-spline knots per history curve (paper's exact count is in its SI Appendix, not reproduced here)
HISTORY_TENSION  = 0.5    # cardinal-spline tension (0.5 = Catmull-Rom)
RIDGE_ALPHA      = 1e-3   # fallback ridge penalty when a spline-history design is ill-conditioned (see deviance_analysis._fit)

# "Settings" predictor group (body position, arousal/muscle/limb, HR/HRV,
# breathing pattern, timing) — see the "Settings predictors" section below.
MUSCLE_BAND      = (10.0, 100.0)  # chin/limb surface-EMG activity band [Hz]
ECG_BAND         = (5.0, 40.0)    # QRS band-pass for the simple R-peak detector [Hz]
BREATH_BAND      = (0.1, 0.5)     # single-breath carrier band, 2-10 s/breath [Hz]
CS_BAND          = (0.015, 0.08)  # Cheyne-Stokes / periodic-breathing waxing-waning band, ~12.5-67 s cycle [Hz]
PB_WINDOW        = 240.0          # trailing window for periodic-breathing power [s] (needs several CS_BAND cycles)
BASELINE_WINDOW_SEC = 120.0       # trailing window for "baseline" (recent-ceiling) SpO2 [s]
HRV_MIN_BEATS    = 10             # trailing beats used for the rolling RMSSD (HRV) estimate
BREATH_CV_WINDOW = 6              # trailing breaths used for the breath-to-breath instability CV
SPINDLE_REGIONS  = {
    "Frontal":   ("F3M2", "F4M1"),
    "Central":   ("C3M2", "C4M1"),
    "Occipital": ("O1M2", "O2M1"),
}

# h5's features/spindles table gives a continuous peak_frequency_hz per
# detected spindle instead of a scorer's fast/slow label; 13 Hz is the
# standard slow (~9-13 Hz, frontally predominant)/fast (~13-16 Hz,
# centro-parietally predominant) split used in the spindle literature — not
# something this file's own data can tell us, just a documented convention.
SPINDLE_FAST_SLOW_CUTOFF_HZ = 13.0


# ── .h5 loader ─────────────────────────────────────────────────────────────────
# Bundles signals + `annotations/expert_1/{stage,arousal,resp_4}` + a
# precomputed `features/spindles` table into one file, in place of an EDF's
# raw channels alongside a separate scored-annotation stream. This loader
# reshapes an .h5 file into the exact (signals, sig_hdrs, ann_df, total_sec)
# shape `pyedflib.highlevel.read_edf` produces for EDFs, so every feat_*
# predictor and deviance_analysis() below runs unchanged on either format.

# EDF-style channel name -> h5 dataset name(s) under `signals/`. Two-tuples
# are bipolar derivations (a - b) for channels the h5 only stores as split
# +/- inputs; feat_* functions look these EDF-style names up via
# `ch_names.index(...)`, same as they do for a real EDF's header labels.
H5_CHANNEL_ALIASES = {
    "C3M2":     ("c3-m2",),
    "C4M1":     ("c4-m1",),
    "F3M2":     ("f3-m2",),
    "F4M1":     ("f4-m1",),
    "O1M2":     ("o1-m2",),
    "O2M1":     ("o2-m1",),
    "ECG":      ("ecg",),
    "SPO2":     ("spo2",),
    "PTAF":     ("ptaf",),
    "CHIN":     ("chin1-chin2",),   # already the bipolar chin-EMG derivation
    "LLEG":     ("lleg+", "lleg-"), # h5 only stores the split +/- inputs
    "RLEG":     ("rleg+", "rleg-"),
    "POSITION": ("position",),
}

# Below this phys_max - phys_min span, a channel's EDF-style linear physical
# scaling is degenerate (e.g. h5's `position` channel: phys range ~1e-5 wide
# stretched across the full int16 digital range) -- applying it would
# collapse every distinct raw code to ~the same float. Such a channel is a
# discrete code, not a real physical measurement, so its raw digital values
# are used directly instead (matches how POSITION's manufacturer-specific
# numeric code is already treated for EDFs in `feat_position`).
DEGENERATE_PHYS_RANGE_EPS = 0.01

# annotations/expert_1/resp_4's event_map has separate Obstructive/Central/
# Mixed Hypopnea codes plus a generic "Hypopnea (unspecified)" (the 4pct-only
# scoring rule this file uses doesn't always assign a subtype) -- all four
# collapse onto the same "Hypopnea" string the EDF pipeline's outcome/metrics
# already key on. "Obstructive Apnea"/"Central Apnea"/"Mixed Apnea"/
# "Apnea (unspecified)"/"RERA" pass through unchanged (see APNEA_LABELS).
RESP4_LABEL_MAP = {
    "Obstructive Hypopnea":    "Hypopnea",
    "Central Hypopnea":       "Hypopnea",
    "Mixed Hypopnea":         "Hypopnea",
    "Hypopnea (unspecified)": "Hypopnea",
}


def _h5_read_channel(sig_group, name):
    """Read one `signals/<name>` dataset as a physical-unit trace, using its
    dig_min/dig_max/phys_min/phys_max attrs (same EDF-style linear scaling
    pyedflib applies internally) -- unless that scaling is degenerate (see
    DEGENERATE_PHYS_RANGE_EPS), in which case the raw digital codes are
    returned as-is.
    """
    ds = sig_group[name]
    raw = ds[:].astype(np.float64)
    phys_min, phys_max = float(ds.attrs["phys_min"]), float(ds.attrs["phys_max"])
    if (phys_max - phys_min) < DEGENERATE_PHYS_RANGE_EPS:
        return raw
    dig_min, dig_max = float(ds.attrs["dig_min"]), float(ds.attrs["dig_max"])
    return phys_min + (raw - dig_min) * (phys_max - phys_min) / (dig_max - dig_min)


def _h5_event_table(ann_group, name):
    """Read one `annotations/expert_1/<name>` event table, decoding its
    `codes` through the group's own JSON `event_map` attr into the text
    descriptions the rest of this pipeline (STAGE_LABELS, APNEA_LABELS,
    "Arousal", ...) already expects.
    """
    grp = ann_group[name]
    event_map = json.loads(grp.attrs["event_map"])
    codes = grp["codes"][:]
    labels = [event_map.get(str(c), f"Unknown_{c}") for c in codes]
    return pd.DataFrame({
        "onset":       grp["starts"][:].astype(float),
        "duration":    grp["durations"][:].astype(float),
        "description": labels,
    })


def load_h5_signals_stage_spindles(h5_path):
    """
    Load the signal traces, sleep-stage annotations, and spindle features for
    one subject/session from its plain .h5 file -- the "spindle and sleep
    stages from the h5 file" half of this pipeline's two-file-per-subject
    design (see the DATA_FILES comment).

    Returns:
      - signals / sig_hdrs: aliased channel traces + {"label", "sample_frequency"}
        headers, built via H5_CHANNEL_ALIASES (missing channels are simply
        omitted -- feat_* functions that guard on channel presence, e.g.
        feat_position, already tolerate that).
      - stage_df: onset/duration/description rows from the stage event table
        (event_map-decoded), remapped onto STAGE_LABELS.
      - spindle_df: features/spindles turned into Spindle_fast@@CHANNEL /
        Spindle_slow@@CHANNEL onset/duration/description rows on the
        SPINDLE_FAST_SLOW_CUTOFF_HZ split -- the vocabulary `feat_so_power`'s
        neighbors and `compute_sleep_metrics` already key on.
      - total_sec: recording duration, from the file's own `duration_sec` attr.
    """
    with h5py.File(h5_path, "r") as f:
        sig_group = f["signals"]
        available = set(sig_group.keys())

        signals, sig_hdrs = [], []
        for edf_name, candidates in H5_CHANNEL_ALIASES.items():
            if not set(candidates).issubset(available):
                continue
            fs = float(sig_group[candidates[0]].attrs["fs"])
            trace = _h5_read_channel(sig_group, candidates[0])
            if len(candidates) == 2:
                trace = trace - _h5_read_channel(sig_group, candidates[1])
            signals.append(trace)
            sig_hdrs.append({"label": edf_name, "sample_frequency": fs})

        ann_group = f["annotations/expert_1"]

        stage_df = _h5_event_table(ann_group, "stage")
        stage_df["description"] = stage_df["description"].replace(
            {"Wake": "W", "REM": "R"})  # N1/N2/N3 already match STAGE_LABELS

        # A handful of subjects' .h5 files have no `features/spindles` group at
        # all (export-time variation, same tolerance every feat_* missing-
        # channel case below already applies) -- previously this raised
        # `KeyError('Unable to open object (component not found)')` and
        # skipped the whole subject, even though its signals/stage/arousal/
        # apnea/limb data were all otherwise usable. An empty spindle_df
        # just means SPINDLE_REGIONS' counts/densities come out as 0 for
        # this subject (see _region_spindle_count), same as a real all-zero
        # spindle night.
        if "features/spindles" in f:
            sp = f["features/spindles"]
            sp_channel = np.array([c.decode("utf-8") if isinstance(c, bytes) else c
                                    for c in sp["channel"][:]])
            sp_kind = np.where(sp["peak_frequency_hz"][:] >= SPINDLE_FAST_SLOW_CUTOFF_HZ,
                               "fast", "slow")
            spindle_df = pd.DataFrame({
                "onset":       sp["onset"][:].astype(float),
                "duration":    sp["duration"][:].astype(float),
                "description": [f"Spindle_{k}@@{c.upper().replace('-', '')}"
                                 for k, c in zip(sp_kind, sp_channel)],
            })
        else:
            spindle_df = pd.DataFrame(columns=["onset", "duration", "description"])

        total_sec = float(f.attrs["duration_sec"])

    return signals, sig_hdrs, stage_df, spindle_df, total_sec


def load_csv_arousal_apnea_limb(csv_path):
    """
    Load the arousal, respiratory (apnea/hypopnea), and limb-movement scored
    events for one subject/session from its "_caisr_annotations.csv.zip"
    file -- the "arousal/apnea/limb from the csv file" half of this
    pipeline's two-file-per-subject design (see the DATA_FILES comment).
    Despite the .csv name/extension, the single member this zip contains is
    the exact same .h5 container format as the plain .h5 (confirmed
    byte-identical for every subject in this batch), so once unzipped it's
    read with h5py exactly like `_h5_event_table` reads the plain .h5's own
    event tables.

    The member is read into an in-memory buffer (h5py accepts any
    file-like object with read/seek, not just a path) rather than extracted
    to disk -- this batch's ~300 subjects would roughly double the ~62 GB
    already on disk if every zip were extracted alongside its already-
    unzipped .h5 twin, and the disk doesn't have that much free space.

    Returns onset/duration/description DataFrames for arousal, respiratory
    (resp_4, subtype-collapsed via RESP4_LABEL_MAP, "No Event" rows
    dropped), and limb ("No Event" rows dropped) -- the vocabulary
    `make_outcome` (APNEA_LABELS), `feat_arousal_history`, `feat_limb_history`,
    and `compute_sleep_metrics` already key on.
    """
    with zipfile.ZipFile(csv_path) as zf:
        members = zf.namelist()
        buf = io.BytesIO(zf.read(members[0]))

    with h5py.File(buf, "r") as f:
        ann_group = f["annotations/expert_1"]

        arousal_df = _h5_event_table(ann_group, "arousal")
        arousal_df = arousal_df[arousal_df["description"] == "Arousal"]

        resp_df = _h5_event_table(ann_group, "resp_4")
        resp_df["description"] = resp_df["description"].replace(RESP4_LABEL_MAP)
        resp_df = resp_df[resp_df["description"] != "No Event"]

        limb_df = _h5_event_table(ann_group, "limb")
        limb_df = limb_df[limb_df["description"] != "No Event"]

    return arousal_df, resp_df, limb_df


def load_subject(h5_path, csv_path):
    """
    Combine one subject/session's two files into the (signals, sig_hdrs,
    ann_df, total_sec) shape every feat_* predictor and deviance_analysis()
    below expects: spindles + sleep stage from `h5_path`, arousal + apnea +
    limb-movement events from `csv_path` (see DATA_FILES and the two loaders
    above).
    """
    signals, sig_hdrs, stage_df, spindle_df, total_sec = load_h5_signals_stage_spindles(h5_path)
    arousal_df, resp_df, limb_df = load_csv_arousal_apnea_limb(csv_path)

    ann_df = pd.concat([stage_df, arousal_df, resp_df, limb_df, spindle_df],
                        ignore_index=True)
    return signals, sig_hdrs, ann_df, total_sec


# ── Epoch binning ─────────────────────────────────────────────────────────────

def make_outcome(ann_df, total_sec, bin_sec):
    edges   = np.arange(0, total_sec + bin_sec, bin_sec)
    times = (edges[:-1] + edges[1:]) / 2.
    y = np.zeros_like(times)
    onsets    = ann_df.loc[ann_df["description"].isin(APNEA_LABELS), "onset"].values
    y[np.clip(np.searchsorted(edges, onsets), 0, len(y) - 1)] = 1
    return y, times


# ── Predictors ────────────────────────────────────────────────────────────────

def feat_stage_3(signals, sig_hdrs, ann_df, times):
    """3-stage model: Wake (ref), NREM, REM → [stage_NREM, stage_REM]."""
    label_map = {"W": 0, "N1": 1, "N2": 1, "N3": 1, "R": 2}
    codes     = np.zeros(len(times), dtype=int)
    for _, row in ann_df[ann_df["description"].isin(label_map)].sort_values("onset").iterrows():
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        codes[(times >= row["onset"]) & (times < row["onset"] + dur)] = label_map[row["description"]]
    return pd.DataFrame({"NREM": (codes == 1).astype(float),
                         "REM":  (codes == 2).astype(float)})

def feat_stage_5(signals, sig_hdrs, ann_df, times):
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


# ── Shared epoch/window helpers ────────────────────────────────────────────────
# Small building blocks reused by several predictors below, so each feat_*
# function only has to say *what* signal/band/window it wants, not re-derive
# the filtering/epoching/z-scoring boilerplate every time.

def _zscore(x):
    """Z-score, ignoring NaNs and leaving them as NaN (dropped downstream)."""
    z = np.full(len(x), np.nan)
    valid = ~np.isnan(x)
    if valid.sum() > 1 and x[valid].std() > 0:
        z[valid] = (x[valid] - x[valid].mean()) / x[valid].std()
    return z


def _epoch_bandpower_z(trace, fs, ann_df, times, low, high):
    """
    Log-power of a channel within a frequency band, one value per 30-second
    stage-annotation epoch (the same 30 s grid as `times`):
      1. Band-pass filter the whole-night trace to [low, high] Hz.
      2. Square it to get instantaneous power, then average within each
         epoch window.
      3. Log-transform (power is heavy-tailed / log-normal-ish, so this
         keeps a few high-power epochs from dominating the GLM fit) and
         z-score (Poisson GLM coefficients are easier to compare/interpret
         on a standardized scale).

    Epochs with no coverage (e.g. before staging starts / after it ends) are
    left as NaN and dropped later, same convention as the other predictor
    scripts in this project. Originally written for SO_power (EEG slow
    oscillations); also used for chin EMG "muscle tone" since both reduce to
    "log band-power, epoch-averaged".

    `high` is clipped just under this trace's Nyquist frequency (fs/2) when
    the requested band edge would otherwise sit at or above it -- e.g.
    MUSCLE_BAND's 100 Hz upper edge exactly equals Nyquist for a 200 Hz
    channel, which a band-pass filter can't represent (nothing to pass
    above Nyquist), so it's nudged a hair below instead of raising a filter
    -design error.
    """
    high = min(high, fs / 2. * 0.99)
    inst_power = mne.filter.filter_data(trace, fs, low, high, verbose=False) ** 2

    stage_df = (ann_df[ann_df["description"].isin(STAGE_LABELS)]
                .sort_values("onset").reset_index(drop=True))

    log_power = np.full(len(times), np.nan)
    for _, row in stage_df.iterrows():
        onset, dur = row["onset"], row["duration"]
        s0, s1 = int(round(onset * fs)), int(round((onset + dur) * fs))
        if s1 <= s0:
            continue
        mean_power = inst_power[s0:s1].mean()
        log_power[(times >= onset) & (times < onset + dur)] = np.log(mean_power + 1e-12)

    return _zscore(log_power)


def _sample_regular(series, fs, times):
    """
    Look up a regularly-sampled (rate `fs`) series at each time in `times`,
    using the sample at-or-before that time (floor, i.e. no lookahead).
    Used for predictors built from a rolling/trailing window applied to a
    whole-night channel trace (e.g. SpO2 baseline, periodic-breathing power).
    """
    idx = np.clip(np.floor(np.clip(times, 0, None) * fs).astype(int), 0, len(series) - 1)
    return np.asarray(series)[idx]


def _trailing_lookup(event_times, event_values, times):
    """
    Step-hold lookup: for each time in `times`, return the most recent
    `event_values` entry timestamped at or before that time (last value
    carried forward), or NaN before the first event.

    This is inherently causal — a per-beat/per-breath measurement (an
    R-R-interval-derived heart rate, a breath's timing CV) only "exists"
    once the event defining it has completed, so no extra delay is needed
    on top of it (contrast with `_event_history`, which needs an explicit
    delay because it counts events that could otherwise fall inside the
    very epoch being predicted).
    """
    if len(event_times) == 0:
        return np.full(len(times), np.nan)
    idx = np.searchsorted(event_times, times, side="right") - 1
    out = np.full(len(times), np.nan)
    valid = idx >= 0
    out[valid] = np.asarray(event_values)[idx[valid]]
    return out


def _detect_ecg_peaks(signals, sig_hdrs):
    """
    Simple R-peak detector: band-pass to the QRS band (ECG_BAND), then find
    local maxima at least 300 ms apart (200 bpm ceiling). This is a
    lightweight heuristic — not a validated Pan-Tompkins-grade QRS detector
    — good enough to get approximate instantaneous heart-rate / HRV trends
    for this deviance-explained comparison, not clinical beat annotation.
    Returns R-peak times in seconds.
    """
    ch_names = [h["label"] for h in sig_hdrs]
    ch_idx   = ch_names.index("ECG")
    fs       = sig_hdrs[ch_idx]["sample_frequency"]
    trace    = np.abs(mne.filter.filter_data(signals[ch_idx], fs, *ECG_BAND, verbose=False))

    min_distance = int(round(fs * 0.3))
    height       = np.percentile(trace, 90)
    peaks, _     = find_peaks(trace, distance=min_distance, height=height)
    return peaks / fs


# ── Slow-oscillation power predictor ──────────────────────────────────────────

def feat_so_power(signals, sig_hdrs, ann_df, times):
    """
    Slow-oscillation power per epoch: log band-power of the C3M2 EEG trace
    in the 0.5-2 Hz slow-oscillation band. See `_epoch_bandpower_z`.

    Some subjects in this batch are missing individual channels (export-
    time variation, not a data-quality issue); a missing C3M2 returns a
    0-column DataFrame, same tolerance `feat_position` already relies on
    for a missing POSITION channel.
    """
    ch_names = [h["label"] for h in sig_hdrs]
    if "C3M2" not in ch_names:
        return pd.DataFrame(index=range(len(times)))
    ch_idx   = ch_names.index('C3M2')
    fs       = sig_hdrs[ch_idx]["sample_frequency"]
    z = _epoch_bandpower_z(signals[ch_idx], fs, ann_df, times, 0.5, 2.0)
    return pd.DataFrame({"SO_power": z})

# ── Apnea-history predictors ──────────────────────────────────────────────────

def _cardinal_spline_basis(x, knots, tension=HISTORY_TENSION):
    """
    Cardinal-spline (Catmull-Rom-family) basis matrix. Interpolating a
    curve through control-point values `p` sitting at `knots` gives
    curve(x) = G @ p; each column g_k(x) is knot k's local, piecewise-
    cubic-Hermite influence on the curve's value at x. Fitting `p` by GLM
    regression on these columns reproduces exactly Chen et al.'s (PNAS
    2025) history-modulation construction: log-intensity += Σ_k h_k
    g_k(H_t), because a cardinal spline interpolates EXACTLY through its
    control points — the fitted coefficient h_k IS the curve's height at
    knot k, not an abstract loading.

    Points outside [knots[0], knots[-1]] are clipped (flat extrapolation
    — a spline has nothing to say past its own domain).
    """
    knots = np.asarray(knots, dtype=float)
    K = len(knots)
    x = np.clip(np.asarray(x, dtype=float), knots[0], knots[-1])

    # Tangent at each knot as a linear combination of control-point values:
    # m_i = M[i] @ p (Catmull-Rom tangent; one-sided differences at the
    # two ends of the domain).
    M = np.zeros((K, K))
    for i in range(K):
        lo, hi = max(i - 1, 0), min(i + 1, K - 1)
        span = knots[hi] - knots[lo]
        M[i, hi] += (1 - tension) / span
        M[i, lo] -= (1 - tension) / span

    idx = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, K - 2)
    t0, t1 = knots[idx], knots[idx + 1]
    dt = t1 - t0
    u = (x - t0) / dt

    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2

    eye = np.eye(K)
    return (h00[:, None] * eye[idx]
            + h01[:, None] * eye[idx + 1]
            + (h10 * dt)[:, None] * M[idx]
            + (h11 * dt)[:, None] * M[idx + 1])


def _event_history(ann_df, times, window_sec, labels,
                    n_knots=HISTORY_N_KNOTS, tension=HISTORY_TENSION):
    """
    Spline-basis history term — the same construction as the spindle
    history-modulation curve in Chen et al. (PNAS 2025): expand "time
    since the last qualifying event" (H_t) through a cardinal-spline
    basis, then let the GLM fit one coefficient per knot. Fit together,
    those K coefficients trace out the whole history curve (refractory
    dip, excitatory rebound, decay) instead of collapsing history to one
    scalar the way a plain event count would.

    No artificial delay/refractory buffer is applied — matching the
    paper's own description of this method, any (near-)refractory period
    is left to emerge from the fitted curve's shape near H_t = 0, rather
    than being imposed by a hard cutoff. This is safe (no lookahead)
    because H_t is defined STRICTLY from events before the current BIN'S
    START (not just before its center) — an event can never be its own
    history. Querying at the bin center instead of the bin start would
    leak: for `_apnea_history` specifically, the "event" onsets being
    searched are the SAME labels the outcome `y` is built from, and an
    onset landing in the first half of its own bin is < that bin's
    center — so "last onset before center" would find the event as its
    own (near-zero-elapsed) history, handing the model the answer.

    Deliberately NOT z-scored (unlike every other predictor in this
    file): the whole point of a cardinal-spline basis is that each fitted
    coefficient IS the curve's height at that knot, in the same units the
    paper reports (a multiplicative effect on log-intensity) — z-scoring
    would destroy that direct interpretability.

    Knots are log-spaced from BIN_SIZE to `window_sec` (finer resolution
    near 0, where refractory/excitatory dynamics are fastest, coarser
    further out) plus an explicit knot at 0. The paper's exact knot count/
    spacing/tension live in its SI Appendix, which isn't reproduced here —
    this is a reasonable, documented stand-in, not a transcription.
    """
    onsets = np.sort(ann_df.loc[ann_df["description"].isin(labels), "onset"].values)
    knots = np.concatenate([[0.0], np.geomspace(BIN_SIZE, window_sec, n_knots - 1)])

    if len(onsets) == 0:
        elapsed = np.full(len(times), np.nan)
    else:
        bin_starts = times - BIN_SIZE / 2.
        idx = np.searchsorted(onsets, bin_starts, side="left") - 1
        elapsed = np.where(idx >= 0, times - onsets[np.clip(idx, 0, None)], np.nan)
    elapsed = np.clip(elapsed, 0, window_sec)

    valid = ~np.isnan(elapsed)
    G = np.full((len(times), n_knots), np.nan)
    if valid.any():
        G[valid] = _cardinal_spline_basis(elapsed[valid], knots, tension)

    cols = [f"t{k:.2f}" for k in knots]
    return pd.DataFrame(G, columns=cols)


def _apnea_history(ann_df, times, window_sec):
    return _event_history(ann_df, times, window_sec, APNEA_LABELS)


def feat_apnea_history_short(signals, sig_hdrs, ann_df, times):
    """Short-term apnea history: spline-basis expansion of time since the
    last qualifying apnea/hypopnea, over a SHORT_HISTORY_WINDOW_SEC (15 s)
    domain — captures fast refractory/excitatory dynamics right after an
    event. See `_event_history`.

    `signals`/`sig_hdrs` are unused; kept so this matches the other
    feat_* signatures and can be called uniformly in the predictor loop.
    """
    return _apnea_history(ann_df, times, SHORT_HISTORY_WINDOW_SEC).add_prefix("ApneaHistory_short_")


def feat_apnea_history_long(signals, sig_hdrs, ann_df, times):
    """Long-term apnea history: same construction, extended to a
    LONG_HISTORY_WINDOW_SEC (90 s) domain to also capture slower/
    infraslow clustering.

    `signals`/`sig_hdrs` are unused; kept so this matches the other
    feat_* signatures and can be called uniformly in the predictor loop.
    """
    return _apnea_history(ann_df, times, LONG_HISTORY_WINDOW_SEC).add_prefix("ApneaHistory_long_")


def feat_apnea_history_both(signals, sig_hdrs, ann_df, times):
    """Joint short+long apnea history: both spline expansions fit together
    as one model, so add-one/drop-one on this step shows each knot's
    marginal contribution once the other time scale is already in the
    model — unlike the `short_term`/`long_term` steps above, which each
    fit alone.
    """
    return pd.concat([
        feat_apnea_history_short(signals, sig_hdrs, ann_df, times),
        feat_apnea_history_long(signals, sig_hdrs, ann_df, times),
    ], axis=1)


def feat_arousal_history(signals, sig_hdrs, ann_df, times):
    """Recent arousal history: spline-basis expansion of time since the
    last scored arousal, over the same SHORT_HISTORY_WINDOW_SEC domain as
    short-term apnea history — same construction, see `_event_history`.
    """
    return _event_history(ann_df, times, SHORT_HISTORY_WINDOW_SEC, ["Arousal"]).add_prefix("ArousalHistory_")


def feat_limb_history(signals, sig_hdrs, ann_df, times):
    """Recent limb-movement history: spline-basis expansion of time since
    the last scored limb-movement event (LIMB_LABELS, from the csv file's
    `annotations/expert_1/limb` table), over the same SHORT_HISTORY_WINDOW_SEC
    domain as arousal/apnea short-term history — same construction, see
    `_event_history`.
    """
    return _event_history(ann_df, times, SHORT_HISTORY_WINDOW_SEC, LIMB_LABELS).add_prefix("LimbHistory_")


# ── Settings predictors ─────────────────────────────────────────────────────────
# One combined "settings" model (see `feat_settings` at the end of this
# section) covering: body position, weak chin-muscle tone, baseline SpO2,
# heart rate, HRV, breath-to-breath instability, a periodic-breathing/
# self-similarity proxy, time of night, and sleep-cycle phase. Limb movement
# is handled separately, as an event-history predictor (feat_limb_history,
# above) sourced from the csv file's scored limb-movement events, rather
# than a raw-signal band-power predictor here.
#
# Deliberately NOT included here (see the project notes / commit message):
#   - Pulse transit time: needs a raw PPG/pulse waveform timed against ECG
#     R-waves. These EDFs only carry SPO2 as an 8 Hz saturation-percentage
#     trace — not a plethysmogram — so PTT isn't derivable from this data.
#   - Clinical covariates (BMI, sex, age, baseline OSA severity, nasal
#     obstruction, alcohol/smoking use, medications): this pipeline fits one
#     GLM per subject, so anything constant across a subject's whole night
#     (age, BMI, a medication flag, ...) is collinear with the intercept and
#     would mathematically explain exactly 0% of within-night deviance. They
#     only become meaningful in a pooled, cross-subject model — a bigger
#     change than this script's per-subject design.

def feat_position(signals, sig_hdrs, ann_df, times):
    """
    Body position, as categorical dummies (one level dropped as reference —
    same convention as `feat_stage_3`/`feat_stage_5` dropping Wake).

    Two caveats specific to this predictor:
      - The POSITION channel encodes a manufacturer-specific numeric code;
        nothing in these EDFs' headers (or elsewhere in this project) maps
        codes to supine/left/right/prone. So distinct codes are encoded as
        unlabeled dummies (Position_<code>) rather than asserting an
        anatomical meaning we can't verify.
      - Several subjects in DATA_FILES have no POSITION channel at all.
        For those (and for anyone with only one position the whole night,
        i.e. nothing for a dummy to contrast against) this returns a
        0-column DataFrame, which the rest of the pipeline already handles
        gracefully (same tolerance every other step relies on).
    """
    ch_names = [h["label"] for h in sig_hdrs]
    if "POSITION" not in ch_names:
        return pd.DataFrame(index=range(len(times)))

    ch_idx = ch_names.index("POSITION")
    fs     = sig_hdrs[ch_idx]["sample_frequency"]
    trace  = signals[ch_idx]

    stage_df = (ann_df[ann_df["description"].isin(STAGE_LABELS)]
                .sort_values("onset").reset_index(drop=True))

    codes = np.full(len(times), np.nan)
    for _, row in stage_df.iterrows():
        onset, dur = row["onset"], row["duration"]
        s0, s1 = int(round(onset * fs)), int(round((onset + dur) * fs))
        if s1 <= s0:
            continue
        codes[(times >= onset) & (times < onset + dur)] = round(np.median(trace[s0:s1]))

    valid  = ~np.isnan(codes)
    levels = sorted(np.unique(codes[valid])) if valid.any() else []
    if len(levels) < 2:
        return pd.DataFrame(index=range(len(times)))

    reference = pd.Series(codes[valid]).value_counts().idxmax()  # most-common position = dropped reference
    out = {}
    for lvl in levels:
        if lvl == reference:
            continue
        out[f"Position_{int(lvl)}"] = np.where(valid, (codes == lvl).astype(float), np.nan)
    return pd.DataFrame(out)


def feat_chin_emg(signals, sig_hdrs, ann_df, times):
    """
    Chin EMG tone ("weak muscle" predictor): log-power of the CHIN EMG
    channel in MUSCLE_BAND, per 30-second epoch (see `_epoch_bandpower_z`).
    Low values correspond to reduced chin muscle tone (e.g. REM atonia, or
    the hypotonia thought to predispose the upper airway to collapse).

    A missing CHIN channel (a few subjects in this batch lack chin1-chin2)
    returns a 0-column DataFrame, same tolerance `feat_position` already
    relies on for a missing POSITION channel.
    """
    ch_names = [h["label"] for h in sig_hdrs]
    if "CHIN" not in ch_names:
        return pd.DataFrame(index=range(len(times)))
    ch_idx   = ch_names.index("CHIN")
    fs       = sig_hdrs[ch_idx]["sample_frequency"]
    z = _epoch_bandpower_z(signals[ch_idx], fs, ann_df, times, *MUSCLE_BAND)
    return pd.DataFrame({"ChinEMG_tone": z})




def feat_spo2(signals, sig_hdrs, ann_df, times):
    """
    "Baseline" SpO2 — a recent ceiling saturation level, not the in-the-
    moment desaturation that is itself the physiological signature of the
    outcome event. Computed as a trailing rolling max over
    BASELINE_WINDOW_SEC, read with an additional SHORT_DELAY_SEC gap so the
    model can't see the current desaturation dip bleeding into its own
    predictor (same no-lookahead logic as `_event_history`).

    A missing SPO2 channel returns a 0-column DataFrame, same tolerance
    `feat_position` already relies on for a missing POSITION channel.
    """
    ch_names = [h["label"] for h in sig_hdrs]
    if "SPO2" not in ch_names:
        return pd.DataFrame(index=range(len(times)))
    ch_idx   = ch_names.index("SPO2")
    fs       = sig_hdrs[ch_idx]["sample_frequency"]
    spo2     = signals[ch_idx]

    #window      = int(round(BASELINE_WINDOW_SEC * fs))
    #rolling_max = pd.Series(spo2).rolling(window=window, min_periods=window // 2).max().values

    #baseline = _sample_regular(rolling_max, fs, times - SHORT_DELAY_SEC)
    #baseline = np.where(times - SHORT_DELAY_SEC >= 0, baseline, np.nan)
    spo2 = _sample_regular(spo2, fs, times - SHORT_DELAY_SEC)
    return pd.DataFrame({"SpO2_baseline": _zscore(spo2)})


def feat_heart_rate(signals, sig_hdrs, ann_df, times):
    """
    Instantaneous heart rate (bpm) from consecutive R-peaks (see
    `_detect_ecg_peaks`), step-held onto the `times` grid via
    `_trailing_lookup`. Implausible beat-to-beat rates (<30 or >220 bpm —
    almost always detector artifacts, not physiology) are dropped before
    z-scoring.

    A missing ECG channel returns a 0-column DataFrame, same tolerance
    `feat_position` already relies on for a missing POSITION channel.
    """
    if "ECG" not in [h["label"] for h in sig_hdrs]:
        return pd.DataFrame(index=range(len(times)))
    peak_times = _detect_ecg_peaks(signals, sig_hdrs)
    if len(peak_times) < 2:
        return pd.DataFrame({"HeartRate": np.full(len(times), np.nan)})

    rr = np.diff(peak_times)
    hr = 60.0 / rr
    valid_beat = (hr >= 30) & (hr <= 220)
    beat_times = peak_times[1:][valid_beat]
    hr         = hr[valid_beat]

    hr_series = _trailing_lookup(beat_times, hr, times)
    return pd.DataFrame({"HeartRate": _zscore(hr_series)})


def feat_hrv(signals, sig_hdrs, ann_df, times):
    """
    Heart-rate variability: rolling RMSSD (root-mean-square of successive
    R-R interval differences — the standard short-window time-domain HRV /
    parasympathetic-tone metric) over the trailing HRV_MIN_BEATS beats,
    step-held onto the `times` grid via `_trailing_lookup`.

    A missing ECG channel returns a 0-column DataFrame, same tolerance
    `feat_position` already relies on for a missing POSITION channel.
    """
    if "ECG" not in [h["label"] for h in sig_hdrs]:
        return pd.DataFrame(index=range(len(times)))
    peak_times = _detect_ecg_peaks(signals, sig_hdrs)
    if len(peak_times) < HRV_MIN_BEATS + 2:
        return pd.DataFrame({"HRV_RMSSD": np.full(len(times), np.nan)})

    rr = np.diff(peak_times) * 1000.0  # ms
    valid_beat = (rr >= 300) & (rr <= 2000)  # plausible 30-200 bpm range
    rr         = rr[valid_beat]
    beat_times = peak_times[1:][valid_beat]

    diffs       = np.diff(rr)
    rmssd       = (pd.Series(diffs ** 2)
                   .rolling(window=HRV_MIN_BEATS, min_periods=HRV_MIN_BEATS)
                   .mean() ** 0.5).values
    rmssd_times = beat_times[1:]  # each diff is timestamped at the later of its two beats

    valid = ~np.isnan(rmssd)
    hrv_series = _trailing_lookup(rmssd_times[valid], rmssd[valid], times)
    return pd.DataFrame({"HRV_RMSSD": _zscore(hrv_series)})


def feat_breath_instability(signals, sig_hdrs, ann_df, times):
    """
    Breath-to-breath instability: coefficient of variation (std/mean) of
    breath-to-breath timing over the trailing BREATH_CV_WINDOW breaths,
    detected as peaks in the band-passed (BREATH_BAND) PTAF nasal-pressure
    trace, step-held onto the `times` grid via `_trailing_lookup`. High
    values flag irregular breathing rhythm (e.g. waxing/waning around
    respiratory events), not just a fast/slow but steady rate.
    """
    ch_names = [h["label"] for h in sig_hdrs]
    ch_idx   = ch_names.index("PTAF")
    fs       = sig_hdrs[ch_idx]["sample_frequency"]
    breathing = mne.filter.filter_data(signals[ch_idx], fs, *BREATH_BAND, verbose=False)

    min_distance = int(round(fs * 1.5))  # ceiling ~40 breaths/min
    peaks, _ = find_peaks(breathing, distance=min_distance)
    breath_times = peaks / fs
    if len(breath_times) < BREATH_CV_WINDOW + 1:
        return pd.DataFrame({"BreathInstability": np.full(len(times), np.nan)})

    intervals     = np.diff(breath_times)
    interval_times = breath_times[1:]
    roll = pd.Series(intervals).rolling(window=BREATH_CV_WINDOW, min_periods=BREATH_CV_WINDOW)
    cv   = (roll.std() / roll.mean()).values

    valid = ~np.isnan(cv)
    instability_series = _trailing_lookup(interval_times[valid], cv[valid], times)
    return pd.DataFrame({"BreathInstability": _zscore(instability_series)})


def feat_periodic_breathing(signals, sig_hdrs, ann_df, times):
    """
    Self-similarity / periodic-breathing-tendency proxy ("estimated loop
    gain" stand-in): spectral power of the ventilation *amplitude envelope*
    in CS_BAND (~12.5-67 s cycle length — the classic Cheyne-Stokes /
    periodic-breathing waxing-waning range), in a trailing PB_WINDOW.

    Construction:
      1. Rectify the PTAF trace (|signal|) and low-pass at 0.15 Hz to get
         the slow breath-amplitude envelope (this removes the ~0.2-0.5 Hz
         single-breath carrier, keeping only how that carrier's amplitude
         rises and falls over many breaths).
      2. Band-pass the envelope to CS_BAND and square it → instantaneous
         "periodicity" power.
      3. Trailing rolling mean over PB_WINDOW (needs several CS_BAND cycles
         to be a meaningful spectral estimate — a single 30 s epoch is far
         too short to resolve a ~0.015 Hz oscillation, which is why this
         predictor, unlike SO_power, uses a multi-minute trailing window
         instead of `_epoch_bandpower_z`'s 30 s epoch window).

    NOTE: this is a simplified spectral-power proxy, not a validated
    loop-gain estimate (true loop-gain estimation is a model-based method,
    e.g. Terrill et al., well beyond what this script attempts) — treat it
    as "how strongly is ventilation cycling in the PB-relevant band right
    now", not a calibrated physiological loop-gain value.
    """
    ch_names = [h["label"] for h in sig_hdrs]
    ch_idx   = ch_names.index("PTAF")
    fs       = sig_hdrs[ch_idx]["sample_frequency"]
    trace    = signals[ch_idx]

    envelope   = mne.filter.filter_data(np.abs(trace), fs, None, 0.15, verbose=False)
    cs_power   = mne.filter.filter_data(envelope, fs, *CS_BAND, verbose=False) ** 2

    window = int(round(PB_WINDOW * fs))
    trailing_power = pd.Series(cs_power).rolling(window=window, min_periods=window).mean().values
    log_power = np.log(trailing_power + 1e-12)

    sampled = _sample_regular(log_power, fs, times)
    return pd.DataFrame({"PeriodicBreathing_power": _zscore(sampled)})


def feat_time_of_night(signals, sig_hdrs, ann_df, times):
    """
    Elapsed time since the start of scored sleep (hours), z-scored.
    Captures slow within-night drift (e.g. respiratory events clustering
    later in the night as sleep deepens/REM accumulates) that isn't
    explained by sleep stage or the other predictors above.
    """
    stage_df = ann_df[ann_df["description"].isin(STAGE_LABELS)]
    start = stage_df["onset"].min() if len(stage_df) else 0.
    elapsed_hr = (times - start) / 3600.
    return pd.DataFrame({"TimeOfNight": _zscore(elapsed_hr)})


def feat_sleep_cycle_phase(signals, sig_hdrs, ann_df, times):
    """
    Sleep-cycle position, from a simplified (not full AASM-rule) NREM/REM
    cycle definition: a new cycle starts at each REM-period onset (the
    first R epoch immediately following a run of non-R sleep).
      - CycleNumber: how many cycle boundaries have been crossed so far.
      - TimeSinceCycleStart: elapsed seconds since the most recent boundary
        (NaN before the first boundary, i.e. during the first, still-
        in-progress cycle).

    Deliberately NOT normalized to a [0, 1] fraction-of-cycle: that would
    need the cycle's total length, which isn't known until the cycle ends —
    i.e. it would leak future information into the current epoch's
    predictor, the same lookahead problem `_event_history`'s delay avoids.
    """
    stage_df = (ann_df[ann_df["description"].isin(STAGE_LABELS)]
                .sort_values("onset").reset_index(drop=True))
    is_rem  = (stage_df["description"] == "R").values
    onsets  = stage_df["onset"].values
    starts_new_cycle = is_rem & ~np.concatenate([[False], is_rem[:-1]])
    boundary_times = onsets[starts_new_cycle]

    if len(boundary_times) == 0:
        cycle_number = np.zeros(len(times))
        time_since   = np.full(len(times), np.nan)
    else:
        cycle_number = np.searchsorted(boundary_times, times, side="right").astype(float)
        idx_prev     = np.clip(cycle_number.astype(int) - 1, 0, len(boundary_times) - 1)
        last_boundary = boundary_times[idx_prev]
        time_since   = np.where(cycle_number > 0, times - last_boundary, np.nan)

    return pd.DataFrame({
        "CycleNumber":         _zscore(cycle_number),
        "TimeSinceCycleStart": _zscore(time_since),
    })


def feat_full_model(signals, sig_hdrs, ann_df, times):
    """
    Comprehensive joint model: 5-stage sleep stage, SO power, apnea history
    (short+long), and every "settings" predictor, all fit together in one
    design matrix. This is the direct analog of Chen et al. 2025 PNAS's own
    multi-component model (history + sleep depth + SO phase, fit jointly) —
    same idea, respiratory events instead of spindles. Because every
    predictor from every earlier step is refit here in one design matrix,
    add-one/drop-one deviance is on a single common scale (share of THIS
    model's total explained deviance), which the standalone per-step
    figures (`stage_5`, `SO_power`, `apnea_history_both`, `settings`) are
    not directly comparable on — those each have their own, different,
    total explained deviance to divide by.
    """
    parts = [
        feat_stage_3(signals, sig_hdrs, ann_df, times),
        feat_stage_5(signals, sig_hdrs, ann_df, times),
        feat_so_power(signals, sig_hdrs, ann_df, times),
        feat_apnea_history_both(signals, sig_hdrs, ann_df, times),
        feat_arousal_history(signals, sig_hdrs, ann_df, times),
        feat_limb_history(signals, sig_hdrs, ann_df, times),
        feat_chin_emg(signals, sig_hdrs, ann_df, times),
        feat_spo2(signals, sig_hdrs, ann_df, times),
        feat_heart_rate(signals, sig_hdrs, ann_df, times),
        feat_hrv(signals, sig_hdrs, ann_df, times),
        feat_time_of_night(signals, sig_hdrs, ann_df, times)
    ]
    return pd.concat(parts, axis=1)


# ── GLM fitting and deviance analysis ─────────────────────────────────────────

def deviance_analysis(X_full, y):
    """
    Fit null model (constant predictor), full model, add-one per predictor, and drop-one per predictor.
    % deviance explained at model level = (dev_null − dev_full) / dev_null × 100%
    % deviance explained at predictor level (add one) = (dev_null − dev_one_predictor) / (dev_null - dev_full) × 100%
    % deviance explained at predictor level (remove one) = (dev_drop_one_predictor − dev_full) / (dev_null - dev_full) × 100%
    """

    def _fit(mat):
        """
        Fit the Poisson GLM under a small, fixed ridge penalty (RIDGE_ALPHA)
        and return its deviance.

        The penalty is applied uniformly to EVERY fit within one
        deviance_analysis() call — null, full, and each add-one/drop-one
        variant — rather than only as a fallback for whichever fit happens
        to be ill-conditioned. Comparing deviances across models fit by
        different estimators (some penalized, some not) breaks the
        "a richer model can't have higher deviance than its nested
        simpler model" property the whole add-one/drop-one framework
        depends on — mixing them produced exactly that (a nonsensical
        negative model-level deviance-explained) before this was made
        uniform. This matters most for the cardinal-spline history
        columns (`_event_history`): they're highly locally-supported, and
        because the underlying events (arousals, apneas) are sparse
        relative to the 0.1 s grid, most knots see very little data
        support, which leaves an unpenalized MLE ill-conditioned or
        perfectly separated. Point-process history-spline models in the
        literature (e.g. Truccolo et al.) are themselves normally fit
        under a smoothing/ridge penalty for exactly this reason.
        RIDGE_ALPHA is small enough that already-well-conditioned fits
        (stage, SO power, etc.) are essentially unaffected.
        """
        Xc = sm.add_constant(mat, has_constant="add")
        model = sm.GLM(y, Xc, family=sm.families.Poisson())
        res = model.fit_regularized(alpha=RIDGE_ALPHA, L1_wt=0.0, maxiter=300)
        return model.family.deviance(y, res.fittedvalues).sum()

    dev_null = _fit(np.zeros((len(y), 0)))
    dev_full = _fit(X_full.values)
    dev_exp_model = (dev_null - dev_full) / dev_null * 100.

    dev_exp_predictor_add_one = {}
    dev_exp_predictor_drop_one = {}
    for col in X_full.columns:
        dev_ = _fit(X_full[[col]].values)
        dev_exp_predictor_add_one[col] = (dev_null - dev_) / (dev_null - dev_full) * 100
        dev_ = _fit(X_full[[x for x in X_full.columns if x!=col]].values)
        dev_exp_predictor_drop_one[col] = (dev_ - dev_full) / (dev_null - dev_full) * 100

    return dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one


# ── Sleep summary metrics ──────────────────────────────────────────────────────

def _stage_of(stage_df, onsets):
    """Look up the sleep stage label (W/N1/N2/N3/R) active at each onset time."""
    onsets = np.asarray(onsets, dtype=float)
    if len(stage_df) == 0 or len(onsets) == 0:
        return np.full(len(onsets), None, dtype=object)
    stage_onsets = stage_df["onset"].values
    idx    = np.clip(np.searchsorted(stage_onsets, onsets, side="right") - 1, 0, len(stage_df) - 1)
    starts = stage_onsets[idx]
    ends   = starts + stage_df["duration"].values[idx]
    labels = stage_df["description"].values[idx]
    return np.where((onsets >= starts) & (onsets < ends), labels, None)


def _region_spindle_count(ann_df, kind, left_ch, right_ch):
    """
    Count one region/kind's (fast or slow) spindles, collapsing the
    left+right channel counts into one only when BOTH channels have any
    labeled spindles at all. That averaging matches a human scorer's EDF
    annotations, where the same physical spindle is typically marked on
    both hemisphere channels, so /2 recovers the true per-spindle count.
    An automated single-channel detector (e.g. the h5 features/spindles
    table, which currently only ever runs on one canonical channel per
    subject) has no such duplicate to collapse — halving there would just
    silently undercount by 2x, since the "other side" always contributes 0.
    """
    left  = (ann_df["description"] == f"Spindle_{kind}@@{left_ch}").sum()
    right = (ann_df["description"] == f"Spindle_{kind}@@{right_ch}").sum()
    if left and right:
        return (left + right) / 2.
    return float(left + right)


def _safe_div(a, b):
    """a / b, returning NaN instead of raising when b is exactly 0 -- e.g. a
    subject with zero REM minutes makes rem_hr 0, and AHI_REM = n_resp_rem /
    rem_hr is then undefined, not a real rate. Plain-float numerators (e.g.
    _region_spindle_count's `float(left + right)` when both channels have
    zero detections) raise a hard ZeroDivisionError on `/ 0.0`, unlike a
    numpy-typed numerator that only warns and yields NaN -- routing every
    such division through this helper makes that undefined-rate case behave
    the same way regardless of the numerator's type.
    """
    return a / b if b else np.nan


def compute_sleep_metrics(ann_df, total_sec):
    """Standard PSG summary metrics derived from the scored annotations."""
    stage_df = (ann_df[ann_df["description"].isin(STAGE_LABELS)]
                .sort_values("onset").reset_index(drop=True))

    counts = stage_df["description"].value_counts()
    n_N1, n_N2, n_N3, n_R = (counts.get(s, 0) for s in ["N1", "N2", "N3", "R"])

    n1_min   = n_N1 * EPOCH_SEC / 60.
    n2_min   = n_N2 * EPOCH_SEC / 60.
    n3_min   = n_N3 * EPOCH_SEC / 60.
    nrem_min = n1_min + n2_min + n3_min
    rem_min  = n_R * EPOCH_SEC / 60.
    tst_min  = nrem_min + rem_min
    tst_hr   = tst_min / 60.
    nrem_hr  = nrem_min / 60.
    rem_hr   = rem_min / 60.

    # Time in bed = span actually covered by staging (may start after t=0 and/or
    # end before the raw recording stops, e.g. calibration/setup at the edges).
    if len(stage_df):
        recording_start = stage_df["onset"].iloc[0]
        recording_end    = (stage_df["onset"] + stage_df["duration"]).iloc[-1]
    else:
        recording_start, recording_end = 0., total_sec
    tib_min = (recording_end - recording_start) / 60.

    sleep_onsets = stage_df.loc[stage_df["description"] != "W", "onset"]
    sleep_latency_min = ((sleep_onsets.min() - recording_start) / 60.) if len(sleep_onsets) else np.nan

    waso_min          = tib_min - sleep_latency_min - tst_min
    sleep_efficiency  = _safe_div(tst_min, tib_min) * 100.

    metrics = {
        "TotalSleepTimeInHours": tst_hr,
        "SleepEfficiency":       sleep_efficiency,
        "WASO":                  waso_min,
        "SleepLatency":          sleep_latency_min,
        "N1TimeInMinutes":       n1_min,
        "N2TimeInMinutes":       n2_min,
        "N3TimeInMinutes":       n3_min,
        "NREMTimeInMinutes":     nrem_min,
        "REMTimeInMinutes":      rem_min,
        "N1Perc":                _safe_div(n1_min, tst_min) * 100.,
        "N2Perc":                _safe_div(n2_min, tst_min) * 100.,
        "N3Perc":                _safe_div(n3_min, tst_min) * 100.,
        "NREMPerc":              _safe_div(nrem_min, tst_min) * 100.,
        "REMPerc":               _safe_div(rem_min, tst_min) * 100.,
    }

    # Respiratory events
    apnea_df   = ann_df[ann_df["description"].isin(APNEA_ONLY_LABELS)]
    obst_df    = ann_df[ann_df["description"] == "Obstructive Apnea"]
    central_df = ann_df[ann_df["description"] == "Central Apnea"]
    hypop_df   = ann_df[ann_df["description"] == "Hypopnea"]
    resp_df    = pd.concat([apnea_df, hypop_df])

    apnea_count    = len(apnea_df)
    hypopnea_count = len(hypop_df)

    resp_stage  = _stage_of(stage_df, resp_df["onset"].values)
    n_resp_nrem = np.isin(resp_stage, ["N1", "N2", "N3"]).sum()
    n_resp_rem  = np.isin(resp_stage, ["R"]).sum()

    metrics.update({
        "ApneaCount":    apnea_count,
        "HypopneaCount": hypopnea_count,
        "AHI":           _safe_div(apnea_count + hypopnea_count, tst_hr),
        "OAI":           _safe_div(len(obst_df), tst_hr),
        "CAI":           _safe_div(len(central_df), tst_hr),
        "AHI_NREM":      _safe_div(n_resp_nrem, nrem_hr),
        "AHI_REM":       _safe_div(n_resp_rem, rem_hr),
    })

    # Arousals
    arousal_df    = ann_df[ann_df["description"] == "Arousal"]
    arousal_stage = _stage_of(stage_df, arousal_df["onset"].values)
    ar_nrem = np.isin(arousal_stage, ["N1", "N2", "N3"]).sum()
    ar_rem  = np.isin(arousal_stage, ["R"]).sum()

    metrics.update({
        "ArousalCount": len(arousal_df),
        "ArI":          _safe_div(len(arousal_df), tst_hr),
        "ArI_NREM":     _safe_div(ar_nrem, nrem_hr),
        "ArI_REM":      _safe_div(ar_rem, rem_hr),
        "RERACount":    int((ann_df["description"] == "RERA").sum()),
    })

    # Spindles, by region (see `_region_spindle_count`) and by band
    n2n3_min = n2_min + n3_min
    for region, (left_ch, right_ch) in SPINDLE_REGIONS.items():
        fast_count = _region_spindle_count(ann_df, "fast", left_ch, right_ch)
        slow_count = _region_spindle_count(ann_df, "slow", left_ch, right_ch)
        total_count = fast_count + slow_count

        metrics[f"FastSpindleCount{region}"]   = fast_count
        metrics[f"SlowSpindleCount{region}"]   = slow_count
        metrics[f"SpindleCount{region}"]       = total_count
        metrics[f"FastSpindleDensity{region}"] = _safe_div(fast_count, n2n3_min)
        metrics[f"SlowSpindleDensity{region}"] = _safe_div(slow_count, n2n3_min)
        metrics[f"SpindleDensity{region}"]     = _safe_div(total_count, n2n3_min)

    return metrics


# ── Per-subject pipeline ──────────────────────────────────────────────────────

def run_subject(h5_path, csv_path):
    sep = "=" * 66
    print(f"\n{sep}")
    print(f"  Subject : {h5_path.name}")
    print(sep)

    print("\n[1] Loading spindles + sleep stage (.h5) and arousal/apnea/limb (.csv) …")
    signals, sig_hdrs, ann_df, total_sec = load_subject(h5_path, csv_path)
    ch_names = [x['label'] for x in sig_hdrs]
    print(f"  Duration : {total_sec/3600:.2f} h  |  Channels : {len(ch_names)}")

    print(f"\n[2] Creating {BIN_SIZE}-second epochs …")

    print("\n[3] Identifying respiratory events …")
    y, times = make_outcome(ann_df, total_sec, BIN_SIZE)
    #ahi       = y.sum() / (tst / 3600)

    print("\n[4] Computing sleep summary metrics …")
    sleep_metrics = compute_sleep_metrics(ann_df, total_sec)
    print(f"  TST = {sleep_metrics['TotalSleepTimeInHours']:.2f} h  |  "
          f"AHI = {sleep_metrics['AHI']:.2f}  |  ArI = {sleep_metrics['ArI']:.2f}")

    print(f"\n[5] Extracting predictors  ")
    steps = [
        ("stage_3", feat_stage_3),
        ("stage_5", feat_stage_5),
        ("SO_power", feat_so_power),
        ("short_term", feat_apnea_history_short),
        ("long_term", feat_apnea_history_long),
        ("apnea_history_both", feat_apnea_history_both),
        ("arousal_history", feat_arousal_history),
        ("limb_history", feat_limb_history),
        ("chin_emg", feat_chin_emg),
        ("spo2_baseline", feat_spo2),
        ("heart_rate", feat_heart_rate),
        ("hrv", feat_hrv),
        ("time_of_night", feat_time_of_night),
        ("full_model", feat_full_model)
        ]

    dev_exp_model = {}
    dev_exp_predictor_add_one = {}
    dev_exp_predictor_drop_one = {}
    for name, fn in steps:
        print(f"  {name} …", end=" ", flush=True)
        X_full = fn(signals, sig_hdrs, ann_df, times)
        print(f"→ {list(X_full.columns)}")
        # Each predictor group is evaluated independently against the full-length
        # outcome — slice a fresh copy per step so one step's NaN-driven epoch
        # drop (e.g. SO_power, uncovered before/after staging) doesn't shrink `y`
        # for every subsequent step too.
        valid     = ~X_full.isna().any(axis=1)
        X_step    = X_full[valid].reset_index(drop=True)
        y_step    = y[valid]
        print(f"\n  Design matrix : {X_step.shape[0]} epochs × {X_step.shape[1]} features")

        if X_step.shape[0] == 0:
            # Every epoch is NaN for at least one of this step's columns --
            # e.g. a subject with zero scored arousals/limb-movements the
            # whole night (their spline-history "time since last event" is
            # undefined everywhere) or, for a stage-restricted predictor
            # like SO_power, one whose staged epochs don't overlap that
            # channel's coverage at all. Previously this fell through to
            # deviance_analysis() -> statsmodels' fit on a 0-row array,
            # which raises `ValueError: zero-size array to reduction
            # operation maximum which has no identity` and skips the WHOLE
            # subject -- discarding every other step's already-computed
            # result over one step that has no data to fit. NaN is the
            # correct "undefined, not zero" value here (same convention
            # SleepLatency/_safe_div already use elsewhere in this file).
            print("  (0 epochs -- skipping this step's model fit, recording NaN)")
            dev_exp_model[name] = float("nan")
            dev_exp_predictor_add_one[name] = {col: float("nan") for col in X_full.columns}
            dev_exp_predictor_drop_one[name] = {col: float("nan") for col in X_full.columns}
            continue

        print("\n[6] Fitting models …")
        dev_exp_model[name], dev_exp_predictor_add_one[name], dev_exp_predictor_drop_one[name] = deviance_analysis(X_step, y_step)

    return dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one, sleep_metrics



# ── Main ──────────────────────────────────────────────────────────────────────

# Kept as the original bare filename for "batch1" (every earlier run, and
# every dashboard rebuild so far, already points at this exact path);
# any other DEVIANCE_BATCH gets its own suffixed file so a concurrent
# second batch can't checkpoint-clobber a still-running first one.
OUT_PATH = (
    "/Users/haileyduan/Documents/Project Folder/deviance_results.csv"
    if BATCH_NAME == "batch1"
    else f"/Users/haileyduan/Documents/Project Folder/deviance_results_{BATCH_NAME}.csv"
)

# Worker-process count for a ~300-subject batch run. Each subject's
# processing is independent (embarrassingly parallel), but every worker
# briefly holds a whole subject's signals (up to ~1 GB for the largest
# files) plus its zipped annotations buffer in memory at once, so this is
# capped well under the machine's 10 cores to leave headroom against the
# 16 GB of RAM rather than maximizing core usage. Empirically, 3 workers
# already drive each core to ~90-100% (mne's filtering and statsmodels'
# GLM fits are themselves multi-threaded under the hood), so a 4th worker
# would mostly add memory pressure rather than throughput -- and running
# two batches at once means splitting that budget between them, not
# handing each its own 3, hence the override for a second concurrent run.
N_WORKERS = int(os.environ.get("DEVIANCE_WORKERS", "3"))


def _process_subject(pair):
    """Worker-process entry point: run one subject end-to-end and return its
    result row (or None on failure/missing files), so main()'s
    multiprocessing pool never has to share more than picklable data across
    the process boundary.
    """
    h5_path, csv_path = pair
    if not h5_path.exists() or not csv_path.exists():
        return ("skip", h5_path.name, f"Missing file(s): {h5_path if not h5_path.exists() else csv_path}")
    try:
        dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one, sleep_metrics = run_subject(h5_path, csv_path)
    except Exception as e:
        # One subject's unexpected failure (e.g. an idiosyncratic missing
        # channel) shouldn't discard every other subject's already-
        # computed results -- report it and let main() keep going, same as
        # the missing-file case above.
        return ("skip", h5_path.name, f"{e!r}")

    row = {"subject": h5_path.name}
    row.update(sleep_metrics)
    for name in dev_exp_model:
        row[f"{name}_model_dev_exp"] = dev_exp_model[name]
        for col in dev_exp_predictor_add_one[name]:
            row[f"{name}_{col}_add"] = dev_exp_predictor_add_one[name][col]
        for col in dev_exp_predictor_drop_one[name]:
            row[f"{name}_{col}_drop"] = dev_exp_predictor_drop_one[name][col]
    return ("ok", h5_path.name, row)


def main():
    # Resume support: a subject already present (as a successful row) in an
    # existing OUT_PATH from a prior run is skipped rather than reprocessed
    # -- this run's earlier attempt may have crashed mid-way (e.g. the iCloud
    # sync incident that killed batch3/batch4 partway through), and redoing
    # already-completed subjects would waste hours of work for no benefit.
    # A subject that only ever [SKIP]ped (no row in the old CSV, since skips
    # were never written) is retried here, in case the earlier failure was
    # transient rather than a genuine data issue with that subject's files.
    rows = []
    already_done = set()
    if os.path.exists(OUT_PATH):
        prior = pd.read_csv(OUT_PATH)
        rows = prior.to_dict("records")
        already_done = set(prior["subject"])
        print(f"  Resuming: {len(already_done)} subjects already completed in {OUT_PATH}, skipping those")

    pending = [pair for pair in DATA_FILES if pair[0].name not in already_done]
    print(f"  {len(DATA_FILES)} subjects total, {len(pending)} remaining, {N_WORKERS} parallel workers")

    done = 0
    with mp.Pool(processes=N_WORKERS) as pool:
        for status, name, payload in pool.imap_unordered(_process_subject, pending):
            done += 1
            if status == "skip":
                print(f"  [{done}/{len(pending)}] [SKIP] {name}: {payload}", flush=True)
                continue
            rows.append(payload)
            print(f"  [{done}/{len(pending)}] [OK] {name} : full_model = {payload.get('full_model_model_dev_exp', float('nan')):.2f}%", flush=True)
            # Checkpoint after every completed subject so a crash or an early
            # stop partway through this multi-hour run still leaves whatever
            # has finished so far on disk, not just whatever was left in rows
            # at the very end.
            pd.DataFrame(rows).to_csv(OUT_PATH, index=False)

    print(f"\nSaved {len(rows)} rows to {OUT_PATH}")
    print("\nDone.")


def _out_path_for_batch(batch_name):
    """Same "batch1 keeps the bare filename, everything else gets a
    _<batch> suffix" convention OUT_PATH itself uses, so combine_results
    can locate each batch's results file without having to re-run this
    module once per batch (which would reset BATCH_NAME/OUT_PATH globals).
    """
    if batch_name == "batch1":
        return "/Users/haileyduan/Documents/Project Folder/deviance_results.csv"
    return f"/Users/haileyduan/Documents/Project Folder/deviance_results_{batch_name}.csv"


def combine_results(batch_names, out_path=None):
    """Stack the given batches' results CSVs into one combined file --
    e.g. combine_results(["batch1", "batch2", "batch3"]). Every batch run
    shares the same 267-column schema (same predictors, same pipeline), so
    this is a straight vertical concat, not a join; verifies that schema
    match and checks for duplicate subjects (shouldn't happen across
    batches, since each batch is a disjoint set of subject IDs) rather than
    silently producing a malformed or duplicated combined file.
    """
    if out_path is None:
        out_path = f"/Users/haileyduan/Documents/Project Folder/deviance_results_combined_{''.join(b.replace('batch', '') for b in batch_names)}.csv"

    frames = []
    columns = None
    for b in batch_names:
        path = _out_path_for_batch(b)
        if not os.path.exists(path):
            print(f"  [SKIP] {b}: no results file at {path}")
            continue
        df = pd.read_csv(path)
        if columns is None:
            columns = list(df.columns)
        elif list(df.columns) != columns:
            raise ValueError(f"{b}'s results columns don't match the other batches' -- can't stack (different pipeline version?)")
        print(f"  {b}: {df.shape[0]} rows")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    dupes = combined["subject"].duplicated().sum()
    if dupes:
        print(f"  WARNING: {dupes} duplicate subject rows across batches (kept as-is)")
    combined.to_csv(out_path, index=False)
    print(f"\nSaved {combined.shape[0]} combined rows to {out_path}")
    return combined


if __name__ == "__main__":
    # DEVIANCE_COMBINE="batch1,batch2,batch3" stacks those batches' already-
    # finished results instead of running the analysis pipeline -- e.g.:
    #   DEVIANCE_COMBINE=batch1,batch2,batch3 python3 deviance_analysis.py
    combine_arg = os.environ.get("DEVIANCE_COMBINE")
    if combine_arg:
        combine_results([b.strip() for b in combine_arg.split(",")])
    else:
        main()
