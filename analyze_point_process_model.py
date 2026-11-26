#!/usr/bin/env python3
"""
analyze_point_process_model.py

This script predicts when apnea (breathing stoppage) and hypopnea (shallow
breathing) events will occur during sleep, using a statistical model called
an Inhomogeneous Poisson Process.

HOW IT WORKS (plain English):
  1. We load a sleep recording file (EDF format) that contains brain waves,
     oxygen levels, heart rate, breathing signals, and body position — along
     with a list of timestamped events like "apnea occurred here."
  2. We chop the whole night into 30-second chunks (called "bins" or "epochs").
  3. For each chunk, we ask: did an apnea/hypopnea start here? (yes=1, no=0)
  4. We also measure a set of "predictors" — things happening in each chunk
     that might make an apnea more or less likely (e.g. sleep stage, low
     oxygen, recent apnea history).
  5. We fit a statistical model that learns how much each predictor raises or
     lowers the probability of an apnea in that chunk.
  6. We report how well the model predicts events and how much each predictor
     contributes.

WHAT IS NOT FEASIBLE FROM A SINGLE NIGHT'S RECORDING:
  - Patient traits like age, BMI, or overall AHI (need a separate data file)
  - Prior-night burden (would need recordings from multiple nights)
"""

# ─── IMPORTS ──────────────────────────────────────────────────────────────────
# These lines load external "libraries" — collections of pre-written code that
# do specific jobs, so we don't have to write everything from scratch.

import sys          # lets the script print error messages and stop gracefully
import warnings     # lets us silence non-critical warning messages
import numpy as np  # "numerical python" — fast math on arrays of numbers
import pandas as pd # handles tables of data (like Excel spreadsheets in Python)
from pathlib import Path          # makes it easy to work with file paths
from scipy import signal          # scientific signal-processing tools
from scipy.interpolate import interp1d  # fills in values between known data points

# Tell Python to hide routine warning messages so the output stays clean
warnings.filterwarnings("ignore")


# ─── CONFIGURABLE SETTINGS ────────────────────────────────────────────────────
# Everything in this section is meant to be changed by the user.
# You do NOT need to touch anything below this section to run the script.

# Path to the EDF sleep recording file
EDF_FILE = Path("/Users/haileyduan/Downloads/S0001-111189075-1-with-annotations.edf")

# How long each time bin is, in seconds.
# 30 seconds is the standard clinical scoring epoch for sleep studies.
# Making this larger (e.g. 60) gives fewer, more stable estimates.
# Making it smaller (e.g. 10) gives more bins but noisier estimates.
BIN_SIZE = 30.0

# PREDICTORS: which features to include in the model.
# Set any entry to False to exclude it. All others will be used.
PREDICTORS = {
    "stage":              True,   # what sleep stage is the patient in?
    "body_position":      True,   # is the patient lying on their back?
    "slow_osc_power":     True,   # how much slow brain-wave activity is there?
    "apnea_history":      True,   # how many apneas happened recently?
    "chin_emg_atonia":    True,   # how relaxed is the jaw/throat muscle?
    "oxygenation":        True,   # what is the blood oxygen level?
    "time_of_night":      True,   # how far through the night are we?
    "arousal_rate":       True,   # how often has the patient been waking up?
    "heart_rate":         True,   # what is the heart rate?
    "periodic_breathing": True,   # is there a Cheyne-Stokes breathing pattern?
}

# For the apnea history predictor, we look back at several different time
# windows. Each number below is a number of 30-second epochs to look back.
# For example, lag=4 means "count apneas in the 2 minutes before this epoch."
HISTORY_LAGS = [1, 2, 4, 8, 12, 20]

# For the arousal rate predictor, how many of the preceding epochs to count
# arousals over. 5 epochs × 30 s = 2.5 minutes look-back window.
AROUSAL_WINDOW_EPOCHS = 5

# The frequency range (in Hz) associated with Cheyne-Stokes / periodic
# breathing: oscillation periods of 12–67 seconds.
CHEYNE_STOKES_BAND = (0.015, 0.08)

# How wide a sliding window (in seconds) to use when estimating the power
# of breathing oscillations at each epoch center.
PB_WINDOW_SEC = 240


# ─── SECTION 1: LOADING DATA ──────────────────────────────────────────────────

def load_edf(path: Path):
    """
    Opens the EDF file and loads all signal data into memory.

    EDF (European Data Format) is the standard file format for storing
    overnight sleep study (polysomnography) recordings. The file contains
    many synchronized physiological signals (brain waves, heart, oxygen,
    etc.) plus a list of clinical annotations (events).

    Returns a "raw" MNE object — think of it as a big table where each row
    is a channel and each column is a time point.
    """
    try:
        import mne  # MNE is a Python library built specifically for reading
                    # and analyzing brain/physiological recordings
    except ImportError:
        sys.exit("Install mne: pip install mne")

    # read_raw_edf reads the file. preload=True loads all signal data into
    # RAM immediately (slower to start, but faster for later calculations).
    # verbose=False silences MNE's progress messages.
    raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
    return raw


def annotations_to_df(raw) -> pd.DataFrame:
    """
    Converts the EDF annotations (event timestamps) into a table.

    Annotations are clinical labels like "Hypopnea at t=3420 s, duration 18 s"
    or "Sleep stage N2 at t=600 s, duration 30 s". We collect them all into a
    pandas DataFrame — essentially a spreadsheet with three columns:
      onset      - when the event started (in seconds from recording start)
      duration   - how long the event lasted (seconds)
      description- what the event was called (e.g. "Hypopnea", "N2", "Arousal")
    """
    rows = [
        {
            "onset":       a["onset"],
            "duration":    a["duration"],
            "description": a["description"]
        }
        for a in raw.annotations  # loop over every annotation in the file
    ]
    return pd.DataFrame(rows)  # turn the list of dictionaries into a table


# ─── SECTION 2: CREATING BINS AND DEFINING THE TARGET VARIABLE ───────────────

def make_bins(total_sec: float, bin_sec: float):
    """
    Divides the recording into equal-width time bins.

    Imagine cutting a 6.5-hour ribbon into 30-second pieces. Each piece is
    one "bin." We record:
      edges   - the start and end time of each bin (like tick marks on a ruler)
      centers - the midpoint time of each bin (used to look up predictor values)

    Example with bin_sec=30 and a 90-second recording:
      edges   = [0, 30, 60, 90]
      centers = [15, 45, 75]
    """
    # np.arange creates a sequence of numbers from 0 to total_sec, stepping
    # by bin_sec. The + bin_sec ensures we include the final edge.
    edges = np.arange(0, total_sec + bin_sec, bin_sec)

    # The center of each bin is halfway between its left and right edges.
    # edges[:-1] are all edges except the last; edges[1:] are all except the first.
    centers = (edges[:-1] + edges[1:]) / 2

    return edges, centers


def apnea_event_onsets(ann_df: pd.DataFrame) -> np.ndarray:
    """
    Pulls out the start times of all apnea/hypopnea events.

    We look through the annotations table and keep only the rows whose
    description matches a respiratory event label. We print a count so you
    can see what was found, then return just the onset times as an array.
    """
    # The set of annotation labels that count as our target events
    target_labels = {
        "Hypopnea",
        "Obstructive Apnea",
        "Central Apnea",
        "Mixed Apnea",
        "RERA",               # Respiratory Effort-Related Arousal
        "Obstructive Hypopnea",
    }

    # .isin() checks each row's description against the set above
    mask = ann_df["description"].isin(target_labels)
    events = ann_df[mask]  # keep only matching rows

    # Print a summary of how many of each type were found
    print("  Event counts:")
    for line in events["description"].value_counts().to_string().splitlines():
        print("    " + line)

    # Return only the onset times as a plain numpy array of numbers
    return events["onset"].values


def bin_events(onsets: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Converts a list of event times into a binary (0/1) array, one value per bin.

    This is the "target" variable y that the model tries to predict.
    y[i] = 1 means at least one apnea/hypopnea started in bin i.
    y[i] = 0 means no such event occurred in bin i.

    We use binary (0/1) rather than counting multiple events per bin because
    with 30-second bins, having two apneas in the same bin is very rare, and
    the Poisson point-process framework interprets the probability of any event,
    not the exact count.
    """
    # np.histogram counts how many onsets fall in each bin defined by edges
    counts, _ = np.histogram(onsets, bins=edges)

    # Convert counts to 0/1: any bin with 1 or more events becomes 1
    # .astype(np.float64) converts True/False to 1.0/0.0 for the GLM
    return (counts > 0).astype(np.float64)


# ─── SECTION 3: PREDICTOR (FEATURE) FUNCTIONS ────────────────────────────────
# Each function below computes one predictor for every epoch in the recording.
# They all return a pandas DataFrame with one or more columns, one row per bin.


def feat_sleep_stage(ann_df: pd.DataFrame, centers: np.ndarray) -> pd.DataFrame:
    """
    Encodes sleep stage as a set of binary (0/1) columns.

    Sleep stages are: Wake (W), light sleep (N1), deeper sleep (N2),
    deepest sleep (N3), and REM (rapid eye movement) sleep (R).

    We use "one-hot encoding": instead of a single column with values 0-4,
    we create four separate columns — one per non-Wake stage. Each column is
    1 if the patient was in that stage during that epoch, 0 otherwise.
    Wake is the "reference category" (all four columns = 0 means Wake).

    Why one-hot? The GLM treats predictors as continuous numbers. A single
    column coded 0,1,2,3,4 would wrongly imply N3 is "four times more" than
    Wake, which is meaningless. One-hot columns avoid that assumption.
    """
    # Map each stage label to an integer code for internal use
    stage_map = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}

    # Start with all epochs coded as 0 (Wake/unscored)
    codes = np.zeros(len(centers), dtype=int)

    # Keep only rows that are sleep stage annotations, sorted by time
    stage_rows = ann_df[ann_df["description"].isin(stage_map)].sort_values("onset")

    # For each stage annotation, find which epoch centers fall within its
    # [onset, onset+duration) window and assign the stage code
    for _, row in stage_rows.iterrows():
        dur = row["duration"] if row["duration"] > 0 else BIN_SIZE
        mask = (centers >= row["onset"]) & (centers < row["onset"] + dur)
        codes[mask] = stage_map[row["description"]]

    n = len(centers)
    # Create a matrix of zeros: n rows (epochs) × 4 columns (N1, N2, N3, R)
    mat = np.zeros((n, 4), dtype=np.float64)

    # Fill each column: 1 where the epoch matches that stage code, 0 elsewhere
    for col, code in enumerate([1, 2, 3, 4]):
        mat[:, col] = (codes == code)

    return pd.DataFrame(mat, columns=["stage_N1", "stage_N2", "stage_N3", "stage_R"])


def feat_body_position(raw, centers: np.ndarray) -> pd.DataFrame:
    """
    Extracts body position at each epoch.

    The Position channel records a continuous voltage that encodes the
    patient's body orientation (back, left side, right side, prone, upright).
    Sleeping on one's back (supine) is associated with more obstructive events
    because gravity causes the tongue and soft palate to fall backward.

    We extract the position value at each epoch center using nearest-neighbor
    interpolation, then z-score the result (subtract the mean, divide by the
    standard deviation) so all predictors are on a comparable numerical scale
    before entering the GLM.
    """
    # Find which channel index corresponds to "Position"
    idx = raw.ch_names.index("Position")

    # raw[idx] returns (data, times): data is the signal values, times is
    # the time axis in seconds. .flatten() converts a 2D array to 1D.
    data, times = raw[idx]
    data = data.flatten()

    # interp1d builds an interpolation function. "nearest" means: for any
    # query time, return the value of the closest recorded time point.
    # fill_value handles queries outside the recording range gracefully.
    f = interp1d(times, data, kind="nearest", bounds_error=False,
                 fill_value=(data[0], data[-1]))

    # Evaluate the interpolation function at each epoch center
    pos = f(centers)

    # Z-score so the predictor has mean 0 and standard deviation 1
    pos_z = _zscore(pos)

    return pd.DataFrame({"body_position": pos_z})


def feat_slow_osc_power(raw, centers: np.ndarray) -> pd.DataFrame:
    """
    Computes EEG slow-oscillation power (0.5–2 Hz) in each epoch.

    Brain waves in the 0.5–2 Hz range are called "slow oscillations" and
    are most prominent during deep (N3) sleep. High slow-oscillation power
    reflects deeper sleep, which generally involves changes in upper airway
    muscle tone and may modulate apnea likelihood.

    Steps:
      1. Band-pass filter the EEG signal to keep only 0.5–2 Hz activity.
      2. Square the filtered signal to get instantaneous power.
      3. Average the power within each 30-second window.
      4. Log-transform (reduces the effect of outliers) then z-score.
    """
    # Use C3-M2 as the primary EEG channel; fall back to the first channel
    # if it is not present (makes the code work on other recordings too)
    eeg_ch = "C3-M2" if "C3-M2" in raw.ch_names else raw.ch_names[0]
    idx = raw.ch_names.index(eeg_ch)
    data, times = raw[idx]
    data = data.flatten()
    sfreq = raw.info["sfreq"]  # sampling frequency in Hz (samples per second)

    # Design a 4th-order Butterworth band-pass filter for 0.5–2 Hz.
    # signal.butter returns filter coefficients (b, a).
    b, a = signal.butter(4, [0.5, 2.0], btype="band", fs=sfreq)

    # Apply the filter forward AND backward (filtfilt) to avoid any time-shift
    # distortion — important so that the filtered signal lines up with the
    # event timestamps correctly.
    filt = signal.filtfilt(b, a, data)

    # half = half the bin width, used to define the window around each center
    half = BIN_SIZE / 2

    # For each epoch center, compute mean squared amplitude of the filtered signal
    # _time_slice (defined below) returns the array indices for that time window
    sop = np.array([
        np.mean(filt[_time_slice(times, c - half, c + half)] ** 2)
        for c in centers
    ])

    # np.log1p is log(1 + x), which handles values near 0 without producing -inf
    return pd.DataFrame({"slow_osc_power": _zscore(np.log1p(sop))})


def feat_apnea_history(y: np.ndarray, lags=HISTORY_LAGS) -> pd.DataFrame:
    """
    Counts how many apnea/hypopnea events occurred in several look-back windows.

    Apneas tend to cluster — once one occurs, more are likely soon after.
    Capturing this "history" effect mirrors what the Spindle Dynamics Toolbox
    does for sleep spindles (Chen et al. PNAS 2025).

    For each lag L (in epochs), the history feature at epoch i is:
        number of event-epochs in [i-L, i-1]   (NOT including epoch i itself)

    We compute this efficiently using a cumulative sum (prefix sum):
        cs[i] = total events from epoch 0 up to but NOT including epoch i
        count in window [i-L, i-1] = cs[i] - cs[max(0, i-L)]

    Using multiple lags (short, medium, long) lets the model learn whether
    recency (lag 1) or accumulated burden (lag 20) matters more.
    """
    # cs[0]=0, cs[1]=y[0], cs[2]=y[0]+y[1], etc.
    # Using np.concatenate([[0], ...]) prepends a zero so indexing works cleanly
    cs = np.concatenate([[0], np.cumsum(y)])

    # Create an empty matrix: one row per epoch, one column per lag value
    mat = np.zeros((len(y), len(lags)), dtype=np.float64)

    for j, lag in enumerate(lags):
        for i in range(len(y)):
            start = max(0, i - lag)  # don't go before the start of the recording
            # cs[i] - cs[start] sums y[start], y[start+1], ..., y[i-1]
            # This intentionally EXCLUDES y[i] to avoid using the current event
            # to predict itself (that would be "data leakage").
            mat[i, j] = cs[i] - cs[start]

    return pd.DataFrame(mat, columns=[f"hist_lag{l}" for l in lags])


def feat_chin_emg(raw, centers: np.ndarray) -> pd.DataFrame:
    """
    Measures chin muscle activity (EMG) in each epoch.

    The chin EMG (electromyogram) records electrical activity from the
    genioglossus and other submental muscles. High activity = muscle tone;
    low activity = atonia (muscle paralysis). Atonia normally occurs during
    REM sleep and is associated with reduced upper-airway muscle support,
    increasing the likelihood of obstruction.

    We compute root-mean-square (RMS) amplitude — a standard measure of
    signal energy — within each epoch, then z-score. Lower z-scored values
    indicate more atonia.
    """
    # Gracefully handle recordings that don't have a chin EMG channel
    if "CHIN1-CHIN2" not in raw.ch_names:
        return pd.DataFrame({"chin_emg_rms": np.zeros(len(centers))})

    idx = raw.ch_names.index("CHIN1-CHIN2")
    data, times = raw[idx]
    data = data.flatten()
    half = BIN_SIZE / 2

    # RMS = sqrt(mean(x^2)): the standard way to measure the "size" of a
    # signal that oscillates around zero (like an EMG signal)
    rms = np.array([
        np.sqrt(np.mean(data[_time_slice(times, c - half, c + half)] ** 2))
        for c in centers
    ])

    return pd.DataFrame({"chin_emg_rms": _zscore(rms)})


def feat_oxygenation(raw, centers: np.ndarray) -> pd.DataFrame:
    """
    Extracts blood oxygen saturation (SpO2) at each epoch.

    SpO2 is measured by pulse oximetry and reflects how well the lungs are
    supplying oxygen to the blood (normal ≈ 95–100%). During apneas, breathing
    stops and SpO2 drops. Low SpO2 before or during an epoch may signal that a
    previous apnea has just ended and another is likely soon.

    The SpO2 sensor originally records at 8 Hz. MNE upsamples it to 256 Hz
    for consistency with other channels, but the upsampled values carry no
    extra information — they are just interpolated. We therefore average
    across the full 30-second window to get a stable epoch-level estimate,
    then z-score.
    """
    idx = raw.ch_names.index("SpO2")
    data, times = raw[idx]
    data = data.flatten()
    half = BIN_SIZE / 2

    spo2 = np.array([
        np.mean(data[_time_slice(times, c - half, c + half)])
        for c in centers
    ])

    return pd.DataFrame({"spo2": _zscore(spo2)})


def feat_time_of_night(centers: np.ndarray, total_sec: float) -> pd.DataFrame:
    """
    Creates a predictor that simply tracks how far through the night we are.

    Apnea frequency can change across the night: REM sleep (when apneas are
    often worse) tends to occur more in the second half of the night.
    This predictor captures any such smooth trend without needing to know
    the exact sleep architecture.

    We normalize to [0, 1] so the first epoch = 0 and the last ≈ 1.
    """
    return pd.DataFrame({"time_of_night": centers / total_sec})


def feat_arousal_rate(ann_df: pd.DataFrame, edges: np.ndarray,
                      window: int = AROUSAL_WINDOW_EPOCHS) -> pd.DataFrame:
    """
    Counts how many arousals (brief awakenings) occurred in recent epochs.

    Arousals can fragment sleep architecture and are often associated with
    respiratory events. A high recent arousal rate may indicate unstable sleep
    with more respiratory events to come.

    We first count arousals per 30-second bin (using np.histogram), then
    apply a rolling sum over the preceding `window` bins, using a prefix sum
    for efficiency. We look only backward, never at the current or future bins.
    """
    # Get the onset times of all annotated arousals
    onsets = ann_df.loc[ann_df["description"] == "Arousal", "onset"].values

    # Count how many arousals fall in each 30-second bin
    counts, _ = np.histogram(onsets, bins=edges)

    n = len(counts)
    # Build a prefix sum: cs[i] = total arousals in bins 0 through i-1
    cs = np.concatenate([[0], np.cumsum(counts)])

    # For each epoch i, sum arousals in the `window` bins before it
    rate = np.array(
        [cs[i] - cs[max(0, i - window)] for i in range(n)],
        dtype=float
    )

    return pd.DataFrame({"arousal_rate": _zscore(rate)})


def feat_heart_rate(raw, centers: np.ndarray) -> pd.DataFrame:
    """
    Estimates heart rate (bpm) from the ECG signal at each epoch.

    Heart rate changes during apneas in a characteristic pattern:
    it slows during the apnea (bradycardia) and accelerates when breathing
    resumes (tachycardia). Elevated or variable heart rate may therefore
    predict upcoming events.

    Steps:
      1. Band-pass filter the ECG to 5–15 Hz, which isolates the sharp
         R-wave peaks (the tall spikes in an ECG trace).
      2. Square the filtered signal so all values are positive and peaks
         stand out more clearly.
      3. Find peaks with a minimum gap of 350 ms (maximum ~170 bpm).
      4. Compute instantaneous heart rate as 60 / (time between peaks).
      5. Remove unrealistic values (<30 or >200 bpm).
      6. Linearly interpolate to epoch centers and z-score.
    """
    if "ECG-V2" not in raw.ch_names:
        return pd.DataFrame({"heart_rate": np.zeros(len(centers))})

    idx = raw.ch_names.index("ECG-V2")
    data, times = raw[idx]
    data = data.flatten()
    sfreq = raw.info["sfreq"]

    # Band-pass filter and square to make R-peaks stand out
    b, a = signal.butter(4, [5.0, 15.0], btype="band", fs=sfreq)
    sq = signal.filtfilt(b, a, data) ** 2

    # Minimum distance between peaks in samples (350 ms refractory period)
    min_dist = int(0.35 * sfreq)

    # Find local maxima (R-peaks). height threshold keeps only prominent peaks.
    peaks, _ = signal.find_peaks(sq, distance=min_dist,
                                  height=np.percentile(sq, 90))

    if len(peaks) < 10:
        # Too few R-peaks detected — ECG quality is likely poor; return zeros
        print("    Warning: few R-peaks detected; heart_rate predictor zeroed.")
        return pd.DataFrame({"heart_rate": np.zeros(len(centers))})

    # np.diff computes differences between consecutive elements:
    # rr[i] = time of peak[i+1] - time of peak[i] = the RR interval in seconds
    rr = np.diff(times[peaks])
    hr = 60.0 / rr          # convert RR interval (seconds) to bpm
    hr_times = times[peaks[1:]]  # timestamps for each HR estimate

    # Remove biologically impossible values
    ok = (hr >= 30) & (hr <= 200)
    hr, hr_times = hr[ok], hr_times[ok]

    if len(hr) < 5:
        return pd.DataFrame({"heart_rate": np.zeros(len(centers))})

    # Build a linear interpolation function so we can query HR at any time
    f = interp1d(hr_times, hr, kind="linear",
                 bounds_error=False, fill_value=(hr[0], hr[-1]))

    # Evaluate at epoch centers
    hr_bins = f(centers)

    return pd.DataFrame({"heart_rate": _zscore(hr_bins)})


def feat_periodic_breathing(raw, centers: np.ndarray) -> pd.DataFrame:
    """
    Estimates how much "periodic" (cyclically waxing-and-waning) breathing
    is present around each epoch.

    In Cheyne-Stokes respiration and other forms of periodic breathing,
    airflow oscillates with a period of roughly 12–67 seconds. This pattern
    reflects unstable respiratory control (high "loop gain") and is strongly
    associated with central and obstructive apneas.

    We estimate this by computing the power spectral density (PSD) of the
    PTAF airflow signal within a 4-minute sliding window centered on each
    epoch, then integrating the PSD over the Cheyne-Stokes frequency band
    (0.015–0.08 Hz). Welch's method is used for PSD estimation because it
    averages multiple overlapping segments, reducing noise.

    Because the relevant frequencies are very low (< 0.08 Hz), we first
    downsample the airflow signal from 256 Hz to 2 Hz — this drastically
    speeds up the computation without losing any relevant information
    (the Nyquist theorem says 2 Hz is more than sufficient to capture
    oscillations up to 0.08 Hz × 2 = 0.16 Hz).
    """
    # Use PTAF (nasal pressure transducer) as it captures airflow more cleanly
    # than the thermistor (AirFlow channel); fall back if PTAF is absent
    ch = "PTAF" if "PTAF" in raw.ch_names else "AirFlow"
    idx = raw.ch_names.index(ch)
    data, times = raw[idx]
    data = data.flatten()
    sfreq = raw.info["sfreq"]

    half_win = PB_WINDOW_SEC / 2       # half the window width in seconds
    lo, hi = CHEYNE_STOKES_BAND        # lower and upper frequency limits

    pb = np.zeros(len(centers))        # will hold the periodic breathing power

    for i, c in enumerate(centers):
        # Extract the segment of airflow signal within the ±half_win window
        sl = _time_slice(times, c - half_win, c + half_win)
        seg = data[sl]

        if len(seg) < 64:
            # Too few samples (e.g. near the start/end of recording): skip
            continue

        # Downsample: take every ds_factor-th sample to get ~2 Hz
        # int(sfreq / 2.0) samples must be skipped to go from sfreq to 2 Hz
        ds_factor = max(1, int(sfreq / 2.0))
        seg_ds = seg[::ds_factor]       # slicing with step = ds_factor
        fs_ds = sfreq / ds_factor       # effective sample rate after downsampling

        # Welch PSD: splits seg_ds into overlapping windows, computes FFT on each,
        # and averages. nperseg controls the trade-off between frequency resolution
        # and stability.
        nperseg = min(len(seg_ds), 256)
        freqs, psd = signal.welch(seg_ds, fs=fs_ds, nperseg=nperseg)

        # Select frequency bins that fall within the Cheyne-Stokes band
        mask = (freqs >= lo) & (freqs <= hi)

        if mask.any():
            # np.trapezoid integrates the PSD curve over the selected frequencies
            # using the trapezoidal rule — essentially the area under the curve
            pb[i] = np.trapezoid(psd[mask], freqs[mask])

    # Log-transform to compress the range (periodic breathing power can span
    # many orders of magnitude), then z-score
    return pd.DataFrame({"periodic_breathing": _zscore(np.log1p(pb))})


# ─── UTILITY FUNCTIONS ────────────────────────────────────────────────────────

def _time_slice(times: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """
    Returns the array indices where the times array falls in [t0, t1).

    np.where returns indices where the condition is True.
    This is used repeatedly above to extract the portion of a signal
    that corresponds to a particular time window.
    """
    return np.where((times >= t0) & (times < t1))[0]


def _zscore(x: np.ndarray) -> np.ndarray:
    """
    Standardizes an array to have mean 0 and standard deviation 1.

    Formula: z = (x - mean(x)) / std(x)

    Why? The GLM fits one coefficient (beta) per predictor. If predictors
    are on wildly different scales (e.g. SpO2 in the 90s vs. apnea history
    counts near 0), the optimizer can struggle and coefficients become hard
    to compare. Z-scoring puts every predictor on the same "standard" scale.

    The guard `(s if s > 0 else 1.0)` prevents division by zero if the
    signal is completely flat (constant value → std = 0).
    """
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


# ─── SECTION 4: MODEL FITTING ─────────────────────────────────────────────────

def fit_poisson_glm(X: np.ndarray, y: np.ndarray):
    """
    Fits a Poisson Generalized Linear Model (GLM) to the data.

    The GLM is the statistical heart of this script. It finds a set of
    coefficients (betas) such that:

        log(probability of apnea in epoch t) = beta_0
                                             + beta_1 × predictor_1(t)
                                             + beta_2 × predictor_2(t)
                                             + ...

    A positive beta means "this predictor increases apnea probability."
    A negative beta means "this predictor decreases apnea probability."
    beta_0 (the intercept) captures the baseline rate.

    We use the Poisson family because our outcome y is a count (0 or 1
    events per bin) — Poisson regression is designed for count outcomes.
    The log link ensures the predicted rate is always positive.

    sm.add_constant prepends a column of 1s to X so the intercept is
    automatically estimated.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        sys.exit("Install statsmodels: pip install statsmodels")

    # Add a constant (intercept) column to the design matrix
    Xc = sm.add_constant(X, has_constant="add")

    # Specify Poisson family with default log link
    model = sm.GLM(y, Xc, family=sm.families.Poisson())

    # .fit() runs the optimization (iteratively reweighted least squares)
    # maxiter=300 allows up to 300 iterations before giving up
    result = model.fit(maxiter=300, disp=False)
    return result


def compute_deviance_explained(X_df: pd.DataFrame, y: np.ndarray,
                                col_groups: dict) -> dict:
    """
    Quantifies how much each predictor contributes to the model's fit
    using nested model deviance comparisons.

    WHAT IS DEVIANCE?
    Deviance is a measure of how poorly a model fits the data — lower is better.
    It generalizes the familiar "sum of squared residuals" concept to non-Normal
    models like Poisson regression.

    THE COMPARISON APPROACH (drop-one method):
    1. Fit the FULL model (all predictors) → record full_deviance
    2. For each predictor group, fit a REDUCED model (all predictors except
       that group) → record reduced_deviance
    3. The difference  reduced_deviance - full_deviance  tells you how much
       the model gets WORSE when you remove that predictor.
    4. Express this as a percentage of null_deviance (the deviance of a model
       with NO predictors at all, just the average rate).

    A larger percentage = that predictor is more important.

    Note: full_result.null_deviance is the deviance of the intercept-only model,
    which statsmodels computes internally and stores for us.
    """
    import statsmodels.api as sm

    def _fit(Xmat):
        """Helper: add intercept column and fit Poisson GLM."""
        Xc = sm.add_constant(Xmat, has_constant="add")
        return sm.GLM(y, Xc, family=sm.families.Poisson()).fit(
            maxiter=300, disp=False
        )

    # Fit the full model with all predictors
    full = _fit(X_df.values)

    # statsmodels automatically computes null_deviance = deviance of intercept-only model
    null_dev = full.null_deviance
    full_dev = full.deviance

    per_pred = {}
    all_cols = list(X_df.columns)

    # Loop over each predictor group (e.g. "stage" maps to ["stage_N1", "stage_N2", ...])
    for name, cols in col_groups.items():
        # All columns EXCEPT the ones belonging to this predictor group
        reduced_cols = [c for c in all_cols if c not in cols]

        if not reduced_cols:
            # Edge case: if removing this predictor leaves nothing, skip
            per_pred[name] = dict(dev_reduction=np.nan, pct_null=np.nan)
            continue

        try:
            # Fit the reduced model
            red = _fit(X_df[reduced_cols].values)

            # How much worse does the model get without this predictor?
            dr = red.deviance - full_dev

            # Express as a percentage of total null deviance
            per_pred[name] = dict(dev_reduction=dr, pct_null=100 * dr / null_dev)
        except Exception:
            # If the reduced model fails to converge for any reason, record NaN
            per_pred[name] = dict(dev_reduction=np.nan, pct_null=np.nan)

    return dict(
        null_deviance=null_dev,
        full_deviance=full_dev,
        total_reduction=null_dev - full_dev,
        pct_total=100 * (null_dev - full_dev) / null_dev,
        per_predictor=per_pred,
        full_model=full,   # pass the fitted model object forward for metrics
    )


def compute_metrics(full_result, y: np.ndarray) -> dict:
    """
    Computes two accuracy metrics for the fitted model.

    AUC (Area Under the ROC Curve):
      A value between 0.5 and 1.0. It answers: "If I pick one epoch that had
      an apnea and one that did not, how often does the model correctly assign
      higher probability to the apnea epoch?"
        0.5 = no better than chance
        1.0 = perfect discrimination

    McFadden's pseudo-R²:
      Analogous to R² in linear regression but for GLMs.
        0 = the predictors explain nothing beyond the null model
        1 = perfect fit
        0.1–0.2 is considered a reasonable fit in behavioral/clinical models
      Formula: 1 - (full_deviance / null_deviance)
    """
    from sklearn.metrics import roc_auc_score

    # fittedvalues are the model's predicted rates (λ̂) for each epoch
    lambda_hat = full_result.fittedvalues

    # roc_auc_score compares the binary outcome y against the predicted rates
    auc = roc_auc_score(y, lambda_hat) if 0 < y.sum() < len(y) else np.nan

    # McFadden's pseudo-R²
    pseudo_r2 = 1.0 - full_result.deviance / full_result.null_deviance

    return {"auc": auc, "pseudo_r2_mcfadden": pseudo_r2}


# ─── SECTION 5: MAIN PIPELINE ─────────────────────────────────────────────────
# This is the function that runs when you execute the script. It calls all the
# functions defined above in sequence, prints progress, and reports results.

def main():
    sep = "=" * 64
    print(sep)
    print(" Apnea/Hypopnea Onset — Inhomogeneous Poisson Process Model")
    print(sep)

    # ── Step 1: Load the EDF file ──
    print("\n[1] Loading EDF …")
    raw = load_edf(EDF_FILE)
    ann_df = annotations_to_df(raw)
    total_sec = raw.times[-1]  # total recording duration in seconds
    sfreq = raw.info["sfreq"]  # master sample rate (Hz)
    print(f"  Duration : {total_sec/3600:.2f} h  |  Master sfreq : {sfreq} Hz")
    print(f"  Channels : {raw.ch_names}")

    # ── Step 2: Divide the night into 30-second bins ──
    print(f"\n[2] Binning (bin_size = {BIN_SIZE:.0f} s) …")
    edges, centers = make_bins(total_sec, BIN_SIZE)
    print(f"  N bins   : {len(centers)}")

    # ── Step 3: Build the binary outcome variable y ──
    print("\n[3] Extracting apnea/hypopnea events …")
    ah_onsets = apnea_event_onsets(ann_df)
    y = bin_events(ah_onsets, edges)
    print(f"  Event bins: {int(y.sum())} / {len(y)}  ({100*y.mean():.1f}%)")

    # ── Step 4: Compute all active predictors ──
    print("\n[4] Extracting predictors …")

    # Each tuple is (predictor_name, function_that_computes_it).
    # The order here determines the column order in the design matrix.
    steps = [
        ("stage",              lambda: feat_sleep_stage(ann_df, centers)),
        ("body_position",      lambda: feat_body_position(raw, centers)),
        ("slow_osc_power",     lambda: feat_slow_osc_power(raw, centers)),
        ("apnea_history",      lambda: feat_apnea_history(y)),
        ("chin_emg_atonia",    lambda: feat_chin_emg(raw, centers)),
        ("oxygenation",        lambda: feat_oxygenation(raw, centers)),
        ("time_of_night",      lambda: feat_time_of_night(centers, total_sec)),
        ("arousal_rate",       lambda: feat_arousal_rate(ann_df, edges)),
        ("heart_rate",         lambda: feat_heart_rate(raw, centers)),
        ("periodic_breathing", lambda: feat_periodic_breathing(raw, centers)),
    ]

    all_feat_dfs = {}   # stores the computed DataFrame for each predictor
    col_groups = {}     # maps predictor name → list of its column names in X
    ordered_names = []  # tracks which predictors were actually computed

    for name, fn in steps:
        # Skip this predictor if it's set to False in PREDICTORS
        if not PREDICTORS.get(name, False):
            continue
        print(f"  {name} …", end=" ", flush=True)
        df = fn()                          # compute the predictor DataFrame
        all_feat_dfs[name] = df
        col_groups[name] = list(df.columns)
        ordered_names.append(name)
        print(f"-> {list(df.columns)}")

    # ── Step 5: Assemble the design matrix X ──
    # pd.concat glues all the predictor DataFrames side by side (axis=1 = columns)
    X = pd.concat([all_feat_dfs[k] for k in ordered_names], axis=1)
    print(f"\n[5] Design matrix: {X.shape[0]} bins × {X.shape[1]} features")
    print(f"    Columns: {list(X.columns)}")

    # Remove any epoch where at least one predictor value is missing (NaN)
    valid = ~X.isna().any(axis=1)  # True for rows with no NaN
    X_v = X[valid].reset_index(drop=True)
    y_v = y[valid]
    print(f"    Valid bins after NaN removal: {valid.sum()}")

    # ── Step 6: Fit the Poisson GLM ──
    print("\n[6] Fitting Poisson GLM …")
    full_fit = fit_poisson_glm(X_v.values, y_v)
    print(f"  Converged : {full_fit.converged}")  # did the optimizer find a solution?
    print(f"  AIC       : {full_fit.aic:.1f}")    # lower AIC = better trade-off of fit vs. complexity
    print(f"  Deviance  : {full_fit.deviance:.2f}  (df={full_fit.df_resid})")

    # ── Step 7: Compute deviance explained per predictor ──
    print("\n[7] Deviance explained per predictor (nested drop-one models) …")
    dev_res = compute_deviance_explained(X_v, y_v, col_groups)

    print(f"\n  Null deviance : {dev_res['null_deviance']:.2f}")
    print(f"  Full deviance : {dev_res['full_deviance']:.2f}")
    print(f"  Total expl.   : {dev_res['total_reduction']:.2f} "
          f"({dev_res['pct_total']:.1f}% of null)")

    # Sort predictors from most to least important
    sorted_pp = sorted(
        dev_res["per_predictor"].items(),
        key=lambda kv: kv[1]["pct_null"] if not np.isnan(kv[1]["pct_null"]) else -1,
        reverse=True,
    )

    # Print a formatted table
    hdr = f"  {'Predictor':<25} {'Dev. reduction':>15}  {'% null dev':>10}"
    print("\n" + hdr)
    print("  " + "-" * (len(hdr) - 2))
    for name, v in sorted_pp:
        dr  = v["dev_reduction"]
        pct = v["pct_null"]
        print(f"  {name:<25} {dr:>15.2f}  {pct:>9.1f}%")

    # ── Step 8: Report accuracy metrics ──
    print("\n[8] Accuracy metrics …")
    metrics = compute_metrics(dev_res["full_model"], y_v)
    print(f"  AUC (ROC)          : {metrics['auc']:.3f}")
    print(f"  McFadden pseudo-R² : {metrics['pseudo_r2_mcfadden']:.3f}")

    # ── Final summary ──
    print("\n" + sep)
    print(" SUMMARY")
    print(sep)
    print(f"  EDF file           : {EDF_FILE.name}")
    print(f"  Recording duration : {total_sec/3600:.2f} h")
    print(f"  Bin size           : {BIN_SIZE:.0f} s  |  N bins : {valid.sum()}")
    print(f"  Apnea/hypopnea     : {int(y_v.sum())} events  "
          f"({100*y_v.mean():.1f}% of bins)")
    print()
    print(f"  AUC (ROC)              : {metrics['auc']:.3f}")
    print(f"  McFadden pseudo-R²     : {metrics['pseudo_r2_mcfadden']:.3f}")
    print(f"  Total deviance expl.   : {dev_res['pct_total']:.1f}%")
    print()
    print("  Predictor contributions (drop-one, sorted):")
    for name, v in sorted_pp:
        pct = v["pct_null"]
        # Draw a simple bar: one block character per 2 percentage points
        bar = "█" * max(0, int(pct / 2)) if not np.isnan(pct) else ""
        print(f"    {name:<23}: {pct:5.1f}%  {bar}")
    print(sep)


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
# This block means: "only run main() if this file is executed directly."
# If someone imports this file as a module into another script, main() will
# NOT run automatically — which is standard Python practice.
if __name__ == "__main__":
    main()
