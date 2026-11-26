from itertools import groupby
import os, subprocess, warnings
from io import BytesIO
from types import SimpleNamespace
import numpy as np
import pandas as pd
from tqdm import tqdm
import h5py
import neurokit2 as nk
import statsmodels.api as sm
from firthmodels.adapters.statsmodels import FirthLogit
from joblib import Parallel, delayed

from predictors import BIN_SIZE, resolve_step_fn


def _get_df(vals, map_num2txt, fs):
    res = []
    cc = 0
    for k,l in groupby(vals):
        ll = len(list(l))
        if k in map_num2txt:
            res.append({'onset':cc/fs, 'duration':ll/fs, 'description':map_num2txt[k]})
        cc += ll
    res = pd.DataFrame(res, columns=['onset', 'duration', 'description'])
    return res


def _get_value_df(vals, fs):
    """Like _get_df, but collapses runs of a continuous value (e.g. a per-epoch model
    probability held constant across samples) into onset/duration/value rows instead of
    mapping through a description lookup."""
    res = []
    cc = 0
    for k, l in groupby(vals):
        ll = len(list(l))
        res.append({'onset': cc/fs, 'duration': ll/fs, 'value': k})
        cc += ll
    return pd.DataFrame(res, columns=['onset', 'duration', 'value'])


_EMPTY_VALUE_DF = pd.DataFrame(columns=["onset", "duration", "value"])


def _rolling_sdnn(r_times, signal_len_sec, bin_sec, window_sec=120.):
    """Causal rolling SDNN (std of NN/RR intervals in the trailing window_sec seconds,
    in ms) at every bin_sec-second bin, from a set of R-peak times (seconds).

    An RR interval is attributed to the moment its second beat occurs (i.e. the instant
    the interval becomes knowable), and only intervals attributed at or before each query
    time are used, so no future information leaks into a bin's SDNN. The first window_sec
    seconds of the recording are always NaN (not enough history yet for a full trailing
    window, regardless of how many beats happen to fall in that short a span), and any
    other bin with fewer than 2 qualifying intervals (e.g. a gap with too few beats) is
    NaN too. Uses prefix sums so every bin's SDNN is O(1) instead of rescanning the window.
    """
    if len(r_times) < 3:
        return _EMPTY_VALUE_DF
    rr = np.diff(r_times)   # seconds
    rr_end = r_times[1:]    # time each interval "completes"

    n_bins = int(signal_len_sec // bin_sec)
    query = np.arange(n_bins) * bin_sec
    idx_hi = np.searchsorted(rr_end, query, side="right")
    idx_lo = np.searchsorted(rr_end, query - window_sec, side="right")
    n = idx_hi - idx_lo

    cumsum = np.concatenate([[0.], np.cumsum(rr)])
    cumsq  = np.concatenate([[0.], np.cumsum(rr ** 2)])
    s  = cumsum[idx_hi] - cumsum[idx_lo]
    sq = cumsq[idx_hi]  - cumsq[idx_lo]

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        var  = (sq - n * mean ** 2) / (n - 1)
    sdnn_ms = np.sqrt(np.clip(var, 0., None)) * 1000.
    sdnn_ms = np.where((n >= 2) & (query >= window_sec), sdnn_ms, np.nan)

    return pd.DataFrame({"onset": query, "duration": float(bin_sec), "value": sdnn_ms})


def _get_ecg_hr_hrv_df(ecg_signal, fs, bin_sec, hrv_window_sec=120.):
    """Instantaneous heart rate (bpm) and causal rolling HRV (SDNN of the trailing
    hrv_window_sec seconds of RR intervals, in ms) from a raw ECG signal via neurokit2,
    both binned into bin_sec-second windows and sharing one R-peak detection pass.

    Polarity is checked with nk.ecg_invert on only the middle hour of the recording
    instead of the whole night: the inversion-detection step is by far the slowest part
    of the pipeline, polarity is a fixed property of the recording (a lead-wiring fact,
    not something that changes over the night), so a 1-hour sample is representative and
    ~30x faster. The same mean-centered flip nk.ecg_invert would have applied is then
    replicated on the full signal by hand if the check says it's inverted.

    If the overnight mean heart rate falls outside a physiologically plausible range
    (30-100 bpm), or peak detection fails outright (e.g. a flat/disconnected lead has no
    QRS complexes at all), the ECG is treated as unreliable and both predictors are left
    NaN (empty dataframes) rather than trusting a bad signal.
    """
    half_window = int(1800 * fs)
    center = len(ecg_signal) // 2
    lo, hi = max(0, center - half_window), min(len(ecg_signal), center + half_window)
    _, is_inverted = nk.ecg_invert(ecg_signal[lo:hi], sampling_rate=fs)
    ecg_fixed = (-1. * ecg_signal + 2. * np.nanmean(ecg_signal)) if is_inverted else ecg_signal

    ecg_cleaned = nk.ecg_clean(ecg_fixed, sampling_rate=fs)
    try:
        _, info = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs, correct_artifacts=True)
        hr = nk.ecg_rate(info, sampling_rate=fs, desired_length=len(ecg_cleaned))
    except Exception:
        return _EMPTY_VALUE_DF, _EMPTY_VALUE_DF

    if not (30. <= np.nanmean(hr) <= 100.):
        return _EMPTY_VALUE_DF, _EMPTY_VALUE_DF

    bin_samples = int(round(bin_sec * fs))
    n_bins = len(hr) // bin_samples
    hr_binned = np.nanmean(hr[:n_bins * bin_samples].reshape(n_bins, bin_samples), axis=1)
    annot_hr = pd.DataFrame({
        "onset": np.arange(n_bins) * bin_sec,
        "duration": float(bin_sec),
        "value": hr_binned,
    })

    r_times = info["ECG_R_Peaks"] / fs
    annot_hrv = _rolling_sdnn(r_times, len(ecg_signal) / fs, bin_sec, window_sec=hrv_window_sec)

    return annot_hr, annot_hrv


def get_annot_df(path_caisr, path_h5, path_bp):
    path_caisr_2 = os.path.basename(path_caisr)
    res = subprocess.run(
        f'aws s3 cp s3://arn:aws:s3:us-east-1:184438910517:accesspoint/bdsp-credentialed-access-point/{path_caisr} {path_caisr_2}',
        shell=True, check=True)#, capture_output=True
    #annot_caisr = pd.read_csv(BytesIO(res.stdout))
    annot_caisr = pd.read_csv(path_caisr_2)
    fs = 200
    annot_resp = _get_df(annot_caisr.resp_caisr.values,
        {1:'obstructive apnea', 2:'central apnea', 3:'mixed apnea', 4:'hypopnea', 5:'RERA'}, fs)
    annot_arousal = _get_df(annot_caisr.arousal_caisr.values, {1:'arousal'}, fs)
    annot_limb = pd.concat([
        #_get_df(annot_caisr.limb_caisr.values, {1:'limb'}, fs),
        _get_df(annot_caisr.plm_caisr.values, {2:'plm'}, fs),],
        axis=0, ignore_index=True)
    # CAISR's per-epoch P(N3), used as a continuous "sleep depth" proxy.
    # Value 9.0 is CAISR's sentinel for "not yet scored" (matches stage_caisr==9,
    # e.g. before enough EEG has accumulated) and is dropped rather than treated as data.
    annot_prob_n3 = _get_value_df(annot_caisr.caisr_prob_n3.values, fs)
    annot_prob_n3 = annot_prob_n3[(annot_prob_n3['value']>=0)&(annot_prob_n3['value']<=1)].reset_index(drop=True)
    annot_prob_n3['description'] = 'stage_prob_n3'

    if os.path.exists(path_caisr_2): os.remove(path_caisr_2)

    # stages and spindle
    path_h5_2 = os.path.basename(path_h5)
    if not os.path.exists(path_h5_2):
        subprocess.run(
            f'aws s3 cp s3://arn:aws:s3:us-east-1:184438910517:accesspoint/bdsp-credentialed-access-point/{path_h5} {path_h5_2}',
            shell=True, check=True)
    stage_num2txt = {5:'W', 4:'R', 3:'N1', 2:'N2', 1:'N3'}
    with h5py.File(path_h5_2, "r") as f:
        annot_stage = pd.DataFrame({
        "onset":     f["annotations/expert_1/stage/starts"][:].astype(float),
        "duration":  f["annotations/expert_1/stage/durations"][:].astype(float),
        "description": [stage_num2txt.get(x,'?') for x in f["annotations/expert_1/stage/codes"][:].astype(float)],
        })
        annot_spindle = pd.DataFrame({
        "onset":     f["features/spindles/starts"][:].astype(float),
        "duration":  f["features/spindles/duration"][:].astype(float),
        "description":['spindle']*len(f['features/spindles/starts']),
        "channel":   f["features/spindles/channel"][:].astype(str),
        "frequency": f["features/spindles/peak_frequency_hz"][:].astype(float),
        "amplitude": f["features/spindles/amplitude_uv"][:].astype(float),
        })
        edf_start_time = pd.to_datetime(f.attrs['meas_date'])
        signal_total_sec = f.attrs['duration_sec']

        # SpO2: stored as raw digitizer counts; convert to physical percent using the
        # dataset's own dig/phys min-max calibration (standard EDF-style affine scaling).
        spo2_ds = f["signals/spo2"]
        spo2_attrs = dict(spo2_ds.attrs)
        annot_spo2 = _get_value_df(spo2_ds[:], spo2_attrs['fs'])
        annot_spo2['value'] = spo2_attrs['phys_min'] + (annot_spo2['value'] - spo2_attrs['dig_min']) \
            * (spo2_attrs['phys_max'] - spo2_attrs['phys_min']) / (spo2_attrs['dig_max'] - spo2_attrs['dig_min'])
        annot_spo2['description'] = 'spo2'

        # Heart rate + HRV: raw digitizer counts -> physical uV (same affine scaling as
        # SpO2 above), then instantaneous HR and causal rolling SDNN via neurokit2 (see
        # _get_ecg_hr_hrv_df).
        ecg_ds = f["signals/ecg"]
        ecg_attrs = dict(ecg_ds.attrs)
        ecg_phys = ecg_attrs['phys_min'] + (ecg_ds[:].astype(np.float64) - ecg_attrs['dig_min']) \
            * (ecg_attrs['phys_max'] - ecg_attrs['phys_min']) / (ecg_attrs['dig_max'] - ecg_attrs['dig_min'])
        annot_hr, annot_hrv = _get_ecg_hr_hrv_df(ecg_phys, ecg_attrs['fs'], BIN_SIZE)
        annot_hr['description'] = 'heart_rate'
        annot_hrv['description'] = 'hrv_sdnn'
    annot_stage = annot_stage[annot_stage.description!='?'].reset_index(drop=True)
    annot_spindle = annot_spindle.sort_values("onset").reset_index(drop=True)
    annot_spindle = annot_spindle[(annot_spindle.frequency>=11)&(annot_spindle.frequency<=15)].reset_index(drop=True)
    # post-processing: Wolfgang's spindle detection somehow is too long
    # shrink each spindle event to half its duration, anchored to its center
    annot_spindle["onset"] = annot_spindle["onset"] + annot_spindle["duration"] / 4.
    annot_spindle["duration"] = annot_spindle["duration"] / 2.

    if os.path.exists(path_h5_2): os.remove(path_h5_2)

    # get body position
    res = subprocess.run(
        f'aws s3 cp s3://arn:aws:s3:us-east-1:184438910517:accesspoint/bdsp-credentialed-access-point/{path_bp} -',
        shell=True, capture_output=True, check=True)
    annot_bp = pd.read_csv(BytesIO(res.stdout))
    """
aaa=[(k,v) for k,v in ss.items() if k[0]=='S0001' and tuple(v.columns)==('epoch', 'time', 'duration', 'event')]
texts = []
col = 'event'
for x in tqdm(aaa):
    dff = x[1][col].astype(str).str.lower().str.replace('_','-')
    dff = dff[dff.str.strip().str.len()<30].reset_index(drop=True)
    mask = dff.str.contains(r'(?:pos|position|body)',regex=True) & dff.str.contains(r'(?:supine|back|\bs\b|left|lt|\bl\b|right|rt|\br\b|upright|prone|\bp\b|side|lateral)',regex=True) & (~dff.str.contains(r'(?:apn|mov|req)',regex=True))
    # use last occurred body pos keyword
    texts.append( dff[mask].unique() )
unique_texts=np.unique(np.concatenate(texts))

# S0001
('epoch', 'time', 'duration', 'event') # from events
('StampTimeUtc', 'StampTimeLocal', 'Text', ...) # from events
mask = dff.str.contains(r'(?:pos|position|body)',regex=True) & dff.str.contains(r'(?:supine|back|\bs\b|left|lt|\bl\b|right|rt|\br\b|upright|prone|\bp\b|side|lateral)',regex=True) & (~dff.str.contains(r'(?:apn|mov|req)',regex=True))
# use last occurred body pos keyword

# this code only uses S0001
# I0002
('Epoch', 'SaO2 Max', 'SaO2 Min', 'Heart Rate Max', 'Heart Rate Min', 'Heart Rate Avg', 'R-R Max', 'R-R Min', 'R-R Avg', 'PTT Max', 'PTT Min', 'PTT Avg', 'EtCO2 Max', 'EtCO2 Min', 'tCO2 Max', 'tCO2 Min', 'Body Position', 'Stage') # from ss
mask = dff.str.contains(r'(?:supine|back|\bs\b|left|lt|\bl\b|right|rt|\br\b|upright|prone|\bp\b|side|lateral)',regex=True)

# this code only uses S0001, I0004 is not sorted out yet
# I0004
('Start Time', 'Duration (seconds)', 'Event', 'Source') # from ss
('Time(sec)', 'Annotation') # from ss

# this code only uses S0001, I0006 is not sorted out yet
('Interval', 'Sleep_Score', 'Sleep_Stage', 'Position', 'DateTimeStamp', 'Duration', 'Location', ' ') # I0006
('SleepState', 'SleepStateTime ') # I0006
('Sleep_Stage', 'Position', 'DateTime', 'Event', 'Duration', 'Location', ' ') # I0006
('Position', 'DateTime', 'Event', 'Duration', 'Location', ' ') # I0006
    """
    if list(annot_bp.columns) == ['epoch', 'time', 'duration', 'event']:
        annot_bp = annot_bp[['time', 'duration', 'event']].rename(columns={'time':'onset', 'event':'description'})
    elif 'StampTimeLocal' in annot_bp.columns and 'Text' in annot_bp.columns:
        annot_bp['duration'] = 0
        annot_bp = annot_bp[['StampTimeLocal', 'duration', 'Text']].rename(columns={'StampTimeLocal':'onset', 'Text':'description'})
    annot_bp['description'] = annot_bp['description'].astype(str).str.lower().str.strip().str.replace('_','-')
    mask = (annot_bp['description'].str.len()<30) &\
           annot_bp['description'].str.contains(r'(?:pos|position|body)',regex=True) &\
           annot_bp['description'].str.contains(r'(?:supine|back|\bs\b|left|lt|\bl\b|right|rt|\br\b|upright|prone|\bp\b|side|lateral)',regex=True) &\
           (~annot_bp['description'].str.contains(r'(?:apn|mov|req)',regex=True))
    annot_bp = annot_bp[mask].reset_index(drop=True)
    annot_bp['x'] = ''
    val = annot_bp['description'].str.findall(r'(?:supine|back|\bs\b|left|lt|\bl\b|right|rt|\br\b|upright|prone|\bp\b|side|lateral)').str[-1]
    ids = val.str.match(r'(?:supine|back|\bs\b)')
    if ids.sum()>0: annot_bp.loc[ids, 'x'] = 'supine'
    ids = val.str.match(r'(?:left|lt|\bl\b|right|rt|\br\b|side|lateral)')
    if ids.sum()>0: annot_bp.loc[ids, 'x'] = 'lateral'
    ids = val.str.match(r'upright')
    if ids.sum()>0: annot_bp.loc[ids, 'x'] = 'upright'
    ids = val.str.match(r'prone')
    if ids.sum()>0: annot_bp.loc[ids, 'x'] = 'prone'
    annot_bp = annot_bp.drop(columns=['description']).rename(columns={'x':'description'})

    if not annot_bp.onset.astype(str).str.match(r"^[-+]?\d*\.?\d+$").all():
        annot_bp['onset'] = pd.to_datetime(annot_bp.onset).apply(lambda x: x.replace(
            year=edf_start_time.year, month=edf_start_time.month, day=edf_start_time.day,))
        annot_bp['onset'] = (annot_bp.onset-edf_start_time).dt.total_seconds()
        annot_bp.loc[annot_bp.onset<0, 'onset'] += 86400
    annot_bp['onset'] = annot_bp.onset.astype(float)

    annot_stage['type'] = 'stage'
    annot_resp['type'] = 'resp'
    annot_arousal['type'] = 'arousal'
    annot_limb['type'] = 'limb'
    annot_spindle['type'] = 'spindle'
    annot_bp['type'] = 'body_position'
    annot_prob_n3['type'] = 'stage_prob_n3'
    annot_spo2['type'] = 'spo2'
    annot_hr['type'] = 'heart_rate'
    annot_hrv['type'] = 'hrv_sdnn'
    annot_aux = pd.DataFrame([
        {'onset':0, 'duration':signal_total_sec, 'description':'signal_total_sec', 'type':'signal_total_sec'},
        {'onset':0, 'duration':0, 'description':edf_start_time.strftime('%Y-%m-%d %H:%M:%S'), 'type':'edf_start_time'},
    ])
    annot = pd.concat([annot_stage, annot_resp, annot_arousal, annot_limb, annot_spindle, annot_bp, annot_prob_n3, annot_spo2, annot_hr, annot_hrv, annot_aux], axis=0, ignore_index=True)
    return annot


def _assign_stage(event_onsets, annot_stage):
    """Sleep-stage description (from annot_stage) active at each event onset time; '' if none matches."""
    event_onsets = np.asarray(event_onsets, dtype=float)
    if len(event_onsets) == 0:
        return np.array([], dtype=object)
    order  = np.argsort(annot_stage["onset"].values)
    starts = annot_stage["onset"].values[order]
    ends   = starts + annot_stage["duration"].values[order]
    descs  = annot_stage["description"].values[order]
    idx = np.searchsorted(starts, event_onsets, side="right") - 1
    idx = np.clip(idx, 0, len(starts) - 1)
    valid = (event_onsets >= starts[idx]) & (event_onsets < ends[idx])
    return np.where(valid, descs[idx], "")


def _overlap_duration(seg_start, seg_end, other_starts, other_ends):
    """Total overlap between [seg_start, seg_end) and a set of [other_starts, other_ends) intervals."""
    if len(other_starts) == 0:
        return 0.
    lo = np.maximum(seg_start, other_starts)
    hi = np.minimum(seg_end, other_ends)
    return float(np.clip(hi - lo, 0, None).sum())


def _safe_div(a, b):
    return a / b if pd.notna(b) and b > 0 else np.nan


def get_feats(annot):
    """Sleep macrostructure, respiratory, arousal, limb-movement, body-position, and spindle
    features from an annotation dataframe with columns onset (sec from recording start),
    duration (sec), description (text label), and type (stage/resp/arousal/limb/spindle/body_position)."""
    feats = {}

    # ---- sleep macrostructure ----
    annot_stage = annot[annot['type']=='stage'].reset_index(drop=True)
    valid = annot_stage["description"].isin(["W", "N1", "N2", "N3", "R"])
    sleep = annot_stage["description"].isin(["N1", "N2", "N3", "R"])
    annot_stage["end"] = annot_stage["onset"] + annot_stage["duration"]

    tib_start = annot_stage.loc[valid, "onset"].iloc[0] if valid.any() else np.nan
    tib_end   = annot_stage.loc[valid, "end"].iloc[-1] if valid.any() else np.nan
    tib_hour  = _safe_div(tib_end - tib_start, 3600.) if valid.any() else np.nan

    n1_min   = annot_stage.loc[annot_stage["description"] == "N1", "duration"].sum() / 60.
    n2_min   = annot_stage.loc[annot_stage["description"] == "N2", "duration"].sum() / 60.
    n3_min   = annot_stage.loc[annot_stage["description"] == "N3", "duration"].sum() / 60.
    rem_min  = annot_stage.loc[annot_stage["description"] == "R",  "duration"].sum() / 60.
    nrem_min = n1_min + n2_min + n3_min
    tst_hour = (nrem_min + rem_min) / 60.
    nrem_hour, rem_hour = nrem_min / 60., rem_min / 60.

    if sleep.any():
        sleep_onset  = annot_stage.loc[sleep, "onset"].iloc[0]
        sleep_offset = annot_stage.loc[sleep, "end"].iloc[-1]
        waso_min = annot_stage.loc[(annot_stage["description"] == "W") &
                                 (annot_stage["onset"] >= sleep_onset) &
                                 (annot_stage["onset"] < sleep_offset), "duration"].sum() / 60.
        sleep_latency_min = _safe_div(sleep_onset - tib_start, 60.)
        rem_mask_stage = annot_stage["description"] == "R"
        if rem_mask_stage.any():
            first_rem_onset = annot_stage.loc[rem_mask_stage, "onset"].min()
            rem_latency_min = _safe_div(first_rem_onset - sleep_onset, 60.)
        else:
            rem_latency_min = np.nan
    else:
        sleep_onset = sleep_offset = np.nan
        waso_min = sleep_latency_min = rem_latency_min = np.nan

    tst_min = tst_hour * 60

    feats["TotalSleepTimeInHours"] = tst_hour
    feats["SleepEfficiency"]       = _safe_div(tst_hour, tib_hour) * 100.
    feats["WASOInMinutes"]         = waso_min
    feats["SleepLatencyInMinutes"] = sleep_latency_min
    feats["REMLatencyInMinutes"]   = rem_latency_min
    feats["N1TimeInMinutes"]       = n1_min
    feats["N2TimeInMinutes"]       = n2_min
    feats["N3TimeInMinutes"]       = n3_min
    feats["NREMTimeInMinutes"]     = nrem_min
    feats["REMTimeInMinutes"]      = rem_min
    feats["N1Perc"]   = _safe_div(n1_min, tst_min) * 100.
    feats["N2Perc"]   = _safe_div(n2_min, tst_min) * 100.
    feats["N3Perc"]   = _safe_div(n3_min, tst_min) * 100.
    feats["NREMPerc"] = _safe_div(nrem_min, tst_min) * 100.
    feats["REMPerc"]  = _safe_div(rem_min, tst_min) * 100.

    # ---- respiratory events ----
    apnea_or_hypopnea = {"obstructive apnea", "central apnea", "mixed apnea", "hypopnea"}

    annot_resp = annot[annot['type']=='resp'].reset_index(drop=True)
    resp_stage = _assign_stage(annot_resp["onset"].values, annot_stage)
    is_oa   = annot_resp["description"] == "obstructive apnea"
    is_ca   = annot_resp["description"] == "central apnea"
    is_hyp  = annot_resp["description"] == "hypopnea"
    is_ah   = annot_resp["description"].isin(apnea_or_hypopnea)
    stage_nrem = np.isin(resp_stage, ["N1", "N2", "N3"])
    stage_rem  = resp_stage == "R"
    ah_nrem = is_ah & stage_nrem
    ah_rem  = is_ah & stage_rem

    feats["AHI"]      = _safe_div(is_ah.sum(), tst_hour)
    feats["OAI"]      = _safe_div(is_oa.sum(), tst_hour)
    feats["CAI"]      = _safe_div(is_ca.sum(), tst_hour)
    feats['HypI']     = _safe_div(is_hyp.sum(), tst_hour)
    feats["AHI_NREM"] = _safe_div(ah_nrem.sum(), nrem_hour)
    feats["OAI_NREM"] = _safe_div((is_oa & stage_nrem).sum(), nrem_hour)
    feats["CAI_NREM"] = _safe_div((is_ca & stage_nrem).sum(), nrem_hour)
    feats['HypI_NREM'] = _safe_div((is_hyp & stage_nrem).sum(), nrem_hour)
    feats["AHI_REM"]  = _safe_div(ah_rem.sum(), rem_hour)
    feats["OAI_REM"]  = _safe_div((is_oa & stage_rem).sum(), rem_hour)
    feats["CAI_REM"]  = _safe_div((is_ca & stage_rem).sum(), rem_hour)
    feats['HypI_REM'] = _safe_div((is_hyp & stage_rem).sum(), rem_hour)
    feats["RERAI"]    = _safe_div((annot_resp["description"] == "RERA").sum(), tst_hour)

    # ---- arousals ----
    annot_arousal = annot[annot['type']=='arousal'].reset_index(drop=True)
    arousal_stage = _assign_stage(annot_arousal["onset"].values, annot_stage)
    feats["ArI"]      = _safe_div(len(annot_arousal), tst_hour)
    feats["ArI_NREM"] = _safe_div(np.isin(arousal_stage, ["N1", "N2", "N3"]).sum(), nrem_hour)
    feats["ArI_REM"]  = _safe_div((arousal_stage == "R").sum(), rem_hour)

    # ---- periodic limb movements ----
    annot_plm = annot[(annot['type']=='limb')&(annot['description']=='plm')].reset_index(drop=True)
    plm_stage = _assign_stage(annot_plm["onset"].values, annot_stage)
    feats["PLMI"]      = _safe_div(len(annot_plm), tst_hour)
    feats["PLMI_NREM"] = _safe_div(np.isin(plm_stage, ["N1", "N2", "N3"]).sum(), nrem_hour)
    feats["PLMI_REM"]  = _safe_div((plm_stage == "R").sum(), rem_hour)

    # ---- body position ----
    annot_bp = annot[annot['type']=='body_position'].sort_values("onset").reset_index(drop=True)
    if valid.any() and len(annot_bp) > 0:
        # position is held from one event until the next (or until the end of TIB); clip to [tib_start, tib_end]
        pos_starts = np.clip(annot_bp["onset"].values, tib_start, tib_end)
        pos_ends   = np.clip(np.append(annot_bp["onset"].values[1:], tib_end), tib_start, tib_end)
        pos_labels = annot_bp["description"].values
        keep = pos_ends > pos_starts
        pos_starts, pos_ends, pos_labels = pos_starts[keep], pos_ends[keep], pos_labels[keep]

        nrem_mask  = annot_stage["description"].isin(["N1", "N2", "N3"]).values
        rem_mask   = (annot_stage["description"] == "R").values
        nrem_start, nrem_end = annot_stage["onset"].values[nrem_mask], annot_stage["end"].values[nrem_mask]
        rem_start,  rem_end  = annot_stage["onset"].values[rem_mask],  annot_stage["end"].values[rem_mask]

        total_dur = {"supine": 0., "lateral": 0.}
        nrem_dur  = {"supine": 0., "lateral": 0.}
        rem_dur   = {"supine": 0., "lateral": 0.}
        for s, e, lab in zip(pos_starts, pos_ends, pos_labels):
            if lab not in total_dur:
                continue
            total_dur[lab] += e - s
            nrem_dur[lab]  += _overlap_duration(s, e, nrem_start, nrem_end)
            rem_dur[lab]   += _overlap_duration(s, e, rem_start, rem_end)

        tib_sec = tib_end - tib_start
        feats["SupinePerc"]     = _safe_div(total_dur["supine"], tib_sec) * 100.
        feats["NREMSupinePerc"] = _safe_div(nrem_dur["supine"], tib_sec) * 100.
        feats["REMSupinePerc"]  = _safe_div(rem_dur["supine"], tib_sec) * 100.
        feats["LateralPerc"]     = _safe_div(total_dur["lateral"], tib_sec) * 100.
        feats["NREMLateralPerc"] = _safe_div(nrem_dur["lateral"], tib_sec) * 100.
        feats["REMLateralPerc"]  = _safe_div(rem_dur["lateral"], tib_sec) * 100.
    else:
        feats["SupinePerc"] = feats["NREMSupinePerc"] = feats["REMSupinePerc"] = np.nan
        feats["LateralPerc"] = feats["NREMLateralPerc"] = feats["REMLateralPerc"] = np.nan

    # ---- spindles ----
    annot_sp = annot[annot['type']=='spindle'].reset_index(drop=True)
    chs = annot_sp.channel.unique()
    n2n3_min = n2_min + n3_min
    for ch in chs:
        mask = annot_sp.channel == ch
        feats[f"SpindleDensity_{ch}"]   = _safe_div(mask.sum(), n2n3_min)
        feats[f"SpindleFrequency_{ch}"] = float(np.nanmean(annot_sp.frequency[mask])) if mask.any() else np.nan
        feats[f"SpindleAmplitude_{ch}"] = float(np.nanmean(annot_sp.amplitude[mask])) if mask.any() else np.nan
        feats[f"SpindleDuration_{ch}"] = float(np.nanmean(annot_sp.duration[mask])) if mask.any() else np.nan

    return feats


def make_outcome(annot, signal_total_sec, bin_sec, target):
    edges   = np.arange(0, signal_total_sec + bin_sec, bin_sec)
    times = (edges[:-1] + edges[1:]) / 2.
    y = np.zeros_like(times)
    onsets = annot.loc[annot["description"].isin(target), "onset"].values
    bin_idx = np.searchsorted(edges, onsets, side="right") - 1
    bin_idx = np.clip(bin_idx, 0, len(times) - 1)
    y[bin_idx] = 1
    return y, times


def _independent_cols(X, cols, tol=1e-8):
    """Greedily keep columns of X[cols] (in order) that add rank; drop any
    column that's (numerically) a linear combination of earlier ones.
    Order = clinical priority order in `cols`, so ties favor the more
    basic/established predictor over a more distal, redundant one."""
    kept, Q = [], np.zeros((len(X), 0))
    for c in cols:
        v = X[c].values.astype(float)
        resid = v - Q @ (Q.T @ v) if kept else v
        if np.linalg.norm(resid) > tol * (np.linalg.norm(v) + 1e-12):
            kept.append(c)
            Q = np.hstack([Q, (resid / np.linalg.norm(resid))[:, None]])
    return kept


def deviance_analysis(X_full, y, target_name=None, run_add_drop=True):
    """
    Fit null model (constant predictor), full model, add-one per predictor, and drop-one per predictor.
    % deviance explained at model level = (dev_null − dev_full) / dev_null × 100%
    % deviance explained at predictor level (add one) = (dev_null − dev_one_predictor) / (dev_null - dev_full) × 100%
    % deviance explained at predictor level (drop one) = (dev_drop_one_predictor − dev_full) / (dev_null - dev_full) × 100%

    A predictor column that never varies for this subject (e.g. a body position or sleep
    stage that never occurred), or that is numerically a linear combination of other
    predictors already kept (e.g. two dummy-coded blocks that happen to coincide in a
    short recording), is dropped from every GLM fit, and its add-one/drop-one
    deviance-explained values are reported as NaN.

    If run_add_drop is False, only the null and full models are fit (enough for
    dev_exp_model); the per-predictor add-one/drop-one model fits are skipped entirely
    and their dicts come back empty.
    """
    if target_name is not None:
        print(target_name)

    def _fit(mat):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Xc = sm.add_constant(mat, has_constant="add")
            # y is a binary per-bin event indicator, so Firth-penalized logistic
            # regression is used instead of statsmodels' (unpenalized) Poisson GLM:
            # the stage/body-position predictors are binary and can be perfectly
            # separating in strata with zero events (e.g. no central apneas while
            # supine), which blows up unpenalized MLE. Firth's penalty keeps
            # coefficients finite in that case.

            #model = sm.GLM(y, Xc, family=sm.families.Poisson()).fit(cov_type="HC0", maxiter=300, disp=False)
            model = FirthLogit(y, Xc).fit()
            model = SimpleNamespace(deviance=-2. * model.llf)
            return model

    varying_cols = [c for c in X_full.columns if X_full[c].nunique(dropna=True) > 1]
    usable_cols = _independent_cols(X_full, varying_cols)

    try:
        dev_null = _fit(np.zeros((len(y), 0))).deviance
    except Exception as ee:
        dev_null = np.nan
    try:
        dev_full = _fit(X_full[usable_cols].values).deviance
    except Exception as ee:
        dev_full = np.nan
    dev_exp_model = (dev_null - dev_full) / dev_null * 100.

    dev_exp_predictor_add_one = {}
    dev_exp_predictor_drop_one = {}
    if run_add_drop:
        for col in X_full.columns:
            if col not in usable_cols:
                dev_exp_predictor_add_one[col] = np.nan
                dev_exp_predictor_drop_one[col] = np.nan
                continue

            try:
                dev_ = _fit(X_full[[col]].values).deviance
            except Exception as ee:
                dev_ = np.nan
            dev_exp_predictor_add_one[col] = (dev_null - dev_) / (dev_null - dev_full) * 100

            remaining = [c for c in usable_cols if c != col]
            try:
                dev_ = _fit(X_full[remaining].values).deviance if remaining else dev_null
            except Exception as ee:
                dev_ = np.nan
            dev_exp_predictor_drop_one[col] = (dev_ - dev_full) / (dev_null - dev_full) * 100

    return dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one


def run_subject(annot):
    signal_total_sec = annot[annot['description']=='signal_total_sec'].duration.iloc[0]

    # we have multiple targets
    targets = {
        'apnea_hypopnea': ["hypopnea", "obstructive apnea", "central apnea", "mixed apnea"],
        'apnea': ["obstructive apnea", "central apnea", "mixed apnea"],
        'hypopnea': ["hypopnea"],
        'obstructive_apnea': ["obstructive apnea"],
        'central_apnea': ["central apnea"], }
    y = {}
    for tn, target in targets.items():
        y[tn], times = make_outcome(annot, signal_total_sec, BIN_SIZE, target)

    # Nested/incremental steps, ordered from the slowest and most clinically established
    # structural modulators of AHI (sleep stage, body position) down to the most proximal,
    # event-specific dynamics (self-history of the respiratory events themselves and their
    # closest mechanistic neighbors): stage -> position -> circadian time -> continuous
    # sleep depth -> autonomic tone (HR, HRV) -> oxygenation/loop-gain proxy (SpO2) ->
    # self-history of apnea/hypopnea -> arousal history (tightly coupled to respiratory
    # events) -> PLM history (comorbid, looser coupling) -> spindle history (most distal:
    # a sleep-stability/arousal-threshold marker, not a respiratory driver).
    #
    # Each entry is (predictor spec, run_add_drop): run_add_drop gates the expensive
    # per-predictor add-one/drop-one model fits, which we only want for the final,
    # most comprehensive step -- the intermediate steps only need dev_exp_model to see
    # each layer's incremental gain.
    step_names = [
        ("stage_5", False),
        ("stage_5+body_position(RxSupine)", False),
        ("stage_5+body_position+time(RxSupine)", False),
        ("stage_5+body_position+time+sleep_depth(RxSupine)", False),
        ("stage_5+body_position+time+sleep_depth+heart_rate+hrv(RxSupine)", False),
        ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2(RxSupine)", False),
        ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea(RxSupine)", False),
        ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal(RxSupine)", False),
        ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm(RxSupine)", False),
        ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm+history_spindle(RxSupine)", True),
        ]

    n_jobs = min(8,len(targets))
    dev_model = {}
    dev_predictor_add_one = {}
    dev_predictor_drop_one = {}
    for name, run_add_drop in step_names:
        fn = resolve_step_fn(name)
        X_full = fn(annot, times)
        valid  = ~X_full.isna().any(axis=1)
        X_full = X_full[valid].reset_index(drop=True)
        target_names = list(targets.keys())
        res = Parallel(n_jobs=n_jobs, verbose=False)(
            delayed(deviance_analysis)(X_full, y[tn][valid], run_add_drop=run_add_drop) for tn in target_names)
        for tn, res in zip(target_names, res):
            dev_model[(tn,name)], dev_predictor_add_one[(tn,name)], dev_predictor_drop_one[(tn,name)] = res

    return dev_model, dev_predictor_add_one, dev_predictor_drop_one


def main():
    df = pd.read_csv('mastersheet.csv')
    print(f"  {len(df)} subjects")

    df = df.drop(columns=['EDFPath', 'H5Path'])
    df['CAISRAnnotPath'] = df.apply(lambda r: f'PSG/bids/{r.SiteID}/sub-{r.SiteID}{r.BDSPPatientID}/ses-{r.SessionID}/eeg/{r.CAISRAnnotPath}', axis=1)
    df2 = pd.read_csv('/data/haoqisun/dataset_HSP/all_annot_paths.csv')
    df = df.merge(df2, on=['SiteID', 'BDSPPatientID', 'SessionID'], how='inner', validate='1:1')

    ###df = df.iloc[:1].reset_index(drop=True)
    print(f"  {len(df)} subjects")

    out_path = "deviance_results3.csv"
    annot_out_dir = 'annotations'
    os.makedirs(annot_out_dir, exist_ok=True)

    for i in tqdm(range(len(df))):
        if i<1049: continue
        site = df.SiteID.iloc[i]
        sid = df.BDSPPatientID.iloc[i]
        ses = df.SessionID.iloc[i]
        path_caisr = df.CAISRAnnotPath.iloc[i]
        path_h5 = df.AnnotH5.iloc[i]
        path_annot_for_body_position = df.AnnotEvent.iloc[i]

        annot_path = os.path.join(annot_out_dir, f'{site}-{sid}-ses{ses}.csv')
        if not os.path.exists(annot_path):
            try:
                annot = get_annot_df(path_caisr, path_h5, path_annot_for_body_position)
                annot.to_csv(annot_path, index=False)
            except Exception as ee:
                print(f'{site} {sid} ses{ses}: ERROR {ee}')
                continue
        else:
            annot = pd.read_csv(annot_path)

        feats = get_feats(annot)
        for k,v in feats.items():
            df.loc[i,k] = v

        dev_exp_model, dev_exp_predictor_add_one, dev_exp_predictor_drop_one = run_subject(annot)

        # print
        print(f"\nDeviance explained : {site}-{sid}-ses{ses}")
        for name in dev_exp_model:
            name2 = '|'.join(name)
            print(f"  {name2} : model = {dev_exp_model[name]:6.2f}%")
            df.loc[i, f"{name2}_model_dev_exp"] = dev_exp_model[name]
            for col in dev_exp_predictor_add_one[name]:
                add_one  = dev_exp_predictor_add_one[name][col]
                drop_one = dev_exp_predictor_drop_one[name][col]
                print(f"      {col:12s}  add-one = {add_one:7.2f}%   drop-one = {drop_one:7.2f}%")
            for col in dev_exp_predictor_add_one[name]:
                df.loc[i, f"{name2}_{col}_add"] = dev_exp_predictor_add_one[name][col]
            for col in dev_exp_predictor_drop_one[name]:
                df.loc[i, f"{name2}_{col}_drop"] = dev_exp_predictor_drop_one[name][col]

        df.drop(columns=['CAISRAnnotPath', 'AnnotH5', 'AnnotSS', 'AnnotEvent']).to_csv(out_path, index=False)

    print("\nDone.")


if __name__ == "__main__":
    main()