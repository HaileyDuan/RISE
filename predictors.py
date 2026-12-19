import re
import numpy as np
import pandas as pd
from scipy.signal import lfilter

BIN_SIZE = 1 #[second]


def feat_stage_3(annot, times):
    """3-stage model: Wake (ref), NREM, REM → [stage_NREM, stage_REM].
    Bins not covered by any staging annotation are left NaN (unstaged), not Wake."""
    label_map = {"W": 0, "N1": 1, "N2": 1, "N3": 1, "R": 2}
    codes     = np.full(len(times), -1, dtype=int)
    for _, row in annot[annot["description"].isin(label_map)].sort_values("onset").iterrows():
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        codes[(times >= row["onset"]) & (times < row["onset"] + dur)] = label_map[row["description"]]
    staged = codes != -1
    nrem = np.where(staged, (codes == 1).astype(float), np.nan)
    rem  = np.where(staged, (codes == 2).astype(float), np.nan)
    return pd.DataFrame({"NREM": nrem, "REM": rem})

def feat_stage_5(annot, times):
    """5-stage: Wake (ref), N1, N2, N3, REM → [stage_N1, stage_N2, stage_N3, stage_R].
    Drop-one comparison reverts to 3-stage rather than null.
    Bins not covered by any staging annotation are left NaN (unstaged), not Wake."""
    label_map = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
    codes     = np.full(len(times), -1, dtype=int)
    for _, row in annot[annot["description"].isin(label_map)].sort_values("onset").iterrows():
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        codes[(times >= row["onset"]) & (times < row["onset"] + dur)] = label_map[row["description"]]
    staged = codes != -1
    mat = np.full((len(times), 4), np.nan)
    for j, c in enumerate([1, 2, 3, 4]):
        mat[staged, j] = (codes[staged] == c)
    return pd.DataFrame(mat, columns=["N1", "N2", "N3", "R"])


def feat_body_position(annot, times):
    """Body-position model: Upright/other (ref), Supine, Lateral, Prone → [position_Supine, position_Lateral, position_Prone].
    Position is held from one body_position event until the next.
    Bins not covered by any body-position annotation are left NaN (untracked), not Upright."""
    annot_bp = annot[annot["type"] == "body_position"].sort_values("onset").reset_index(drop=True)
    label_map = {"upright": 0, "supine": 1, "prone": 3, "lateral": 2}#    lateral as reference
    codes = np.full(len(times), -1, dtype=int)
    if len(annot_bp) > 0:
        starts = annot_bp["onset"].values
        ends   = np.append(starts[1:], times[-1] + BIN_SIZE)
        labels = annot_bp["description"].values
        for s, e, lab in zip(starts, ends, labels):
            if lab in label_map:
                codes[(times >= s) & (times < e)] = label_map[lab]
    tracked = codes != -1
    mat = np.full((len(times), 1), np.nan)
    for j, c in enumerate([1]):
        mat[tracked, j] = (codes[tracked] == c)
    return pd.DataFrame(mat, columns=["Supine"])


def feat_time(annot, times):
    """Time-of-day predictor: clock time at each bin, expressed as a radian where
    midnight = 0 and 11:59:59pm is just before 2*pi. Unwrapped so the value keeps
    increasing across a midnight crossing instead of jumping from ~2*pi back to 0."""
    start_time = pd.to_datetime(annot[annot['type']=='edf_start_time'].description.iloc[0], format='%Y-%m-%d %H:%M:%S')
    clock_time = start_time + pd.to_timedelta(times, unit="s")
    seconds_since_midnight = (clock_time - clock_time.normalize()).total_seconds().values
    radian = np.unwrap(seconds_since_midnight / 86400. * 2 * np.pi)
    return pd.DataFrame({"TimeOfDayRadian": radian})


def _hold_last_value(annot, times, etype, colname):
    """Hold the last known 'value' from the (onset, duration, value) rows of type==etype
    at each bin in times; bins before the first / after the last known value, or in a gap
    between rows, are left NaN rather than imputed."""
    sub = annot[annot["type"] == etype].sort_values("onset").reset_index(drop=True)
    if len(sub) == 0:
        return pd.DataFrame({colname: np.full(len(times), np.nan)})
    starts = sub["onset"].values
    ends   = starts + sub["duration"].values
    vals   = sub["value"].values
    idx = np.clip(np.searchsorted(starts, times, side="right") - 1, 0, len(starts) - 1)
    valid = (times >= starts[idx]) & (times < ends[idx])
    return pd.DataFrame({colname: np.where(valid, vals[idx], np.nan)})


def feat_sleep_depth(annot, times):
    """Continuous 'sleep depth' predictor: CAISR's per-epoch P(N3) (column
    caisr_prob_n3, renamed stage_prob_n3 when the annotations are loaded), held from one scored epoch until the next. Bins with no scored
    probability yet (e.g. before enough EEG has accumulated at the start of the
    recording) are left NaN rather than imputed."""
    return _hold_last_value(annot, times, "stage_prob_n3", "SleepDepth")


def feat_spo2(annot, times):
    """SpO2 (%) predictor, held from one raw-signal plateau until the next (signals/spo2
    in the subject's h5 file, converted from digitizer counts to physical percent).
    Bins outside the SpO2 recording span, if any, are left NaN rather than imputed.
    Values below 60% are physiologically implausible (probe-off / artifact) and are
    set to NaN rather than treated as real desaturation."""
    df = _hold_last_value(annot, times, "spo2", "SpO2")
    df.loc[df["SpO2"] < 60, "SpO2"] = np.nan
    return df


def feat_heart_rate(annot, times):
    """Instantaneous heart rate (bpm) predictor, from ECG via neurokit2 (see
    _get_ecg_hr_hrv_df): each row already covers one BIN_SIZE-second window, so this
    just looks up the row containing each bin. All-NaN for the whole subject if the
    overnight mean HR failed the 30-100 bpm plausibility check (unreliable ECG)."""
    return _hold_last_value(annot, times, "heart_rate", "HeartRate")


def feat_hrv(annot, times):
    """HRV predictor: SDNN (ms) of RR intervals in the trailing 2 minutes before each
    bin, from the same R-peaks as feat_heart_rate (see _get_ecg_hr_hrv_df /
    _rolling_sdnn). Causal by construction: a bin's value only ever uses RR intervals
    that completed strictly before it, never intervals from its own or a later bin.
    All-NaN for the whole subject if the ECG failed the heart-rate plausibility check."""
    return _hold_last_value(annot, times, "hrv_sdnn", "HRV_SDNN")


def _history_active(annot, etype, edesc, times, edges, bin_sec):
    """Per-bin 'active' count for one (type, description) event stream: each event
    contributes 1 to every bin it spans, from its onset through onset+duration."""
    sub = annot.loc[(annot["type"] == etype) & (annot["description"] == edesc), ["onset", "duration"]]
    n = len(times)
    active = np.zeros(n)
    for onset, dur in zip(sub["onset"].values, sub["duration"].values):
        dur = dur if dur > 0 else bin_sec
        i0 = np.clip(np.searchsorted(edges, onset, side="right") - 1, 0, n - 1)
        i1 = np.clip(np.searchsorted(edges, onset + dur, side="left"), i0 + 1, n)
        active[i0:i1] += 1.
    return active


def _history_cols(annot, times, specs):
    """Causal exponential-decay ("EWMA") history load for each (type, description) event
    stream in specs = [(type, description, name, half_life_short, half_life_long), ...],
    emitting a '{name}_short' and '{name}_long' column per stream.

    Each event is 'active' for every bin it spans (onset through onset+duration), not
    just its onset bin, so a longer event feeds the decaying integrator for longer and
    yields a higher, more persistent history value than a brief one. history[i] is a
    causal recursion over strictly preceding bins (h[i] = decay*(active[i-1]+h[i-1])),
    so bin i's own activity never enters its own history value -> no leakage of the
    current bin's outcome into its own predictor. decay = exp(-ln(2)/half_life * bin_sec),
    so half_life is a true half-life in seconds.
    """
    bin_sec = times[1] - times[0] if len(times) > 1 else BIN_SIZE
    edges = np.concatenate([times - bin_sec / 2., [times[-1] + bin_sec / 2.]])

    cols = {}
    for etype, edesc, name, tau_short, tau_long in specs:
        active = _history_active(annot, etype, edesc, times, edges, bin_sec)
        for tau, label in ((tau_short, "short"), (tau_long, "long")):
            decay = np.exp(-np.log(2.) / tau * bin_sec)
            h = lfilter([0., decay], [1., -decay], active)
            cols[f"Hist_{name}_{label}"] = h
    return pd.DataFrame(cols)


def feat_history_apnea(annot, times):
    """Causal EWMA history load for obstructive apnea, central apnea, and hypopnea
    (half-lives 60s short / 180s long)."""
    specs = [
        ("resp", "obstructive apnea", "obstructive_apnea", 60, 180),
        ("resp", "central apnea",     "central_apnea",     60, 180),
        ("resp", "hypopnea",          "hypopnea",          60, 180),
    ]
    return _history_cols(annot, times, specs)


def feat_history_arousal(annot, times):
    """Causal EWMA history load for arousals (half-lives 5s short / 15s long)."""
    return _history_cols(annot, times, [("arousal", "arousal", "arousal", 5, 15)])


def feat_history_plm(annot, times):
    """Causal EWMA history load for periodic limb movements (half-lives 5s short / 15s long)."""
    return _history_cols(annot, times, [("limb", "plm", "plm", 5, 15)])


def feat_history_spindle(annot, times):
    """Causal EWMA history load for spindles (half-lives 3s short / 9s long)."""
    return _history_cols(annot, times, [("spindle", "spindle", "spindle", 3, 9)])


def combine_feats(*fns):
    """Wrap several feat_* functions into one that concatenates their columns horizontally."""
    def _fn(annot, times):
        return pd.concat([fn(annot, times) for fn in fns], axis=1)
    return _fn


def add_interactions(fn, terms):
    """Wrap fn(annot, times) to append product columns for each 'AxB' term in terms,
    where A and B must be columns produced by fn."""
    def _fn(annot, times):
        X = fn(annot, times)
        for term in terms:
            a, b = term.split('x')
            X[term] = X[a] * X[b]
        return X
    return _fn


def resolve_step_fn(name):
    """'a+b+c' -> combine_feats(feat_a, feat_b, feat_c); 'a' -> feat_a.
    A trailing '(AxB)' or '(AxB,CxD)' appends interaction column(s) that are the
    elementwise product of two columns produced by the base step, e.g.
    'stage_5+body_position(RxSupine)' adds a column 'RxSupine' = R * Supine."""
    m = re.match(r'^(?P<base>[^()]+?)(?:\((?P<inter>[^()]+)\))?$', name.strip())
    base_names = m.group('base').split('+')
    fns = [globals()[f"feat_{part.strip()}"] for part in base_names]
    base_fn = fns[0] if len(fns) == 1 else combine_feats(*fns)
    if m.group('inter'):
        terms = [t.strip() for t in m.group('inter').split(',')]
        return add_interactions(base_fn, terms)
    return base_fn