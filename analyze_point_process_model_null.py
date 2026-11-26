#!/usr/bin/env python3
"""
analyze_point_process_model_null.py

A sleep-stage-only Inhomogeneous Poisson Process model for predicting
apnea/hypopnea onset.  This serves as a "null" (baseline) model that
captures only the broad effect of sleep state on respiratory event timing,
before any finer physiological predictors are added.

SLEEP STAGES USED:
  W    — Wakefulness                    (reference category)
  NREM — Non-REM sleep (N1 + N2 + N3)  (one indicator column)
  REM  — REM sleep                      (one indicator column)

  N1, N2, and N3 are merged into a single NREM category because this
  null model is intentionally coarse: we only ask whether the patient is
  awake, in non-REM sleep, or in REM sleep — not how deep the NREM is.

APPROACH (mirrors MATLAB Spindle Dynamics Toolbox, Chen et al. PNAS 2025):
  Step 1  Load EDF recording and event annotations.
  Step 2  Divide the night into 30-second bins (standard clinical epoch).
  Step 3  Build binary outcome y: 1 if an apnea/hypopnea started in that bin.
  Step 4  Build design matrix X with two columns: [NREM_flag, REM_flag].
          Wake is the reference — when both flags are 0, the patient is awake.
  Step 5  Fit null model  (intercept only)    → null deviance
  Step 6  Fit stage model (intercept + stage) → stage deviance
  Step 7  Report: deviance explained, pseudo-R², AUC, and event rates per stage.

WHAT IS DEVIANCE?
  Deviance measures how poorly the model fits the data.  Lower = better.
  % deviance explained = how much the model reduced the "badness of fit"
  compared to a model that knows absolutely nothing (the null model).

  Formula (matching MATLAB toolbox's compute_dev_exp.m):
      dev_explained = (dev_null - dev_stage) / dev_null × 100 %

DEPENDENCIES:
  pip install mne numpy scipy pandas statsmodels scikit-learn
"""

import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")


# ─── CONFIGURATION ────────────────────────────────────────────────────────────
# Change EDF_FILE to point to your recording, and BIN_SIZE if you want
# coarser or finer time resolution.

EDF_FILE = Path("/Users/haileyduan/Downloads/S0001-111189075-1-with-annotations.edf")

# Duration of each time bin in seconds.
# 30 s is the standard clinical epoch used in sleep scoring.
BIN_SIZE = 30.0


# ─── SECTION 1: LOAD DATA ────────────────────────────────────────────────────

def load_edf(path: Path):
    """
    Open the EDF sleep-study file and load all signals into memory.

    MNE-Python reads the EDF format and gives us a "raw" object — think of
    it as a big spreadsheet where every row is a physiological channel
    (EEG, ECG, SpO2, …) and every column is a time point.
    """
    try:
        import mne
    except ImportError:
        sys.exit("MNE not found.  Run:  pip install mne")
    raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
    return raw


def annotations_to_df(raw) -> pd.DataFrame:
    """
    Convert the EDF annotations list into a tidy table with three columns:
      onset       — event start time in seconds from recording start
      duration    — how long the event lasted (seconds)
      description — the clinical label, e.g. "Hypopnea" or "N2"
    """
    rows = [
        {
            "onset":       a["onset"],
            "duration":    a["duration"],
            "description": a["description"],
        }
        for a in raw.annotations
    ]
    return pd.DataFrame(rows)


# ─── SECTION 2: BINS AND OUTCOME VARIABLE ────────────────────────────────────

def make_bins(total_sec: float, bin_sec: float):
    """
    Slice the recording into equal-width time bins.

    Returns:
      edges   — boundary times of each bin  (length = n_bins + 1)
      centers — midpoint time of each bin   (length = n_bins)

    Example for a 90-second recording with bin_sec = 30:
      edges   = [0, 30, 60, 90]
      centers = [15, 45, 75]
    """
    edges   = np.arange(0, total_sec + bin_sec, bin_sec)
    centers = (edges[:-1] + edges[1:]) / 2
    return edges, centers


def get_apnea_onsets(ann_df: pd.DataFrame) -> np.ndarray:
    """
    Pull out the start times of all scored apnea and hypopnea events.

    We cast a wide net to include all respiratory event types that a sleep
    technician might score in a standard polysomnography study.
    """
    target_labels = {
        "Hypopnea",
        "Obstructive Apnea",
        "Central Apnea",
        "Mixed Apnea",
        "RERA",               # Respiratory Effort-Related Arousal
        "Obstructive Hypopnea",
    }
    mask   = ann_df["description"].isin(target_labels)
    events = ann_df[mask]

    print("  Apnea/hypopnea event breakdown:")
    for line in events["description"].value_counts().to_string().splitlines():
        print("    " + line)

    return events["onset"].values


def bin_events(onsets: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    Convert a list of event onset times into a binary array, one value per bin.

      y[i] = 1  →  at least one event started in bin i
      y[i] = 0  →  no event in bin i

    np.histogram counts events per bin; (counts > 0) converts to 0/1.
    """
    counts, _ = np.histogram(onsets, bins=edges)
    return (counts > 0).astype(np.float64)


# ─── SECTION 3: SLEEP STAGE PREDICTOR ────────────────────────────────────────

def get_stage_coarse(ann_df: pd.DataFrame, centers: np.ndarray) -> np.ndarray:
    """
    Assign each epoch to one of three coarse sleep stages:
      0 = Wake  (W)          — the reference category
      1 = NREM  (N1+N2+N3)  — any non-REM sleep
      2 = REM   (R)          — REM sleep

    Sleep stage annotations are stored as consecutive entries, each with an
    onset time and a duration covering one or more 30-second epochs.  We
    loop through them in time order and assign stage codes to all epoch
    centers that fall inside each annotation's time window.

    Epochs that fall outside any annotated window (e.g. the technician had
    not yet started scoring) remain coded 0 (Wake/unscored) — a conservative
    choice, since the patient is typically awake at the start and end of a
    study.
    """
    # Internal code for each annotation label
    # N1, N2, N3 all map to 1 (NREM)
    label_to_code = {
        "W":  0,   # Wake
        "N1": 1,   # NREM light
        "N2": 1,   # NREM moderate  } all three merge into NREM = 1
        "N3": 1,   # NREM deep      }
        "R":  2,   # REM
    }

    # Start every epoch as Wake (code 0)
    codes = np.zeros(len(centers), dtype=int)

    # Keep only rows with a recognised stage label, sorted by onset time
    stage_rows = (
        ann_df[ann_df["description"].isin(label_to_code)]
        .sort_values("onset")
    )

    for _, row in stage_rows.iterrows():
        # If duration is missing or zero, assume a single 30-second epoch
        dur  = row["duration"] if row["duration"] > 0 else BIN_SIZE
        end  = row["onset"] + dur

        # Find all epoch centers that fall inside this annotation's window
        in_window = (centers >= row["onset"]) & (centers < end)
        codes[in_window] = label_to_code[row["description"]]

    return codes   # integer array: 0 = Wake, 1 = NREM, 2 = REM


def build_stage_design_matrix(stage_codes: np.ndarray) -> pd.DataFrame:
    """
    Convert the integer stage codes into a two-column design matrix.

    We use "dummy coding" (also called one-hot encoding):
      NREM_flag[i] = 1 if epoch i is NREM, else 0
      REM_flag[i]  = 1 if epoch i is REM,  else 0

    When both flags are 0, the epoch is Wake — the reference category.
    The GLM intercept then represents the log-rate of events during Wake,
    and the two stage coefficients represent how NREM and REM change that rate.

    Why not use a single column coded 0/1/2?
    Because that would imply "REM is twice as extreme as NREM" numerically,
    which is an unfounded assumption.  Dummy columns avoid this problem.
    """
    n = len(stage_codes)
    X = pd.DataFrame({
        "NREM": (stage_codes == 1).astype(float),
        "REM":  (stage_codes == 2).astype(float),
    })
    return X


# ─── SECTION 4: DESCRIPTIVE STATISTICS ───────────────────────────────────────

def event_rates_per_stage(y: np.ndarray, stage_codes: np.ndarray,
                           bin_sec: float) -> pd.DataFrame:
    """
    Compute the observed apnea/hypopnea rate for each sleep stage.

    We report:
      n_epochs   — how many 30-second epochs were spent in that stage
      n_events   — how many of those epochs contained at least one event
      rate_pct   — percentage of epochs with an event
      rate_per_h — events per hour (a more clinical unit: like AHI per stage)

    This gives an intuitive feel for how strongly sleep stage relates to
    event likelihood before any formal modelling.
    """
    stage_names = {0: "Wake", 1: "NREM", 2: "REM"}
    rows = []
    for code, name in stage_names.items():
        mask      = (stage_codes == code)
        n_epochs  = int(mask.sum())
        n_events  = int(y[mask].sum())
        rate_pct  = 100 * n_events / n_epochs if n_epochs > 0 else 0.0
        # (n_events / n_epochs) events per 30-s bin × (3600 / 30) bins per hour
        rate_ph   = (n_events / n_epochs) * (3600 / bin_sec) if n_epochs > 0 else 0.0
        rows.append({
            "Stage":          name,
            "N epochs":       n_epochs,
            "N event-epochs": n_events,
            "Event rate (%)": round(rate_pct, 1),
            "Rate (per hr)":  round(rate_ph,  1),
        })
    return pd.DataFrame(rows)


# ─── SECTION 5: MODEL FITTING ─────────────────────────────────────────────────

def fit_poisson_glm(X: np.ndarray, y: np.ndarray):
    """
    Fit a Poisson Generalized Linear Model (GLM).

    The model equation is:
        log λ(t) = β₀ + β₁ · NREM(t) + β₂ · REM(t)

    where λ(t) is the predicted probability of an event in epoch t.

      β₀ (intercept) — log event rate during Wake
      β₁ (NREM coef) — how much log-rate changes in NREM vs Wake
      β₂ (REM coef)  — how much log-rate changes in REM  vs Wake

    Positive β means that stage has MORE events than Wake.
    Negative β means FEWER events than Wake.

    sm.add_constant prepends a column of 1s to X so the intercept β₀ is
    estimated automatically.  maxiter=300 allows up to 300 optimization
    steps before the solver gives up.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        sys.exit("statsmodels not found.  Run:  pip install statsmodels")

    Xc     = sm.add_constant(X, has_constant="add")
    model  = sm.GLM(y, Xc, family=sm.families.Poisson())
    result = model.fit(maxiter=300, disp=False)
    return result


# ─── SECTION 6: DEVIANCE ANALYSIS ────────────────────────────────────────────

def compute_deviance_analysis(X_df: pd.DataFrame, y: np.ndarray) -> dict:
    """
    Nested model comparison, mirroring MATLAB compute_dev_exp.m.

    Three models are compared in sequence:

    MODEL 0  Null model — intercept only, no predictors.
             Predicts the same constant rate λ for every epoch.
             Deviance = dev_null.

    MODEL 1  Stage model — intercept + NREM flag + REM flag.
             Predicts a different rate λ for each sleep stage.
             Deviance = dev_stage.

    MODEL 1a Drop-NREM — intercept + REM only.
             Measures the unique contribution of the NREM predictor.

    MODEL 1b Drop-REM  — intercept + NREM only.
             Measures the unique contribution of the REM predictor.

    REPORTED QUANTITIES:
      % deviance explained (stage vs null):
          = (dev_null - dev_stage) / dev_null × 100
          Mirrors the MATLAB formula:  devr_sta / dev0

      % deviance for NREM (drop-one):
          = (dev_drop_NREM - dev_stage) / dev_null × 100
          How much worse the model gets when NREM is removed.

      % deviance for REM (drop-one):
          = (dev_drop_REM  - dev_stage) / dev_null × 100
    """
    import statsmodels.api as sm

    def _fit_glm(design_matrix: np.ndarray):
        """Add intercept and fit Poisson GLM; return result object."""
        Xc = sm.add_constant(design_matrix, has_constant="add")
        return sm.GLM(y, Xc, family=sm.families.Poisson()).fit(
            maxiter=300, disp=False
        )

    # ── Null model: no predictors ──────────────────────────────────────────
    # We pass a column of zeros; sm.add_constant will add the intercept.
    # Equivalently, full_result.null_deviance stores this value, but we fit
    # it explicitly so we can print convergence info and inspect it.
    null_result  = _fit_glm(np.zeros((len(y), 1)))
    dev_null     = null_result.deviance

    # ── Full stage model: NREM + REM ──────────────────────────────────────
    stage_result = _fit_glm(X_df.values)
    dev_stage    = stage_result.deviance

    # ── Drop-one models ───────────────────────────────────────────────────
    # Remove NREM column, keep REM
    drop_nrem_result = _fit_glm(X_df[["REM"]].values)
    dev_drop_nrem    = drop_nrem_result.deviance

    # Remove REM column, keep NREM
    drop_rem_result  = _fit_glm(X_df[["NREM"]].values)
    dev_drop_rem     = drop_rem_result.deviance

    # ── Deviance reduction quantities ─────────────────────────────────────
    # Total reduction when going from null → stage model
    total_reduction  = dev_null - dev_stage

    # Drop-one marginal contributions (extra deviance when predictor is removed)
    nrem_contribution = dev_drop_nrem - dev_stage  # how much worse without NREM
    rem_contribution  = dev_drop_rem  - dev_stage  # how much worse without REM

    # Express as percentage of null deviance (MATLAB formula: devr / dev0)
    pct_total = 100 * total_reduction    / dev_null if dev_null > 0 else 0.0
    pct_nrem  = 100 * nrem_contribution  / dev_null if dev_null > 0 else 0.0
    pct_rem   = 100 * rem_contribution   / dev_null if dev_null > 0 else 0.0

    return {
        "null_result":       null_result,
        "stage_result":      stage_result,
        "dev_null":          dev_null,
        "dev_stage":         dev_stage,
        "total_reduction":   total_reduction,
        "pct_total":         pct_total,
        "pct_nrem":          pct_nrem,
        "pct_rem":           pct_rem,
        "nrem_contribution": nrem_contribution,
        "rem_contribution":  rem_contribution,
    }


# ─── SECTION 7: ACCURACY METRICS ─────────────────────────────────────────────

def compute_accuracy(stage_result, y: np.ndarray) -> dict:
    """
    Compute two complementary accuracy metrics for the stage model.

    AUC (Area Under the ROC Curve):
      Ranges from 0.5 (chance) to 1.0 (perfect).
      Interpretation: if we randomly pick one epoch with an apnea and one
      without, AUC is the probability the model correctly ranks the apnea
      epoch as higher-risk.
      > 0.7  is generally considered acceptable discrimination.

    McFadden pseudo-R²:
      Ranges from 0 (null model) to 1 (perfect).
      Formula: 1 - dev_stage / dev_null
      Values of 0.1–0.2 are considered a "good" fit in clinical models.
      Unlike R² in linear regression, values above 0.4 are rare and
      indicate a very strong predictor.

    Sensitivity / Specificity at the optimal threshold:
      We find the threshold on λ̂(t) that maximises sensitivity + specificity,
      then report both. This gives an intuitive sense of practical performance.
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    lambda_hat = stage_result.fittedvalues   # predicted rate per epoch

    auc = (
        roc_auc_score(y, lambda_hat)
        if 0 < y.sum() < len(y)
        else float("nan")
    )

    pseudo_r2 = 1.0 - stage_result.deviance / stage_result.null_deviance

    # Find the threshold that maximises (sensitivity + specificity)
    fpr, tpr, thresholds = roc_curve(y, lambda_hat)
    best_idx  = np.argmax(tpr - fpr)   # Youden's J statistic
    best_sens = tpr[best_idx]
    best_spec = 1.0 - fpr[best_idx]

    return {
        "auc":          auc,
        "pseudo_r2":    pseudo_r2,
        "sensitivity":  best_sens,
        "specificity":  best_spec,
    }


# ─── SECTION 8: COEFFICIENT INTERPRETATION ───────────────────────────────────

def interpret_coefficients(stage_result) -> pd.DataFrame:
    """
    Extract and display the fitted GLM coefficients with 95% confidence
    intervals, expressed as relative rate ratios (exponentiated betas).

    The model estimates log λ = β₀ + β₁·NREM + β₂·REM, so:
      exp(β₀)              = event rate during Wake (events per bin)
      exp(β₁)              = rate RATIO of NREM vs Wake
      exp(β₂)              = rate RATIO of REM  vs Wake

    A rate ratio of 2.0 means "twice as many events as Wake."
    A rate ratio of 0.5 means "half as many events as Wake."

    We also report the p-value from a Wald test: if p < 0.05, we can be
    reasonably confident the predictor genuinely shifts the event rate.
    """
    names = ["Intercept (Wake rate)", "NREM vs Wake", "REM vs Wake"]

    rows = []
    for i, name in enumerate(names):
        beta   = stage_result.params[i]
        se     = stage_result.bse[i]
        pval   = stage_result.pvalues[i]
        # 95% confidence interval on the log scale, then exponentiated
        ci_lo  = np.exp(beta - 1.96 * se)
        ci_hi  = np.exp(beta + 1.96 * se)
        rows.append({
            "Parameter":       name,
            "Rate ratio":      round(np.exp(beta), 3),
            "95% CI lower":    round(ci_lo, 3),
            "95% CI upper":    round(ci_hi, 3),
            "p-value":         f"{pval:.4f}",
        })

    return pd.DataFrame(rows)


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────

def main():
    sep = "=" * 66

    print(sep)
    print("  Apnea/Hypopnea Point Process — Sleep Stage Null Model")
    print("  Stages: Wake (reference)  |  NREM (N1+N2+N3)  |  REM")
    print(sep)

    # ── 1. Load EDF ─────────────────────────────────────────────────────────
    print("\n[1] Loading EDF …")
    raw      = load_edf(EDF_FILE)
    ann_df   = annotations_to_df(raw)
    total_sec = raw.times[-1]
    print(f"  File     : {EDF_FILE.name}")
    print(f"  Duration : {total_sec / 3600:.2f} h")
    print(f"  Channels : {raw.ch_names}")

    # ── 2. Create time bins ──────────────────────────────────────────────────
    print(f"\n[2] Creating {BIN_SIZE:.0f}-second bins …")
    edges, centers = make_bins(total_sec, BIN_SIZE)
    n_bins = len(centers)
    print(f"  Total bins : {n_bins}")

    # ── 3. Define outcome variable y ────────────────────────────────────────
    print("\n[3] Extracting apnea/hypopnea events …")
    onsets = get_apnea_onsets(ann_df)
    y      = bin_events(onsets, edges)
    print(f"  Event bins : {int(y.sum())} / {n_bins}  ({100 * y.mean():.1f}%)")

    # ── 4. Assign coarse sleep stages ───────────────────────────────────────
    print("\n[4] Assigning coarse sleep stages …")
    stage_codes = get_stage_coarse(ann_df, centers)

    # Count how many epochs are in each stage
    for code, name in [(0, "Wake"), (1, "NREM"), (2, "REM")]:
        n = int((stage_codes == code).sum())
        print(f"  {name:<6}: {n} epochs  ({n * BIN_SIZE / 60:.1f} min)")

    # ── 5. Build design matrix X ────────────────────────────────────────────
    print("\n[5] Building design matrix …")
    X = build_stage_design_matrix(stage_codes)
    print(f"  Shape  : {X.shape[0]} bins × {X.shape[1]} columns")
    print(f"  Columns: {list(X.columns)}")
    print("  (Wake = reference: both columns = 0)")

    # ── 6. Descriptive event rates per stage ────────────────────────────────
    print("\n[6] Observed event rates per stage …")
    rates_df = event_rates_per_stage(y, stage_codes, BIN_SIZE)
    print(rates_df.to_string(index=False))

    # ── 7. Fit null model and stage model ───────────────────────────────────
    print("\n[7] Fitting Poisson GLMs …")

    print("  Null model  (intercept only) …", end=" ", flush=True)
    null_fit = fit_poisson_glm(np.zeros((n_bins, 1)), y)
    print(f"converged={null_fit.converged}  deviance={null_fit.deviance:.2f}")

    print("  Stage model (NREM + REM) …",     end=" ", flush=True)
    stage_fit = fit_poisson_glm(X.values, y)
    print(f"converged={stage_fit.converged}  deviance={stage_fit.deviance:.2f}")

    # ── 8. Deviance analysis ────────────────────────────────────────────────
    print("\n[8] Deviance analysis …")
    dev = compute_deviance_analysis(X, y)

    print(f"\n  Null deviance  (intercept only) : {dev['dev_null']:.2f}")
    print(f"  Stage deviance (NREM + REM)     : {dev['dev_stage']:.2f}")
    print(f"  Deviance reduction              : {dev['total_reduction']:.2f}")
    print(f"  % deviance explained (total)    : {dev['pct_total']:.2f}%")

    print(f"\n  Drop-one contributions:")
    print(f"    NREM predictor alone : {dev['nrem_contribution']:.2f}  ({dev['pct_nrem']:.2f}% of null)")
    print(f"    REM  predictor alone : {dev['rem_contribution']:.2f}  ({dev['pct_rem']:.2f}% of null)")

    # ── 9. Accuracy metrics ─────────────────────────────────────────────────
    print("\n[9] Accuracy metrics …")
    acc = compute_accuracy(dev["stage_result"], y)
    print(f"  AUC (ROC)            : {acc['auc']:.3f}")
    print(f"  McFadden pseudo-R²   : {acc['pseudo_r2']:.3f}")
    print(f"  Sensitivity (best λ) : {acc['sensitivity']:.3f}")
    print(f"  Specificity (best λ) : {acc['specificity']:.3f}")

    # ── 10. Coefficient table ───────────────────────────────────────────────
    print("\n[10] Fitted model coefficients (as rate ratios) …")
    coef_df = interpret_coefficients(dev["stage_result"])
    print(coef_df.to_string(index=False))
    print()
    print("  Interpretation:")
    print("    Rate ratio > 1  →  more events than Wake")
    print("    Rate ratio < 1  →  fewer events than Wake")
    print("    p < 0.05        →  statistically significant effect")

    # ── Summary ─────────────────────────────────────────────────────────────
    print("\n" + sep)
    print("  SUMMARY")
    print(sep)
    print(f"  File                      : {EDF_FILE.name}")
    print(f"  Recording duration        : {total_sec / 3600:.2f} h")
    print(f"  Bin size                  : {BIN_SIZE:.0f} s  ({n_bins} total bins)")
    print(f"  Apnea/hypopnea events     : {int(y.sum())} event-bins "
          f"({100 * y.mean():.1f}% of bins)")
    print()
    print(f"  --- Model comparison ---")
    print(f"  Null deviance             : {dev['dev_null']:.2f}   (intercept only)")
    print(f"  Stage deviance            : {dev['dev_stage']:.2f}   (NREM + REM)")
    print(f"  Deviance explained        : {dev['pct_total']:.2f}%")
    print()
    print(f"  --- Per-predictor (drop-one) ---")
    print(f"  NREM contribution         : {dev['pct_nrem']:.2f}% of null deviance")
    print(f"  REM  contribution         : {dev['pct_rem']:.2f}% of null deviance")
    print()
    print(f"  --- Prediction accuracy ---")
    print(f"  AUC (ROC)                 : {acc['auc']:.3f}")
    print(f"  McFadden pseudo-R²        : {acc['pseudo_r2']:.3f}")
    print(f"  Sensitivity               : {acc['sensitivity']:.3f}")
    print(f"  Specificity               : {acc['specificity']:.3f}")
    print(sep)


if __name__ == "__main__":
    main()
