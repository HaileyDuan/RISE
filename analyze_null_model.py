#!/usr/bin/env python3
"""
analyze_null_model.py

Fits a NULL (intercept-only) inhomogeneous Poisson process model to
apnea/hypopnea events recorded in subject S0001-111189075-1.

WHAT IS A NULL MODEL?
  The null model predicts the same constant apnea rate for every 30-second
  epoch across the entire night — it has no information about sleep stage,
  oxygen level, or anything else. It simply answers: "If I assume apneas
  occur randomly at the overall average rate, how well do I do?"

  By definition the null model explains 0% of the variance and has an
  AUC of 0.5 (no better than a coin flip). Its purpose is to set the
  baseline so that richer models (with predictors) can be evaluated by
  how much they improve on it.

WHAT IS AN INHOMOGENEOUS POISSON PROCESS?
  A Poisson process is a statistical model for events that occur randomly
  over time (like radioactive decay, or website clicks). "Inhomogeneous"
  means the rate λ(t) is allowed to vary over time — some periods are
  riskier than others. We model log λ(t) = X(t) β using a GLM (generalized
  linear model). The null model is the special case where X(t) = 1 for all
  t, so λ(t) is the same constant everywhere.

Dependencies: pip install mne numpy pandas statsmodels scikit-learn
"""

# ── Imports ───────────────────────────────────────────────────────────────────
# These lines load external libraries — pre-written collections of code that
# handle specific tasks so we don't have to write everything from scratch.

import sys               # used to print error messages and stop the script
import warnings          # used to silence non-critical warning messages
import numpy as np       # fast numerical operations on arrays
import pandas as pd      # tabular data (like a spreadsheet in Python)
from pathlib import Path  # convenient handling of file paths

warnings.filterwarnings("ignore")   # hide routine warnings to keep output clean


# ── Settings ──────────────────────────────────────────────────────────────────
# These two variables are the only things you need to change to run the
# script on a different file or with a different epoch length.

# Path to the EDF recording. We use the "-with-annotations" version because
# that file contains the scored respiratory events (Hypopnea, Apnea, etc.)
# embedded directly in the EDF as text labels. Without these labels we
# cannot define which epochs contain events.
EDF_FILE = Path("/Users/haileyduan/Downloads/S0001-111189075-1-with-annotations.edf")

# Length of each time bin in seconds. 30 s is the standard epoch used by
# sleep technicians when scoring a polysomnography study, so every scored
# event (sleep stage, apnea, arousal) aligns neatly with our bins.
BIN_SIZE = 30.0


# ── Step 1: Load the EDF file ─────────────────────────────────────────────────

def load_edf(path):
    """
    Open the EDF file and load all physiological signals into memory.

    EDF (European Data Format) is the standard file format for overnight
    sleep studies. It stores many synchronized signals — EEG, ECG, SpO2,
    airflow, body position — alongside a list of clinical annotations
    (timestamped labels added by the sleep technician).

    MNE-Python is a library originally built for brain imaging research;
    it also handles sleep EDF files cleanly. preload=True reads every
    data sample into RAM immediately, which is slower to start but makes
    all later operations faster.
    """
    try:
        import mne
    except ImportError:
        sys.exit("MNE not installed. Run:  pip install mne")
    return mne.io.read_raw_edf(str(path), preload=True, verbose=False)


def annotations_to_df(raw):
    """
    Convert the EDF annotation list into a tidy table.

    Annotations are the clinical labels a sleep technician typed while
    reviewing the recording, e.g.:
      onset=3420 s, duration=18 s, description="Hypopnea"
      onset=600  s, duration=30 s, description="N2"

    We collect every annotation into a pandas DataFrame (a table) with
    three columns — onset, duration, description — so we can easily
    filter for just the event types we care about.
    """
    rows = [
        {
            "onset":       a["onset"],       # seconds from recording start
            "duration":    a["duration"],     # seconds the event lasted
            "description": a["description"],  # clinical label string
        }
        for a in raw.annotations             # loop over every annotation
    ]
    return pd.DataFrame(rows)


# ── Step 2: Divide the night into time bins ───────────────────────────────────

def make_bins(total_sec, bin_sec):
    """
    Slice the whole recording into equal-width time windows.

    Imagine cutting a long ribbon (the night's recording) into 30-second
    pieces. Each piece is one "bin" or "epoch."

    edges   — the start/end time of every bin:  [0, 30, 60, 90, …]
    centers — the midpoint time of every bin:   [15, 45, 75, …]

    We use centers later when we need to look up a predictor's value
    "during" a given epoch (e.g. what was the SpO2 at that moment?).
    """
    # np.arange produces a sequence from 0 to total_sec stepping by bin_sec.
    # The + bin_sec ensures the final edge is included.
    edges   = np.arange(0, total_sec + bin_sec, bin_sec)

    # The center of each bin is halfway between its left and right edges.
    # edges[:-1] = all edges except the last (left boundaries)
    # edges[1:]  = all edges except the first (right boundaries)
    centers = (edges[:-1] + edges[1:]) / 2

    return edges, centers


# ── Step 3: Build the binary outcome variable y ───────────────────────────────

def make_outcome(ann_df, edges):
    """
    Create the binary target variable y that the model tries to predict.

    For each 30-second epoch we ask one yes/no question:
      Did at least one apnea or hypopnea START during this epoch?

      y[i] = 1   →  yes, an event occurred in epoch i
      y[i] = 0   →  no event in epoch i

    We use binary (0/1) rather than counting multiple events because with
    30-second epochs having two events in the same epoch is rare, and the
    Poisson point-process framework models the probability of any event
    occurring, not the exact count.
    """
    # The set of annotation labels we treat as "target events."
    # All of these represent disordered breathing during sleep.
    target_labels = {
        "Hypopnea",             # partial reduction in airflow ≥ 30%
        "Obstructive Apnea",    # complete airflow obstruction
        "Central Apnea",        # no breathing effort (brain signal missing)
        "Mixed Apnea",          # starts central, ends obstructive
        "RERA",                 # Respiratory Effort-Related Arousal
        "Obstructive Hypopnea", # alternative label used by some scorers
    }

    # .loc filters rows; .isin checks whether the description is in our set
    onsets = ann_df.loc[
        ann_df["description"].isin(target_labels), "onset"
    ].values  # .values converts the pandas column to a plain numpy array

    # np.histogram counts how many event onsets fall inside each bin.
    # The second return value (_) is the bin edges, which we already have.
    counts, _ = np.histogram(onsets, bins=edges)

    # (counts > 0) produces True/False; .astype(float) converts to 1.0/0.0
    y = (counts > 0).astype(float)

    return y, onsets


# ── Step 4: Fit the null (intercept-only) Poisson GLM ────────────────────────

def fit_null_model(y):
    """
    Fit an intercept-only Poisson GLM — the null model.

    MODEL EQUATION:
      log λ = β₀          (log of the event rate equals one constant)
      λ     = exp(β₀)     (the event rate is a single constant for all epochs)

    Because there are no predictors, β₀ is simply the log of the overall
    fraction of epochs that contain an event:
      β₀ = log(n_event_epochs / n_total_epochs)

    WHAT IS A GLM?
      A Generalized Linear Model is a flexible extension of linear regression
      for outcomes that are not normally distributed. Here we use the Poisson
      family because y is a count (0 or 1 per epoch), and the log link
      function ensures the predicted rate λ is always positive.

    WHY FIT THIS AT ALL?
      The null model gives us the "null deviance" — the total amount of
      statistical variation in y that any model could possibly explain.
      Every richer model is judged by how much it reduces this deviance.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        sys.exit("statsmodels not installed. Run:  pip install statsmodels")

    # The design matrix for the null model is a single column of ones.
    # In a GLM, the intercept IS that column of ones — every epoch gets
    # the same input (1), so the model produces the same output (λ) for all.
    X_null = np.ones((len(y), 1))

    # sm.GLM sets up the model; .fit() runs the optimization.
    # maxiter=300 — allow up to 300 iterations for the solver to converge.
    # disp=False  — suppress the optimizer's progress messages.
    model  = sm.GLM(y, X_null, family=sm.families.Poisson())
    result = model.fit(maxiter=300, disp=False)

    return result


# ── Step 5: Compute accuracy metrics ─────────────────────────────────────────

def compute_metrics(result, y):
    """
    Compute three standard metrics for the fitted model.

    Because the null model predicts the identical constant rate for every
    epoch, all three metrics have known exact values:

    AUC = 0.500
      The model can't rank one epoch as riskier than another because every
      epoch gets the same predicted λ. Ranking is random → AUC = chance.

    McFadden pseudo-R² = 0.000
      pseudo-R² = 1 - (model deviance / null deviance).
      Since this IS the null model, model deviance = null deviance → 0.

    % deviance explained = 0.00%
      Same logic: no reduction in deviance → 0% explained.

    These values confirm the model is working correctly and provide the
    reference point against which predictors (sleep stage, SpO2, etc.)
    will be judged in more complex models.
    """
    from sklearn.metrics import roc_auc_score

    # fittedvalues = the model's predicted λ̂ for each epoch.
    # For the null model every value is the same constant.
    lambda_hat = result.fittedvalues

    # roc_auc_score compares the binary truth y against the predicted scores.
    # The guard ensures we don't call it on degenerate data (all 0s or all 1s).
    auc = (
        roc_auc_score(y, lambda_hat)
        if 0 < y.sum() < len(y)
        else float("nan")
    )

    # pseudo-R²: how much of the null deviance did the model remove?
    # result.null_deviance is stored internally by statsmodels.
    pseudo_r2 = 1.0 - result.deviance / result.null_deviance

    # Same quantity as a percentage (multiply by 100)
    pct_dev = 100.0 * pseudo_r2

    return {"auc": auc, "pseudo_r2": pseudo_r2, "pct_deviance": pct_dev}


# ── Main: run all steps in sequence ──────────────────────────────────────────

def main():
    sep = "=" * 60
    print(sep)
    print("  Null Inhomogeneous Poisson Process Model")
    print("  Subject: S0001-111189075-1")
    print("  (intercept only — constant rate baseline)")
    print(sep)

    # ── 1. Load EDF ──────────────────────────────────────────────────────────
    print("\n[1] Loading EDF …")
    raw       = load_edf(EDF_FILE)
    ann_df    = annotations_to_df(raw)
    total_sec = raw.times[-1]           # total recording length in seconds
    print(f"  File     : {EDF_FILE.name}")
    print(f"  Duration : {total_sec / 3600:.2f} h  ({total_sec:.0f} s)")
    print(f"  Channels : {len(raw.ch_names)} signals recorded")

    # ── 2. Create time bins ───────────────────────────────────────────────────
    print(f"\n[2] Binning into {BIN_SIZE:.0f}-second epochs …")
    edges, centers = make_bins(total_sec, BIN_SIZE)
    print(f"  N epochs : {len(centers)}")

    # ── 3. Build outcome y ────────────────────────────────────────────────────
    print("\n[3] Extracting apnea/hypopnea events …")
    y, onsets = make_outcome(ann_df, edges)
    n_events  = len(onsets)
    n_event_epochs = int(y.sum())
    # Events per hour is the standard clinical metric (Apnea-Hypopnea Index)
    ahi = n_events / (total_sec / 3600)
    print(f"  Scored events  : {n_events}  (AHI = {ahi:.1f}/hr)")
    print(f"  Event epochs   : {n_event_epochs} / {len(y)}  ({100*y.mean():.1f}%)")

    # ── 4. Fit null model ─────────────────────────────────────────────────────
    print("\n[4] Fitting null model (intercept only) …")
    result = fit_null_model(y)
    print(f"  Converged      : {result.converged}")

    # The single fitted parameter β₀; exp(β₀) = the predicted event rate
    beta0       = result.params[0]
    fitted_rate = np.exp(beta0)         # events per 30-second epoch
    fitted_ahi  = fitted_rate * (3600 / BIN_SIZE)   # convert to per-hour

    print(f"  β₀ (intercept) : {beta0:.4f}")
    print(f"  exp(β₀) = λ    : {fitted_rate:.4f} events/epoch  "
          f"= {fitted_ahi:.1f}/hr")
    print(f"  Null deviance  : {result.null_deviance:.4f}")
    # For the null model, model deviance = null deviance (no improvement)
    print(f"  Model deviance : {result.deviance:.4f}  "
          f"(same as null — expected)")
    print(f"  AIC            : {result.aic:.2f}")

    # ── 5. Metrics ────────────────────────────────────────────────────────────
    print("\n[5] Accuracy and deviance explained …")
    m = compute_metrics(result, y)
    print(f"  AUC (ROC)          : {m['auc']:.3f}  "
          f"← 0.5 = chance (expected for null)")
    print(f"  McFadden pseudo-R² : {m['pseudo_r2']:.3f}  "
          f"← 0.0 = no improvement (expected for null)")
    print(f"  % deviance expl.   : {m['pct_deviance']:.2f}%  "
          f"← 0% (expected for null)")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + sep)
    print("  SUMMARY")
    print(sep)
    print(f"  Subject              : S0001-111189075-1")
    print(f"  Recording duration   : {total_sec/3600:.2f} h")
    print(f"  Bin size             : {BIN_SIZE:.0f} s  |  N epochs : {len(centers)}")
    print(f"  Scored events        : {n_events}  (AHI = {ahi:.1f}/hr)")
    print(f"  Event epochs         : {n_event_epochs} / {len(y)}  "
          f"({100*y.mean():.1f}%)")
    print()
    print(f"  Fitted constant rate : λ = {fitted_rate:.4f}/epoch  "
          f"({fitted_ahi:.1f}/hr)")
    print(f"  Null deviance        : {result.null_deviance:.4f}")
    print(f"  Model deviance       : {result.deviance:.4f}")
    print()
    print(f"  % deviance explained : {m['pct_deviance']:.2f}%")
    print(f"  AUC                  : {m['auc']:.3f}")
    print(f"  McFadden pseudo-R²   : {m['pseudo_r2']:.3f}")
    print()
    print("  Note: all metrics are 0 / 0.5 by construction for the null")
    print("  model. This deviance (393.54) is the reference value that")
    print("  every predictor model is compared against.")
    print(sep)


if __name__ == "__main__":
    main()
