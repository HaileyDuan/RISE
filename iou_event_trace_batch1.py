"""
Per-subject IoU between the actual and model-predicted apnea/hypopnea event
trace, on batch1 (n=304, already complete). Distinct from
iou_batch_analysis.py (which computes IoU of top-predictor SETS across
batches) -- this is a goodness-of-fit / event-detection metric: how much do
the true event-positive time segments overlap with the segments the fitted
model predicts as event-positive.

Follows accuracy_pilot_batch9.py's exact convention (same project, same
question family) for how "predicted" is defined, so the two are directly
comparable:
  - 30s segments (300 bins at 0.1s resolution)
  - chronological 75%/25% train/test split per subject (held-out, avoids
    in-sample optimism -- same reasoning as accuracy_pilot_batch9.py)
  - full joint model (feat_full_model), ridge-penalized Poisson GLM fit on
    the train split only
  - segment predicted probability = 1 - exp(-sum(lambda_t)) (Poisson
    P(>=1 event) over the segment), thresholded at 0.5
  - segment actual label = 1 if any true event in that segment

Where this differs from accuracy_pilot_batch9.py: that script pools every
subject's test segments into one global balanced accuracy/sensitivity/
specificity. This script instead computes IoU = TP / (TP + FP + FN) per
SUBJECT on their own test segments (i = actual positive segments,
j = predicted positive segments, IoU(i,j) = |i intersect j| / |i union j|),
then reports the median/IQR across subjects -- matching this project's
usual per-subject-then-summarize convention (same as the deviance-explained
figures).

Run: python3 iou_event_trace_batch1.py
Writes: iou_event_trace_batch1_subjects.csv, iou_event_trace_batch1_summary.txt
"""
import os

os.environ["DEVIANCE_BATCH"] = "batch1"
os.environ.setdefault("DEVIANCE_WORKERS", "3")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from multiprocessing import Pool

import deviance_analysis as da

SEGMENT_SEC = 30.0
BINS_PER_SEGMENT = int(round(SEGMENT_SEC / da.BIN_SIZE))  # 300 at 0.1s bins
TRAIN_FRAC = 0.75
THRESHOLD = 0.5
MIN_VALID_EPOCHS = BINS_PER_SEGMENT * 8


def process_subject(pair):
    h5_path, csv_path = pair
    name = h5_path.name
    try:
        signals, sig_hdrs, ann_df, total_sec = da.load_subject(h5_path, csv_path)
        y, times = da.make_outcome(ann_df, total_sec, da.BIN_SIZE)
        X_full = da.feat_full_model(signals, sig_hdrs, ann_df, times)

        valid = ~X_full.isna().any(axis=1)
        X = X_full[valid.values].reset_index(drop=True)
        y = y[valid.values]
        n = len(y)
        if n < MIN_VALID_EPOCHS:
            return ("skip", name, f"only {n} valid epochs")

        split_idx = int(n * TRAIN_FRAC)
        X_train, y_train = X.iloc[:split_idx], y[:split_idx]
        X_test, y_test = X.iloc[split_idx:], y[split_idx:]
        if y_train.sum() == 0:
            return ("skip", name, "no respiratory events in train split")

        Xc_train = sm.add_constant(X_train.values, has_constant="add")
        model = sm.GLM(y_train, Xc_train, family=sm.families.Poisson())
        res = model.fit_regularized(alpha=da.RIDGE_ALPHA, L1_wt=0.0, maxiter=300)

        Xc_test = sm.add_constant(X_test.values, has_constant="add")
        lam_test = res.predict(Xc_test)

        n_segments = len(y_test) // BINS_PER_SEGMENT
        if n_segments == 0:
            return ("skip", name, "test split shorter than one 30s segment")

        actual = np.zeros(n_segments, dtype=int)
        predicted = np.zeros(n_segments, dtype=int)
        for s in range(n_segments):
            sl = slice(s * BINS_PER_SEGMENT, (s + 1) * BINS_PER_SEGMENT)
            actual[s] = int(y_test[sl].sum() > 0)
            prob = 1.0 - np.exp(-lam_test[sl].sum())
            predicted[s] = int(prob >= THRESHOLD)

        tp = int(((actual == 1) & (predicted == 1)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())
        union = tp + fp + fn
        iou = (tp / union) if union > 0 else float("nan")

        return ("ok", name, {
            "subject": name, "n_test_segments": n_segments,
            "n_actual_positive": int(actual.sum()), "n_predicted_positive": int(predicted.sum()),
            "tp": tp, "fp": fp, "fn": fn, "iou": iou,
        })
    except Exception as e:
        return ("skip", name, repr(e))


def main():
    pairs = da.DATA_FILES
    print(f"{len(pairs)} subjects found in batch1 folder")
    n_workers = int(os.environ.get("DEVIANCE_WORKERS", "3"))

    rows = []
    skipped = []
    done = 0
    with Pool(n_workers) as pool:
        for status, name, payload in pool.imap_unordered(process_subject, pairs):
            done += 1
            if status == "ok":
                rows.append(payload)
                print(f"  [{done}/{len(pairs)}] ok   {name}  IoU={payload['iou']:.3f}  "
                      f"({payload['n_test_segments']} test segments)", flush=True)
            else:
                skipped.append((name, payload))
                print(f"  [{done}/{len(pairs)}] skip {name}: {payload}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("iou_event_trace_batch1_subjects.csv", index=False)

    valid_iou = df["iou"].dropna()
    lines = []
    lines.append(f"Subjects processed: {len(rows)} ok / {len(skipped)} skipped / {len(pairs)} total")
    lines.append(f"Subjects with a defined IoU (actual or predicted positive segments exist): {len(valid_iou)}")
    if len(valid_iou):
        lines.append(f"Median IoU: {valid_iou.median():.3f}")
        lines.append(f"Mean IoU: {valid_iou.mean():.3f}")
        lines.append(f"IQR: {valid_iou.quantile(0.25):.3f} - {valid_iou.quantile(0.75):.3f}")
        lines.append(f"Min / Max: {valid_iou.min():.3f} / {valid_iou.max():.3f}")
    else:
        lines.append("No subject had a defined IoU.")

    if skipped:
        lines.append("")
        lines.append("Skipped subjects:")
        for name, reason in skipped:
            lines.append(f"  {name}: {reason}")

    summary = "\n".join(lines)
    print("\n" + summary)
    with open("iou_event_trace_batch1_summary.txt", "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
