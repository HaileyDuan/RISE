"""
Per-subject IoU between the actual and model-predicted apnea/hypopnea event
trace, on ALL currently-completed subjects pooled from batch2/batch3/batch8
(expanded version of iou_event_trace_small_sample.py's ~21-subject sample).

batch1's raw h5 files no longer exist on disk (deleted after processing,
same as noted in rebuild_artifact_all.py's comments), so it can't be used
here. batch2/3/8 are the only batches whose raw files remain, and they're
currently being processed by the ongoing deviance_analysis.py background
runs -- to avoid duplicating in-flight work or racing a checkpoint write,
this script only touches subjects that ALREADY have a completed row in
their batch's deviance_results_batch{N}.csv, and uses just 1 worker to
minimize competing with those still-running jobs.

Same methodology as iou_event_trace_batch1.py (see that file's docstring
for the full write-up): held-out 75/25 split, full joint model, ridge
Poisson GLM, 30s segments, predicted prob = 1-exp(-sum(lambda)) @ 0.5
threshold, IoU = TP/(TP+FP+FN) per subject.

Run: python3 iou_event_trace_batch2_3_8_full.py
Writes: iou_event_trace_batch2_3_8_full_subjects.csv, iou_event_trace_batch2_3_8_full_summary.txt
"""
import os

os.environ.setdefault("DEVIANCE_WORKERS", "1")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
from multiprocessing import Pool

import deviance_analysis as da

SEGMENT_SEC = 30.0
BINS_PER_SEGMENT = int(round(SEGMENT_SEC / da.BIN_SIZE))
TRAIN_FRAC = 0.75
THRESHOLD = 0.5
MIN_VALID_EPOCHS = BINS_PER_SEGMENT * 8
PROJECT_DIR = Path("/Users/haileyduan/Documents/Project Folder")
N_PER_BATCH = None  # all currently-completed subjects per batch

BATCHES = {
    "batch2": "deviance_results_batch2.csv",
    "batch3": "deviance_results_batch3.csv",
    "batch8": "deviance_results_batch8.csv",
}


def build_sample_pairs():
    pairs = []
    for batch_name, results_csv in BATCHES.items():
        completed = set(pd.read_csv(PROJECT_DIR / results_csv)["subject"])
        batch_dir = PROJECT_DIR / batch_name
        candidates = sorted(
            (h5, h5.with_name(h5.stem + "_caisr_annotations.csv.zip"))
            for h5 in batch_dir.glob("*.h5")
            if h5.name in completed and h5.with_name(h5.stem + "_caisr_annotations.csv.zip").exists()
        )
        chosen = candidates if N_PER_BATCH is None else candidates[:N_PER_BATCH]
        print(f"{batch_name}: {len(completed)} completed, sampling {len(chosen)}")
        pairs.extend(chosen)
    return pairs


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
    pairs = build_sample_pairs()
    print(f"{len(pairs)} subjects sampled total")
    n_workers = int(os.environ.get("DEVIANCE_WORKERS", "1"))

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
    df.to_csv("iou_event_trace_batch2_3_8_full_subjects.csv", index=False)

    lines = []
    lines.append(f"Subjects processed: {len(rows)} ok / {len(skipped)} skipped / {len(pairs)} total")
    if len(rows):
        valid_iou = df["iou"].dropna()
        lines.append(f"Subjects with a defined IoU: {len(valid_iou)}")
        if len(valid_iou):
            lines.append(f"Median IoU: {valid_iou.median():.3f}")
            lines.append(f"Mean IoU: {valid_iou.mean():.3f}")
            lines.append(f"IQR: {valid_iou.quantile(0.25):.3f} - {valid_iou.quantile(0.75):.3f}")
            lines.append(f"Min / Max: {valid_iou.min():.3f} / {valid_iou.max():.3f}")
    else:
        lines.append("No subject produced a result.")

    if skipped:
        lines.append("")
        lines.append("Skipped subjects:")
        for name, reason in skipped:
            lines.append(f"  {name}: {reason}")

    summary = "\n".join(lines)
    print("\n" + summary)
    with open("iou_event_trace_batch2_3_8_full_summary.txt", "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
