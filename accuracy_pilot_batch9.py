"""
Segment-level classification-accuracy pilot, built to be as directly
comparable as possible to Wang, Koprinska & Jeffries (IEEE JBHI 2023)'s
sleep-apnea *prediction* accuracy, without changing what the main
deviance_analysis.py pipeline does.

Why this is a separate script rather than an addition to deviance_analysis.py:
the main pipeline answers "which physiological factors explain event risk,"
fit per-subject on that subject's ENTIRE night (no train/test split -- an
inferential decomposition, not a held-out evaluation). Wang et al. answer a
different question -- "can a model classify a future 30s window as
apnea/normal" -- evaluated with a genuine held-out test split and reported
as accuracy/sensitivity/specificity on a class-balanced sample. Getting a
comparable number means replicating THEIR task, which requires a real
held-out split and segment-level (not per-bin) labels -- hence this script.

Design (matched to Wang et al. section III/IV as closely as our modeling
approach allows):
  - Segment length: 30s (300 bins at our 0.1s resolution), same as theirs.
  - Held-out split: chronological 75% train / 25% test PER SUBJECT (first
    75% of the night trains the model, last 25% is scored) -- avoids the
    in-sample optimism the main pipeline's full-night fit would have if
    reused directly for classification.
  - Model: the same joint full-model Poisson GLM (ridge alpha=RIDGE_ALPHA)
    deviance_analysis.py already fits, refit here on the train split only.
  - Segment risk: predicted bin-level rates lambda_t are causal (history
    predictors only look backward), aggregated to segment-level probability
    via the standard Poisson-process identity P(>=1 event) = 1 - exp(-sum(lambda_t)).
  - Balancing: pooled test segments across all subjects are subsampled to
    50/50 normal/OSA, matching Wang et al.'s near-exact 23,078/23,077 split
    (they balance BEFORE evaluation; we do the same).
  - Threshold: 0.5 on segment probability (their implicit 2-class-softmax
    threshold), reported as accuracy/sensitivity/specificity to match their
    Table I format directly.

Run: python3 accuracy_pilot_batch9.py
Writes: accuracy_pilot_batch9_segments.csv (raw per-segment true/pred),
        accuracy_pilot_batch9_summary.txt (headline numbers + skipped subjects)
"""
import os

os.environ["DEVIANCE_BATCH"] = "batch9"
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
MIN_VALID_EPOCHS = BINS_PER_SEGMENT * 8  # need a handful of test segments to be worth scoring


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

        rows = []
        for s in range(n_segments):
            sl = slice(s * BINS_PER_SEGMENT, (s + 1) * BINS_PER_SEGMENT)
            seg_true = int(y_test[sl].sum() > 0)
            seg_prob = 1.0 - np.exp(-lam_test[sl].sum())
            rows.append((name, seg_true, seg_prob))
        return ("ok", name, rows)
    except Exception as e:
        return ("skip", name, repr(e))


def main():
    pairs = da.DATA_FILES
    print(f"{len(pairs)} subjects found in batch9 folder")
    n_workers = int(os.environ.get("DEVIANCE_WORKERS", "3"))

    all_segments = []
    skipped = []
    with Pool(n_workers) as pool:
        for status, name, payload in pool.imap_unordered(process_subject, pairs):
            if status == "ok":
                all_segments.extend(payload)
                print(f"  ok   {name}  -> {len(payload)} test segments")
            else:
                skipped.append((name, payload))
                print(f"  skip {name}: {payload}")

    seg_df = pd.DataFrame(all_segments, columns=["subject", "true", "prob"])
    seg_df.to_csv("accuracy_pilot_batch9_segments.csv", index=False)

    pos = seg_df[seg_df["true"] == 1]
    neg = seg_df[seg_df["true"] == 0]
    n_bal = min(len(pos), len(neg))

    lines = []
    lines.append(f"Subjects processed: {len(pairs) - len(skipped)} ok / {len(skipped)} skipped / {len(pairs)} total")
    lines.append(f"Raw test segments: {len(seg_df)} ({len(pos)} OSA, {len(neg)} normal)")

    if n_bal == 0:
        lines.append("Cannot balance -- one class has zero test segments. No accuracy computed.")
    else:
        pos_bal = pos.sample(n=n_bal, random_state=0)
        neg_bal = neg.sample(n=n_bal, random_state=0)
        bal = pd.concat([pos_bal, neg_bal])

        pred = (bal["prob"].values >= THRESHOLD).astype(int)
        true = bal["true"].values
        tp = int(((pred == 1) & (true == 1)).sum())
        tn = int(((pred == 0) & (true == 0)).sum())
        fp = int(((pred == 1) & (true == 0)).sum())
        fn = int(((pred == 0) & (true == 1)).sum())

        accuracy = (tp + tn) / len(bal) * 100
        sensitivity = tp / (tp + fn) * 100 if (tp + fn) > 0 else float("nan")
        specificity = tn / (tn + fp) * 100 if (tn + fp) > 0 else float("nan")

        lines.append(f"Balanced test set: {len(bal)} segments ({n_bal} OSA, {n_bal} normal)")
        lines.append(f"Threshold: {THRESHOLD}")
        lines.append(f"Accuracy: {accuracy:.2f}%")
        lines.append(f"Sensitivity: {sensitivity:.2f}%")
        lines.append(f"Specificity: {specificity:.2f}%")
        lines.append(f"(For reference, Wang et al. 2023 best model: 83.86% accuracy / 82.93% sensitivity / 85.95% specificity)")

    if skipped:
        lines.append("")
        lines.append("Skipped subjects:")
        for name, reason in skipped:
            lines.append(f"  {name}: {reason}")

    summary = "\n".join(lines)
    print("\n" + summary)
    with open("accuracy_pilot_batch9_summary.txt", "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
