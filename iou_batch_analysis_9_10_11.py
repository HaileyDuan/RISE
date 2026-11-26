"""
Interim IoU run scoped to just batch9/batch10/batch11 -- the only three
batches with complete individual results files while batch1/2/3/8 are still
mid-processing (run sequentially to avoid CPU contention, see
deviance_analysis.py runs in progress). Same methodology as
iou_batch_analysis.py; rerun that full 8-batch script once batch1/2/3/8
finish rather than editing this one further.

Intersection-over-union (IoU) of each batch's "top predictors" set, plus a
leave-one-batch-out cross-validation of that IoU.

For each batch, a subject's "top predictors" are the K predictor groups
(same 16-feature set as correlation_matrix.py / umap_addone_clustering.py /
hierarchical_dendrogram.py: 12 individual full_model_*_add columns + 4
apnea/arousal/limb spline-knot groups summed into one value each) with the
highest MEDIAN add-one deviance-explained across that batch's subjects.

Two things are reported:
  1. Pairwise IoU -- for every pair of batches, IoU of their two top-K sets.
  2. Leave-one-batch-out IoU -- for each batch i, IoU between batch i's own
     top-K set and the top-K set computed from the other batches pooled
     together.
"""
import re

import numpy as np
import pandas as pd

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
TOP_K = 5

BATCH_FILES = {
    "batch9": "deviance_results_batch9.csv",
    "batch10": "deviance_results_batch10.csv",
    "batch11": "deviance_results_batch11.csv",
}

SPLINE_KNOT_PATTERN = re.compile(r"^(ApneaHistory_(short|long)|ArousalHistory|LimbHistory)_t")
HISTORY_GROUPS = {
    "Apnea hist. (short)": re.compile(r"^full_model_ApneaHistory_short_t.*_add$"),
    "Apnea hist. (long)":  re.compile(r"^full_model_ApneaHistory_long_t.*_add$"),
    "Limb history":        re.compile(r"^full_model_LimbHistory_t.*_add$"),
    "Arousal history":     re.compile(r"^full_model_ArousalHistory_t.*_add$"),
}


def build_feature_matrix(df):
    add_cols = [c for c in df.columns if c.startswith("full_model_") and c.endswith("_add")
                and not SPLINE_KNOT_PATTERN.match(re.sub(r"^full_model_|_add$", "", c))]
    X = df[add_cols].copy()
    X.columns = [re.sub(r"^full_model_|_add$", "", c) for c in add_cols]
    for name, pattern in HISTORY_GROUPS.items():
        knot_cols = [c for c in df.columns if pattern.match(c)]
        X[name] = df[knot_cols].sum(axis=1, min_count=1)
    return X


def top_k_predictors(X, k=TOP_K):
    medians = X.median(skipna=True).sort_values(ascending=False)
    return set(medians.index[:k]), medians


def iou(set_a, set_b):
    union = set_a | set_b
    if not union:
        return float("nan")
    return len(set_a & set_b) / len(union)


# ── Load each batch, build its feature matrix + top-K set ───────────────────

batch_X = {}
batch_top = {}
for name, fname in BATCH_FILES.items():
    df = pd.read_csv(f"{PROJECT_DIR}/{fname}")
    X = build_feature_matrix(df)
    batch_X[name] = X
    top_set, medians = top_k_predictors(X)
    batch_top[name] = top_set
    print(f"{name}: {len(df)} subjects, top-{TOP_K} = {sorted(top_set, key=lambda p: -medians[p])}")

names = list(BATCH_FILES.keys())

# ── 1. Pairwise IoU matrix ───────────────────────────────────────────────────

pairwise = pd.DataFrame(index=names, columns=names, dtype=float)
for a in names:
    for b in names:
        pairwise.loc[a, b] = iou(batch_top[a], batch_top[b])
pairwise.to_csv(f"{PROJECT_DIR}/iou_pairwise_batches_9_10_11.csv")
print(f"\nPairwise top-{TOP_K} IoU matrix:")
print(pairwise.round(2).to_string())
off_diag = pairwise.values[~np.eye(len(names), dtype=bool)]
print(f"\nMean pairwise IoU (off-diagonal): {off_diag.mean():.3f}  "
      f"(min {off_diag.min():.2f}, max {off_diag.max():.2f})")

# ── 2. Leave-one-batch-out IoU ───────────────────────────────────────────────

loo_rows = []
for held_out in names:
    others = pd.concat([batch_X[n] for n in names if n != held_out], ignore_index=True)
    others_top, _ = top_k_predictors(others)
    this_iou = iou(batch_top[held_out], others_top)
    loo_rows.append({
        "held_out_batch": held_out,
        f"held_out_top_{TOP_K}": ", ".join(sorted(batch_top[held_out])),
        f"rest_top_{TOP_K}": ", ".join(sorted(others_top)),
        "iou": round(this_iou, 3),
    })

loo_df = pd.DataFrame(loo_rows)
loo_df.to_csv(f"{PROJECT_DIR}/iou_leave_one_batch_out_9_10_11.csv", index=False)
print(f"\nLeave-one-batch-out IoU (held-out batch's top-{TOP_K} vs. the other {len(names) - 1} "
      f"batches' pooled top-{TOP_K}):")
print(loo_df[["held_out_batch", "iou"]].to_string(index=False))
print(f"\nMean leave-one-out IoU: {loo_df['iou'].mean():.3f}  "
      f"(min {loo_df['iou'].min():.2f}, max {loo_df['iou'].max():.2f})")

print(f"\nSaved {PROJECT_DIR}/iou_pairwise_batches_9_10_11.csv and "
      f"{PROJECT_DIR}/iou_leave_one_batch_out_9_10_11.csv")
