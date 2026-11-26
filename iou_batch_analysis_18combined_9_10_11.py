"""
IoU across 4 groups: the original batch1-8 combined (2,334 subjects, treated
as one group since their individual per-batch files no longer exist) plus
batch9, batch10, batch11 individually. Doesn't require waiting for the
current batch1/2/3/8 resync/reprocessing to finish -- all four input files
already exist. Same methodology as iou_batch_analysis.py.
"""
import re

import numpy as np
import pandas as pd

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
TOP_K = 5

BATCH_FILES = {
    "batch1-8": "deviance_results_combined_12345678.csv",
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


# ── Load each group, build its feature matrix + top-K set ───────────────────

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
pairwise.to_csv(f"{PROJECT_DIR}/iou_pairwise_18combined_9_10_11.csv")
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
loo_df.to_csv(f"{PROJECT_DIR}/iou_leave_one_out_18combined_9_10_11.csv", index=False)
print(f"\nLeave-one-group-out IoU (held-out group's top-{TOP_K} vs. the other {len(names) - 1} "
      f"groups' pooled top-{TOP_K}):")
print(loo_df[["held_out_batch", "iou"]].to_string(index=False))
print(f"\nMean leave-one-out IoU: {loo_df['iou'].mean():.3f}  "
      f"(min {loo_df['iou'].min():.2f}, max {loo_df['iou'].max():.2f})")

print(f"\nSaved {PROJECT_DIR}/iou_pairwise_18combined_9_10_11.csv and "
      f"{PROJECT_DIR}/iou_leave_one_out_18combined_9_10_11.csv")
