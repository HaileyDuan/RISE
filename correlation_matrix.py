"""
Correlation matrix across the full model's 38 add-one predictors (stage_3
and stage_5 sleep-stage columns excluded, see STAGE_LEVEL_COLS) plus the
clinical apnea-severity metrics (AHI, ApneaCount, HypopneaCount, OAI, CAI),
one row per subject in deviance_results_combined_1234.csv (batch1+batch2+
batch3+batch4, 1071 subjects).

Spearman rather than Pearson: many of these columns (especially the
apnea/arousal/limb history spline knots) are heavily right-skewed with a
lot of near-zero mass, not roughly normal, so a rank-based correlation is
the more honest summary of monotonic association.

Variables are reordered by hierarchical clustering on correlation distance
(1 - |corr|) so blocks of correlated predictors -- e.g. adjacent apnea-
history lag knots, which overlap in which events they cover -- sit next to
each other instead of in their original column order.
"""
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

RESULTS_PATH = "/Users/haileyduan/Documents/Project Folder/deviance_results_combined_123456789_10_11.csv"
OUT_DIR = "/Users/haileyduan/Documents/Project Folder"

# Individual cardinal-spline history knots (ApneaHistory_short_t0.10,
# ArousalHistory_t2.82, ...) are excluded from the listing below -- each
# one is a single knot's height on a history curve, not a self-contained,
# human-readable predictor. Instead of dropping the whole history group,
# each group's knots are summed into one interpretable per-subject value
# (see HISTORY_GROUPS) -- an approximation of that group's total add-one
# contribution, same idea as a merged bar in a grouped chart. Sleep-stage
# levels (NREM, REM, N1, N2, N3, R) are kept as individual columns.
SPLINE_KNOT_PATTERN = re.compile(r"^(ApneaHistory_(short|long)|ArousalHistory|LimbHistory)_t")
HISTORY_GROUPS = {
    "Apnea hist. (short)": re.compile(r"^full_model_ApneaHistory_short_t.*_add$"),
    "Apnea hist. (long)":  re.compile(r"^full_model_ApneaHistory_long_t.*_add$"),
    "Limb history":        re.compile(r"^full_model_LimbHistory_t.*_add$"),
    "Arousal history":     re.compile(r"^full_model_ArousalHistory_t.*_add$"),
}

# ── Load & select variables ─────────────────────────────────────────────────

df = pd.read_csv(RESULTS_PATH)
add_cols = [c for c in df.columns if c.startswith("full_model_") and c.endswith("_add")
            and not SPLINE_KNOT_PATTERN.match(re.sub(r"^full_model_|_add$", "", c))]
clinical_cols = ["AHI", "ApneaCount", "HypopneaCount", "OAI", "CAI"]
print(f"{df.shape[0]} subjects, {len(add_cols)} individual add-one predictors "
      f"+ {len(HISTORY_GROUPS)} summed history groups + {len(clinical_cols)} clinical metrics")

labels = {c: re.sub(r"^full_model_|_add$", "", c) for c in add_cols}

X = df[add_cols + clinical_cols].copy()
for name, pattern in HISTORY_GROUPS.items():
    knot_cols = [c for c in df.columns if pattern.match(c)]
    X[name] = df[knot_cols].sum(axis=1, min_count=1)
    labels[name] = name
# Same handling as the UMAP/dendrogram scripts: a handful of subjects are
# missing chin1-chin2 (ChinEMG_tone_add is NaN for those); median-impute
# rather than drop them.
X = X.fillna(X.median())

corr = X.corr(method="spearman")
corr.columns = [labels.get(c, c) for c in corr.columns]
corr.index = [labels.get(c, c) for c in corr.index]
corr.to_csv(f"{OUT_DIR}/correlation_matrix.csv")
print(f"Saved full correlation matrix to {OUT_DIR}/correlation_matrix.csv")

# ── Hierarchical reorder for visual block structure ─────────────────────────

dist = 1 - corr.abs()
np.fill_diagonal(dist.values, 0.0)
condensed = squareform(dist.values, checks=False)
Z = linkage(condensed, method="average")
order = leaves_list(Z)
corr_ordered = corr.iloc[order, order]

# ── Top correlated pairs (off-diagonal) ─────────────────────────────────────

pairs = []
cols = corr.columns.tolist()
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        pairs.append((cols[i], cols[j], corr.iloc[i, j]))
pairs.sort(key=lambda p: -abs(p[2]))
print("\nTop 15 |correlation| pairs:")
for a, b, r in pairs[:15]:
    print(f"  {r:+.2f}  {a}  <->  {b}")

# ── Plot ─────────────────────────────────────────────────────────────────────

n = len(corr_ordered)
fig, ax = plt.subplots(figsize=(max(12, n * 0.28), max(10, n * 0.26)))
im = ax.imshow(corr_ordered.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

ax.set_xticks(range(n))
ax.set_xticklabels(corr_ordered.columns, rotation=90, fontsize=6.5)
ax.set_yticks(range(n))
ax.set_yticklabels(corr_ordered.index, fontsize=6.5)
ax.tick_params(length=0)

# Faint separators every 5 cells to help read across the dense grid.
for k in range(0, n, 5):
    ax.axhline(k - 0.5, color="white", linewidth=0.4, alpha=0.5)
    ax.axvline(k - 0.5, color="white", linewidth=0.4, alpha=0.5)

cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.015)
cbar.set_label("Spearman correlation", fontsize=10)

ax.set_title(
    "Correlation matrix — full-model add-one predictors + clinical apnea metrics\n"
    f"({df.shape[0]} subjects, {RESULTS_PATH.split('/')[-1]}, Spearman, hierarchically reordered)",
    fontsize=12,
)
fig.tight_layout()

plot_path = f"{OUT_DIR}/correlation_matrix.png"
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"\nSaved plot to {plot_path}")

plt.show()
