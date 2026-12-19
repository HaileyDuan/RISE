"""
Rebuild of the "Deviance analysis -- clustering & correlation results"
artifact on deviance_results_n3072.csv.

IMPORTANT PROVENANCE NOTE: the artifact this replaces was NOT built from the
BDSP nested-stack export (deviance_results_08262026_N1206.csv /
deviance_results_n3072.csv). Its footer names four different scripts --
correlation_matrix.py, umap_addone_clustering.py, cluster_pie_chart.py,
hierarchical_dendrogram.py -- all reading deviance_results_combined_
123456789_10_11.csv, the *local h5 batch pipeline*'s output (deviance_
analysis.py; subject-level spline-knot add-one/drop-one columns, single
respiratory-event outcome, batches 1-11). That file uses a completely
different column schema (e.g. short_term_ApneaHistory_short_t0.00_add) with
no overlap with the BDSP file's nested per-outcome stack columns -- it
cannot be re-pointed at the new file.

Since deviance_results_n3072.csv is the file actually provided as "the new
data", this script instead reproduces the same four views (Ward dendrogram,
cluster pie, an independent second clustering cutoff, correlation matrix)
using the BDSP file's apnea_hypopnea full-model add-one predictor set --
the same 20 columns build_bdsp_full.py's own clustering section already
uses for that outcome. This is an adapted analogue of the original artifact,
not a rerun of its exact source scripts. Numbers/cluster shapes below are
independently re-derived from the new data, not aligned to the old
16-predictor/local-pipeline narrative.

Writes: clustering_correlation_n3072.html
"""
import base64
import io

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
import umap

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
CSV_PATH = f"{PROJECT_DIR}/deviance_results_n3072.csv"
OUT_PATH = f"{PROJECT_DIR}/clustering_correlation_n3072.html"
OLD_LOCAL_PIPELINE_N = 3062  # what the artifact being replaced described (different pipeline/file)

df = pd.read_csv(CSV_PATH)
TOTAL_N = len(df)

FULL_STEP = "stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm+history_spindle(RxSupine)"
PREFIX = f"apnea_hypopnea|{FULL_STEP}_"

PREDICTOR_LABELS = {
    "N1_add": "N1", "N2_add": "N2", "N3_add": "N3", "R_add": "R",
    "Supine_add": "Supine", "TimeOfDayRadian_add": "Time of night",
    "SleepDepth_add": "Sleep depth (CAISR P(N3))", "HeartRate_add": "Heart rate", "HRV_SDNN_add": "HRV (SDNN)",
    "SpO2_add": "SpO2",
    "Hist_obstructive_apnea_short_add": "Obst. apnea hist. (short)",
    "Hist_obstructive_apnea_long_add":  "Obst. apnea hist. (long)",
    "Hist_central_apnea_short_add":     "Central apnea hist. (short)",
    "Hist_central_apnea_long_add":      "Central apnea hist. (long)",
    "Hist_hypopnea_short_add":          "Hypopnea hist. (short)",
    "Hist_hypopnea_long_add":           "Hypopnea hist. (long)",
    "Hist_arousal_short_add":           "Arousal hist. (short)",
    "Hist_arousal_long_add":            "Arousal hist. (long)",
    "Hist_spindle_short_add":           "Spindle hist. (short)",
    "Hist_spindle_long_add":            "Spindle hist. (long)",
}
CLUSTER_KEYS = list(PREDICTOR_LABELS.keys())
OUTLIER_ABS_THRESHOLD = 150.0

cluster_cols = [PREFIX + k for k in CLUSTER_KEYS]
Xc_full = df[cluster_cols].copy()
Xc_full.columns = [PREDICTOR_LABELS[k] for k in CLUSTER_KEYS]
Xc = Xc_full.dropna()
n_dropped_outlier = 0
outlier_mask = Xc.abs().max(axis=1) <= OUTLIER_ABS_THRESHOLD
n_dropped_outlier = (~outlier_mask).sum()
Xc = Xc[outlier_mask]
N = len(Xc)
print(f"complete-case n={N} (dropped {TOTAL_N - len(Xc_full.dropna())} incomplete, "
      f"{n_dropped_outlier} numerically-unstable outlier(s))")

# ---------------------------------------------------------------- Ward linkage on RAW (unstandardized) values
Z = linkage(Xc.values, method="ward")


def cutoff_plateaus(Z, n_grid=600):
    """Scan Ward-distance cutoffs; return list of (k, lo, hi) plateaus -- the
    contiguous distance ranges that all produce the same cluster count."""
    lo, hi = Z[:, 2].min(), Z[:, 2].max()
    grid = np.linspace(lo, hi, n_grid)
    ks = [len(set(fcluster(Z, t=c, criterion="distance"))) for c in grid]
    plateaus = []
    start = 0
    for i in range(1, len(ks) + 1):
        if i == len(ks) or ks[i] != ks[start]:
            plateaus.append((ks[start], grid[start], grid[i - 1] if i < len(ks) else grid[-1]))
            start = i
    return plateaus


plateaus = cutoff_plateaus(Z)
# Prefer the widest plateau landing on a small (2-4), interpretable k;
# among k in {2,3,4} pick the widest range, mirroring the previous
# artifact's "widest interpretable plateau, not just widest overall" logic.
candidates = [p for p in plateaus if 2 <= p[0] <= 4]
candidates.sort(key=lambda p: -(p[2] - p[1]))
best_k, best_lo, best_hi = candidates[0]
CUTOFF = round((best_lo + best_hi) / 2, 1)
cluster_labels = fcluster(Z, t=CUTOFF, criterion="distance")
k_final = len(set(cluster_labels))
sizes = pd.Series(cluster_labels).value_counts().sort_index()
print(f"Ward cutoff={CUTOFF} (widest {best_k}-cluster plateau: {best_lo:.1f}-{best_hi:.1f}), "
      f"k={k_final}, sizes={dict(sizes)}")

# name clusters by their top one-vs-rest contrast predictor (same convention as build_bdsp_full.py)
overall_std = Xc.std(axis=0)
cluster_profile = {}
for cl in sorted(set(cluster_labels)):
    mask = cluster_labels == cl
    in_mean = Xc[mask].mean(axis=0)
    out_mean = Xc[~mask].mean(axis=0)
    contrast = (in_mean - out_mean) / (overall_std + 1e-9)
    top = contrast.sort_values(ascending=False).index[0]
    cluster_profile[cl] = (top, round(in_mean[top], 1))

PALETTE = ["#1f6f78", "#eb6834", "#c3c2b7", "#7a6ba8", "#3f8a5b", "#b6791f"]

# ---------------------------------------------------------------- UMAP, colored by Ward cluster (no separate clustering run on the embedding)
reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=42)
emb = reducer.fit_transform(Xc.values)

fig, ax = plt.subplots(figsize=(7.5, 6.2))
for i, cl in enumerate(sorted(set(cluster_labels))):
    mask = cluster_labels == cl
    ax.scatter(emb[mask, 0], emb[mask, 1], s=10, alpha=0.55, color=PALETTE[i % len(PALETTE)],
               label=f"Cluster {cl} (n={mask.sum()})")
ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
ax.set_title(f"UMAP embedding, Ward-labeled (n={N})", fontsize=10)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close(fig)
umap_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

# ---------------------------------------------------------------- Pie chart, same clusters
fig, ax = plt.subplots(figsize=(6.5, 6.5))
labels = [f"Cluster {cl}\n({cluster_profile[cl][0]})" for cl in sizes.index]
wedges, _ = ax.pie(sizes.values, colors=[PALETTE[i % len(PALETTE)] for i in range(len(sizes))],
                    startangle=90, counterclock=False)
pct = 100 * sizes.values / sizes.values.sum()
legend_labels = [f"{lab}: {s} ({p:.1f}%)" for lab, s, p in zip(labels, sizes.values, pct)]
ax.legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5, frameon=False)
ax.set_title(f"Cluster share of cohort (n={N})", fontsize=10)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close(fig)
pie_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

# ---------------------------------------------------------------- Independent second cutoff (robustness check)
# Widest overall plateau vs. widest small-k plateau -- report both, same
# "why 450 and not the mathematically widest plateau" style justification.
widest_overall = max(plateaus, key=lambda p: p[2] - p[1])
SECOND_CUTOFF = round((widest_overall[1] + widest_overall[2]) / 2, 1)
second_labels = fcluster(Z, t=SECOND_CUTOFF, criterion="distance")
second_sizes = pd.Series(second_labels).value_counts().sort_index()

fig, ax = plt.subplots(figsize=(9.5, 5.5))
dendrogram(Z, no_labels=True, color_threshold=CUTOFF, ax=ax,
           truncate_mode="lastp", p=40)
ax.axhline(CUTOFF, color="#b6791f", linestyle="--", linewidth=1.2)
ax.set_title(f"Ward dendrogram (n={N}), dashed line = cutoff {CUTOFF}", fontsize=10)
ax.set_ylabel("Ward distance")
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close(fig)
dendro_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

# ---------------------------------------------------------------- Correlation matrix + strongest pairs
CLINICAL = ["AHI", "OAI", "CAI", "HypI"]
corr_df = pd.concat([Xc, df.loc[Xc.index, CLINICAL]], axis=1)
corr = corr_df.corr(method="spearman")
corr_link = linkage(pdist(corr.values, metric="euclidean"), method="average")
corr_order = dendrogram(corr_link, no_plot=True)["leaves"]
corr_reordered = corr.iloc[corr_order, corr_order]

fig, ax = plt.subplots(figsize=(9.0, 9.0))
im = ax.imshow(corr_reordered.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_reordered))); ax.set_xticklabels(corr_reordered.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr_reordered))); ax.set_yticklabels(corr_reordered.columns, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman r")
ax.set_title(f"Apnea/hypopnea full-model add-one predictors + clinical metrics (n={N})", fontsize=10)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close(fig)
corr_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

names = corr.columns.tolist()
cvals = corr.values
pairs = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        pairs.append((names[i], names[j], cvals[i, j]))
pairs.sort(key=lambda t: -abs(t[2]))
top_pairs = pairs[:8]
pairs_html = "".join(
    f'<tr><td>{a} &harr; {b}</td><td class="r {"pos" if r >= 0 else "neg"}">{"+" if r >= 0 else "&minus;"}{abs(r):.2f}</td></tr>'
    for a, b, r in top_pairs
)

cluster_rows_html = "".join(
    f'<div class="stat-row-item"><span class="label"><span class="swatch" style="background:{PALETTE[i % len(PALETTE)]}"></span>'
    f'Cluster {cl} &middot; {cluster_profile[cl][0]}</span>'
    f'<span class="value">{sizes[cl]} &middot; {100*sizes[cl]/N:.1f}%</span></div>'
    for i, cl in enumerate(sizes.index)
)

second_cutoff_rows_html = "".join(
    f'<div class="stat-row-item"><span class="label">Cluster {cl}</span><span class="value">{second_sizes[cl]}</span></div>'
    for cl in second_sizes.index
)

html = f"""<title>Deviance analysis &mdash; clustering &amp; correlation results (n3072)</title>
<style>
  :root {{
    --paper:        #eef1f0;
    --paper-raised: #ffffff;
    --ink:          #17232a;
    --ink-muted:    #52626b;
    --line:         rgba(23,35,42,0.12);
    --line-strong:  rgba(23,35,42,0.22);
    --accent:       #1f6f78;
    --accent-soft:  #dcecec;
    --good:         #3f8a5b;
    --good-soft:    #e1efe3;
    --warn:         #b6791f;
    --warn-soft:    #f4e9d8;
    --code-bg:      #e4e8e6;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:where(:not([data-theme="light"])) {{
      --paper:        #10161a;
      --paper-raised: #161f24;
      --ink:          #e7edf0;
      --ink-muted:    #93a3ab;
      --line:         rgba(231,237,240,0.14);
      --line-strong:  rgba(231,237,240,0.24);
      --accent:       #59b6bd;
      --accent-soft:  rgba(89,182,189,0.14);
      --good:         #63c58a;
      --good-soft:    rgba(99,197,138,0.14);
      --warn:         #e0a94a;
      --warn-soft:    rgba(224,169,74,0.14);
      --code-bg:      #1c2730;
    }}
  }}
  :root[data-theme="dark"] {{
    --paper:        #10161a;
    --paper-raised: #161f24;
    --ink:          #e7edf0;
    --ink-muted:    #93a3ab;
    --line:         rgba(231,237,240,0.14);
    --line-strong:  rgba(231,237,240,0.24);
    --accent:       #59b6bd;
    --accent-soft:  rgba(89,182,189,0.14);
    --good:         #63c58a;
    --good-soft:    rgba(99,197,138,0.14);
    --warn:         #e0a94a;
    --warn-soft:    rgba(224,169,74,0.14);
    --code-bg:      #1c2730;
  }}
  :root[data-theme="light"] {{
    --paper:        #eef1f0;
    --paper-raised: #ffffff;
    --ink:          #17232a;
    --ink-muted:    #52626b;
    --line:         rgba(23,35,42,0.12);
    --line-strong:  rgba(23,35,42,0.22);
    --accent:       #1f6f78;
    --accent-soft:  #dcecec;
    --good:         #3f8a5b;
    --good-soft:    #e1efe3;
    --warn:         #b6791f;
    --warn-soft:    #f4e9d8;
    --code-bg:      #e4e8e6;
  }}

  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .serif {{
    font-family: "Iowan Old Style", "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif;
  }}
  .page {{ max-width: 1400px; margin: 0 auto; padding: 56px 24px 96px; }}
  .eyebrow {{
    font-size: 11.5px; font-weight: 650; letter-spacing: 0.09em; text-transform: uppercase;
    color: var(--accent); margin: 0 0 10px;
  }}
  h1 {{ font-size: clamp(28px, 4vw, 38px); font-weight: 600; line-height: 1.15; letter-spacing: -0.01em; margin: 0 0 14px; text-wrap: balance; }}
  .lede {{ font-size: 16px; line-height: 1.6; color: var(--ink-muted); max-width: 66ch; margin: 0 0 28px; }}
  .lede code, .footnote code {{
    font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 0.92em;
    background: var(--code-bg); padding: 0.1em 0.4em; border-radius: 4px;
  }}
  .callout {{
    font-size: 13.5px; line-height: 1.6; color: var(--ink-muted);
    background: var(--warn-soft); border: 1px solid var(--line); border-radius: 10px;
    padding: 14px 16px; margin: 0 0 28px; max-width: 68ch;
  }}
  .callout b {{ color: var(--ink); }}
  .callout code {{
    font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 0.92em;
    background: var(--code-bg); padding: 0.1em 0.4em; border-radius: 4px;
  }}
  .snapshot-note {{
    font-size: 13px; color: var(--ink-muted); border-left: 2px solid var(--line-strong);
    padding-left: 12px; margin: 20px 0 44px; line-height: 1.55; max-width: 60ch;
  }}
  section.figure {{ padding: 40px 0; border-top: 1px solid var(--line); }}
  section.figure:first-of-type {{ border-top: none; padding-top: 8px; }}
  h2 {{ font-size: 21px; font-weight: 600; letter-spacing: -0.005em; margin: 0 0 6px; text-wrap: balance; }}
  .method {{ font-size: 14.5px; line-height: 1.62; color: var(--ink-muted); max-width: 64ch; margin: 0 0 22px; }}
  .method strong {{ color: var(--ink); font-weight: 600; }}
  .figure-grid {{ display: grid; grid-template-columns: minmax(0, 7fr) minmax(240px, 3fr); gap: 22px; align-items: start; }}
  @media (max-width: 680px) {{ .figure-grid {{ grid-template-columns: 1fr; }} }}
  figure {{ margin: 0; }}
  .img-frame {{ background: var(--paper-raised); border: 1px solid var(--line); border-radius: 10px; padding: 10px; overflow-x: auto; }}
  .img-frame img {{ display: block; width: 100%; height: auto; border-radius: 4px; }}
  figcaption {{ font-size: 12.5px; color: var(--ink-muted); margin-top: 8px; line-height: 1.5; }}
  .stat-panel {{ background: var(--paper-raised); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; }}
  .stat-panel h3 {{ font-size: 11px; font-weight: 650; letter-spacing: 0.07em; text-transform: uppercase; color: var(--ink-muted); margin: 0 0 12px; }}
  .stat-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .stat-row-item {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; font-size: 13.5px; border-bottom: 1px solid var(--line); padding-bottom: 9px; }}
  .stat-row-item:last-child {{ border-bottom: none; padding-bottom: 0; }}
  .stat-row-item .label {{ color: var(--ink-muted); }}
  .stat-row-item .value {{ font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--ink); }}
  .swatch {{ width: 9px; height: 9px; border-radius: 2px; flex: 0 0 9px; display: inline-block; margin-right: 6px; }}
  table.pairs {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  table.pairs th, table.pairs td {{ text-align: left; padding: 6px 4px; border-bottom: 1px solid var(--line); }}
  table.pairs th {{ font-size: 10.5px; letter-spacing: 0.05em; text-transform: uppercase; color: var(--ink-muted); font-weight: 650; }}
  table.pairs td.r {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 650; }}
  table.pairs td.r.pos {{ color: var(--accent); }}
  table.pairs td.r.neg {{ color: var(--warn); }}
  .table-scroll {{ overflow-x: auto; }}
  footer {{ margin-top: 48px; padding-top: 24px; border-top: 1px solid var(--line); font-size: 12.5px; color: var(--ink-muted); line-height: 1.7; max-width: 68ch; }}
</style>

<div class="page">

  <p class="eyebrow">Deviance analysis &middot; BDSP respiratory-event GLM</p>
  <h1 class="serif">Clustering &amp; correlation results</h1>
  <p class="lede">
    Four views of the current {TOTAL_N:,}-subject BDSP cohort (apnea/hypopnea outcome,
    full model): where subjects group by which predictor drove their outcome (UMAP,
    hierarchical), and how the predictors themselves co-vary (correlation matrix). All
    four figures share the same underlying snapshot of
    <code>deviance_results_n3072.csv</code> and the same 20-predictor complete-case set
    (n={N:,}) as the apnea/hypopnea clustering section of the full figure-set artifact.
  </p>

  <p class="callout">
    <b>Data-source change from the previous version of this page:</b> the artifact this
    replaces read <code>deviance_results_combined_123456789_10_11.csv</code> (a separate,
    local h5-batch pipeline &mdash; <code>deviance_analysis.py</code>, 16 add-one
    predictors built from per-knot spline history terms, single combined outcome, 3,062
    subjects across 11 local batches). That file's column schema has no overlap with the
    BDSP nested-stack export used here, so it could not simply be re-pointed at
    <code>deviance_results_n3072.csv</code>. This page instead reruns the same four
    analyses (Ward dendrogram, cluster pie, an independent cutoff check, correlation
    matrix) on the BDSP file's own 20 apnea/hypopnea full-model add-one predictors &mdash;
    the same feature set already used in the main figure-set artifact's clustering
    section &mdash; rather than on the local pipeline's 16-predictor set. Cluster
    shapes/counts below are therefore not directly comparable to the {OLD_LOCAL_PIPELINE_N:,}-subject
    version's "2 clusters + 1 outlier" narrative; they're independently re-derived.
  </p>

  <!-- UMAP -->
  <section class="figure">
    <p class="eyebrow">Clustering &middot; UMAP embedding, Ward-labeled</p>
    <h2>Do subjects group by which predictor drove their outcome?</h2>
    <p class="method">
      Each subject's 20 apnea/hypopnea full-model add-one deviance-explained values
      reduced to 2D with UMAP &mdash; <strong>on raw percentages, unstandardized</strong>
      (z-scoring would let a near-zero-variance predictor dominate the embedding as
      strongly as one that varies by tens of points, a scaling artifact rather than a
      real subgroup). UMAP is used purely as a 2D layout; points are colored by a
      <strong>different, independent method</strong> &mdash; the Ward hierarchical
      clustering shown in the dendrogram further down this page (no clustering is run on
      the UMAP embedding itself).
    </p>
    <div class="figure-grid">
      <figure>
        <div class="img-frame">
          <img src="data:image/png;base64,{umap_b64}" alt="UMAP scatter plot of subjects colored by Ward cluster assignment" />
        </div>
        <figcaption>Colored by Ward-linkage cluster (cutoff {CUTOFF}), n={N:,}.</figcaption>
      </figure>
      <div class="stat-panel">
        <h3>Cluster sizes</h3>
        <div class="stat-list">{cluster_rows_html}</div>
      </div>
    </div>
  </section>

  <!-- Pie -->
  <section class="figure">
    <p class="eyebrow">Clustering &middot; cluster-size breakdown</p>
    <h2>Same clusters, share-of-cohort view</h2>
    <p class="method">
      Same Ward-linkage cluster assignments as the recolored UMAP embedding above, as
      proportions of the {N:,}-subject complete-case cohort rather than spatial position.
    </p>
    <div class="figure-grid">
      <figure>
        <div class="img-frame">
          <img src="data:image/png;base64,{pie_b64}" alt="Pie chart of cluster size percentages" />
        </div>
        <figcaption>Legend gives each cluster's dominant (top one-vs-rest contrast) predictor.</figcaption>
      </figure>
      <div class="stat-panel">
        <h3>What changed vs. the previous (local-pipeline) snapshot</h3>
        <div class="stat-list">
          <div class="stat-row-item"><span class="label">Data source</span><span class="value">local-batch &rarr; BDSP export</span></div>
          <div class="stat-row-item"><span class="label">Complete-case n</span><span class="value">248/{OLD_LOCAL_PIPELINE_N:,} &rarr; {N:,}/{TOTAL_N:,}</span></div>
          <div class="stat-row-item"><span class="label">Predictor set</span><span class="value">16 &rarr; 20 columns</span></div>
          <div class="stat-row-item"><span class="label">Ward cutoff</span><span class="value">450 &rarr; {CUTOFF}</span></div>
          <div class="stat-row-item"><span class="label">Clusters found</span><span class="value">2+outlier &rarr; {k_final}</span></div>
        </div>
      </div>
    </div>
  </section>

  <!-- Dendrogram / second cutoff -->
  <section class="figure">
    <p class="eyebrow">Clustering &middot; hierarchical (Ward linkage)</p>
    <h2>An independent clustering method, same raw features</h2>
    <p class="method">
      Ward-linkage agglomerative clustering on the same 20-column raw add-one matrix
      &mdash; no UMAP dimensionality reduction, no standardization. The primary cutoff
      ({CUTOFF}) is the midpoint of the widest plateau restricted to 2&ndash;4 clusters
      ({best_lo:.1f}&ndash;{best_hi:.1f}); the mathematically widest plateau overall
      ({widest_overall[1]:.1f}&ndash;{widest_overall[2]:.1f}, {widest_overall[0]} cluster(s))
      is shown alongside as the robustness check, at cutoff {SECOND_CUTOFF}.
    </p>
    <div class="figure-grid">
      <figure>
        <div class="img-frame">
          <img src="data:image/png;base64,{dendro_b64}" alt="Hierarchical clustering dendrogram with a horizontal cutoff line" />
        </div>
        <figcaption>Dashed line marks cutoff {CUTOFF}; display truncated to the last 40 merges (linkage itself reflects all {N:,} subjects).</figcaption>
      </figure>
      <div class="stat-panel">
        <h3>Cut at distance {SECOND_CUTOFF}</h3>
        <div class="stat-list">{second_cutoff_rows_html}</div>
      </div>
    </div>
  </section>

  <!-- Correlation matrix -->
  <section class="figure">
    <p class="eyebrow">Correlation &middot; predictor co-variation</p>
    <h2>Which predictors move together, across subjects</h2>
    <p class="method">
      Spearman correlation (rank-based) across the 20 apnea/hypopnea full-model add-one
      predictors plus 4 clinical apnea-severity metrics (AHI, OAI, CAI, HypI),
      hierarchically reordered so correlated blocks sit adjacent.
    </p>
    <div class="figure-grid">
      <figure>
        <div class="img-frame">
          <img src="data:image/png;base64,{corr_b64}" alt="Correlation matrix heatmap, hierarchically reordered" />
        </div>
        <figcaption>{len(names)}&times;{len(names)} matrix: 20 add-one predictors + 4 clinical metrics (AHI, OAI, CAI, HypI).</figcaption>
      </figure>
      <div class="stat-panel">
        <h3>Strongest pairs</h3>
        <div class="table-scroll">
          <table class="pairs">
            <thead><tr><th>Pair</th><th style="text-align:right">r</th></tr></thead>
            <tbody>{pairs_html}</tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <footer>
    <p>
      Pipeline: BDSP export &mdash; per-subject Poisson GLM (respiratory event vs.
      predictor history/stage/physiology, nested predictor stack), full-model add-one
      share of explained deviance per predictor. This page's figures were generated by
      <code>build_clustering_correlation_n3072.py</code> (Project Folder), reusing the
      same complete-case extraction and Ward-clustering approach as
      <code>build_bdsp_full.py</code>'s apnea/hypopnea clustering section, applied fresh
      to <code>deviance_results_n3072.csv</code>. It replaces an earlier version built
      from a different pipeline (<code>correlation_matrix.py</code>,
      <code>umap_addone_clustering.py</code>, <code>cluster_pie_chart.py</code>,
      <code>hierarchical_dendrogram.py</code>, all reading
      <code>deviance_results_combined_123456789_10_11.csv</code>) &mdash; see the callout
      above.
    </p>
  </footer>

</div>
"""

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Wrote {OUT_PATH}")
