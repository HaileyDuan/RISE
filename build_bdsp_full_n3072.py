"""
Full rebuild of the "Deviance analysis -- BDSP figures" artifact, now reading
from deviance_results_08262026_N1206.csv (same schema as the earlier
deviance_results_partial_with_figure_marks.xlsx, but far more sessions
completed: ~877-882 per outcome's full model vs ~276-300 before).

Figure numbering (matches the user's requested scheme):
  Summary card    -- full-model deviance explained, all 5 outcomes, one chart
  Figures 2a-2e   -- model-level deviance explained, by predictor-stack step
  Figures 3a-3e   -- add-one deviance explained, by predictor (full model)
  Figures 3a-3e (drop-one) -- same, drop-one instead of add-one
  Figures 4a-4e   -- Ward hierarchical dendrogram, per outcome
  Figures 5a-5e   -- cluster-share pie chart, per outcome
  (4 and 5 share one combined card per outcome, dendrogram left / pie right,
  with one shared cluster-sizes stat panel instead of duplicating it)
  Figures 6a-6e   -- UMAP embedding colored by Ward cluster, per outcome
  (plus, unlabeled bonus sections at the end: a combined correlation matrix
  and biclustered heatmap, both on the apnea_hypopnea outcome)

Every clustering figure (4/5/6) uses that SAME outcome's own add-one
predictor set (the same 20 columns Figure 3's add-one chart uses for that
outcome) -- not always apnea_hypopnea's, unlike the previous single combined
clustering pass.

CHANGELOG (this revision):
  - Figure 3 bar_rows_html: clamp IQR error-bar bounds to [0, 100]% of the
    track and reposition the value label past whichever is further right
    (median fill or p75 whisker). Fixes bracket/label overlap that showed up
    whenever a predictor's p25 is negative (weak add-one/drop-one effect) --
    confirmed present on 3a/3b/3c/3d/3e, add-one and drop-one alike, since
    they all render through this one shared helper.
  - .bar-track gets overflow:hidden as a belt-and-suspenders clip.
  - Figures 4/5 (dendrogram + pie): bigger figsize, loosened pie xlim/ylim
    and bumped pie label fontsize so it doesn't clip at the larger size;
    .img-frame.eqh aspect-ratio loosened and .wrap widened so the bigger
    images have room instead of just being squeezed into the old box.
  - Figure 6 (UMAP): legend pinned outside the axes (upper right, outside
    the plot) instead of matplotlib's "best" auto-placement, so it no
    longer lands on top of scattered points; figure widened slightly to
    give the external legend room.

Usage: python3 build_bdsp_full.py [out.html]
"""
import base64
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import pdist, squareform
import umap

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
CSV_PATH = f"{PROJECT_DIR}/deviance_results_n3072.csv"
out_path = sys.argv[1] if len(sys.argv) > 1 else f"{PROJECT_DIR}/bdsp_figures_2a_2e_n3072.html"

df = pd.read_csv(CSV_PATH)

OUTCOMES = [
    ("apnea_hypopnea",     "Apnea / hypopnea", "a"),
    ("apnea",              "Apnea",            "b"),
    ("hypopnea",           "Hypopnea",         "c"),
    ("obstructive_apnea",  "Obstructive apnea","d"),
    ("central_apnea",      "Central apnea",    "e"),
]
STEP_DEFS = [
    ("stage_5", "Sleep stage (5-level)"),
    ("stage_5+body_position(RxSupine)", "+ Body position"),
    ("stage_5+body_position+time(RxSupine)", "+ Time of night"),
    ("stage_5+body_position+time+sleep_depth(RxSupine)", "+ Sleep depth (CAISR P(N3))"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv(RxSupine)", "+ Heart rate & HRV"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2(RxSupine)", "+ SpO2"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea(RxSupine)", "+ Apnea history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal(RxSupine)", "+ Arousal history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm(RxSupine)", "+ PLM history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm+history_spindle(RxSupine)", "+ Spindle history (full model)"),
]
FULL_STEP = STEP_DEFS[-1][0]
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
    "RxSupine_add":                     "REM × supine",
}  # Hist_plm_{short,long}_add excluded everywhere: 0 non-null for every outcome
CLUSTER_KEYS = [k for k in PREDICTOR_LABELS if k != "RxSupine_add"]  # complete-case feature set
PALETTE6 = ["#2a78d6", "#eb6834", "#3f8a5b", "#b6791f", "#7a6ba8", "#c3c2b7", "#c9467a"]
# A well-behaved add-one/drop-one deviance-explained share should sit in
# roughly [0, 100]%; anything wildly past that (seen as high as 7577% for
# one BDSPPatientID) comes from (dev_null - dev_full) being near zero for
# that subject, making the add-one ratio's denominator blow up -- a fit
# instability, not a real predictor effect. Such subjects are dropped from
# clustering (but not from Figures 2/3, which use robust per-column
# medians/IQR that a single extreme row barely moves).
OUTLIER_ABS_THRESHOLD = 150.0

# Per-outcome overrides to the default target_k=6 cutoff search (Figure 5b:
# apnea's split reads more naturally one level finer, at 7 clusters, cutoff
# constrained to sit above 150 rather than the default search's full range).
TARGET_K = {"apnea": 7}
MIN_CUTOFF = {"apnea": 150.0}

# After cutting, any 2+ clusters whose #1 mean-value predictor (their "top
# driver") is this same column are merged into one -- two clusters that are
# both "the arousal-history-driven group" aren't meaningfully different
# clusters. Only merges the specific driver named per outcome (not every
# duplicate that happens to exist -- e.g. hypopnea/6c also has a second,
# unrelated arousal-history duplicate pair that's left alone).
MERGE_DRIVER = {
    "apnea_hypopnea":    "Hypopnea hist. (long)",
    "apnea":             "Obst. apnea hist. (long)",
    "hypopnea":          "Hypopnea hist. (long)",
    "obstructive_apnea": "Obst. apnea hist. (long)",
    "central_apnea":     "HRV (SDNN)",
}


def stat_row(series, label):
    s = series.dropna()
    n = len(s)
    if n == 0:
        return {"step": label, "median": None, "p25": None, "p75": None, "n": 0}
    return {"step": label, "median": round(float(s.median()), 1), "p25": round(float(s.quantile(0.25)), 1),
            "p75": round(float(s.quantile(0.75)), 1), "n": n}


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode("ascii")


def best_cutoff_for_k(Z, target_k=6, min_cutoff=None):
    """Scan a fine grid of Ward-distance cutoffs and return the one whose
    resulting cluster count is closest to target_k (ties broken toward the
    larger cutoff, i.e. fewer/cleaner splits)."""
    lo, hi = Z[:, 2].min(), Z[:, 2].max()
    if min_cutoff is not None:
        lo = max(lo, min_cutoff)
    candidates = np.linspace(lo, hi, 400)
    best = None
    for c in candidates:
        k = len(set(fcluster(Z, t=c, criterion="distance")))
        diff = abs(k - target_k)
        if best is None or diff < best[0] or (diff == best[0] and c > best[1]):
            best = (diff, c, k)
    return best[1], best[2]


# How close two same-top-driver clusters must be in the Ward tree itself to
# be treated as one cluster: their join height (the height at which they'd
# first merge if the cutoff were raised) divided by the cutoff. Calibrated
# against every duplicate-top-driver pair actually found across all 5
# outcomes -- genuinely close pairs land at ratio 1.04-1.25, while pairs
# that only share a #1 label by coincidence (very different otherwise) jump
# straight to the tree's root at ratio 1.8-2.3. 1.3 cleanly separates them.
SIMILARITY_RATIO = 1.3


def merge_same_top_driver(Z, Xo, cluster_labels, cutoff, driver_to_merge):
    """Among clusters whose #1 mean-value predictor equals driver_to_merge,
    merge only the ones that are ALSO close together in the Ward tree
    itself (join height <= SIMILARITY_RATIO * cutoff) -- sharing a top
    label isn't enough on its own; two clusters can top out on the same
    predictor while being fundamentally different subgroups everywhere
    else (see the hypopnea/6c case: cluster 1 shares "Hypopnea hist.
    (long)" with 3/4/6 but only joins them at the tree's root). Uses
    connected components, so a group of 3+ same-driver clusters can merge
    partially (e.g. 3&4&6 together, 1 left alone). Renumbers all clusters
    to consecutive integers (by first appearance) for clean palette
    indexing afterward.
    """
    prof = Xo.groupby(cluster_labels).mean()
    top_driver = {cl: prof.loc[cl].idxmax() for cl in prof.index}
    group = [cl for cl, d in top_driver.items() if d == driver_to_merge]

    parent = {cl: cl for cl in top_driver}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if len(group) >= 2:
        coph_sq = squareform(cophenet(Z))
        rep = {cl: np.where(cluster_labels == cl)[0][0] for cl in group}
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                join_height = coph_sq[rep[a], rep[b]]
                if join_height <= SIMILARITY_RATIO * cutoff:
                    union(a, b)

    mapping = {cl: find(cl) for cl in top_driver}
    from collections import defaultdict
    groups_by_root = defaultdict(list)
    for cl, root in mapping.items():
        groups_by_root[root].append(cl)
    merged_groups = [sorted(g) for g in groups_by_root.values() if len(g) > 1]

    seen, next_id, remapped = {}, 1, []
    for l in cluster_labels:
        m = mapping[l]
        if m not in seen:
            seen[m] = next_id
            next_id += 1
        remapped.append(seen[m])
    return np.array(remapped), merged_groups


WEAK_CONTRAST_Z = 0.35  # below this, no predictor is really "distinctive" for the cluster


def distinctive_drivers(Xo, cluster_labels, top_n=3):
    """For each cluster, rank predictors by one-vs-rest contrast -- this
    cluster's mean minus every OTHER cluster's mean, in units of that
    predictor's overall standard deviation -- rather than by the cluster's
    own raw mean value. Two clusters can both have "Hypopnea hist. (long)"
    as their single largest raw number while it's only mildly elevated
    (unremarkable, shared by most clusters) in one and sharply elevated
    (its real distinguishing feature) in the other; ranking by raw value
    alone gives both clusters the same misleading name. A cluster whose
    best contrast is still below WEAK_CONTRAST_Z isn't meaningfully
    distinguished by any single predictor -- reported as "Mixed / low-signal".
    """
    overall_std = Xo.std(axis=0)
    result = {}
    for cl in sorted(set(cluster_labels)):
        mask = cluster_labels == cl
        in_mean = Xo[mask].mean(axis=0)
        out_mean = Xo[~mask].mean(axis=0)
        contrast = (in_mean - out_mean) / (overall_std + 1e-9)
        top = contrast.sort_values(ascending=False).head(top_n)
        result[cl] = [(name, round(in_mean[name], 1), round(z, 2)) for name, z in top.items()]
    return result


def cluster_name(profiles, cl):
    """The distinctive-driver name for one cluster: its top one-vs-rest
    contrast predictor, or "Mixed / low-signal" if nothing stands out
    (max contrast z below WEAK_CONTRAST_Z)."""
    name, val, z = profiles[cl][0]
    if z < WEAK_CONTRAST_Z:
        return "Mixed / low-signal", None
    return name, val


def make_link_color_func(Z, leaf_cluster, palette, default_color="#c9c8c2"):
    """Build a scipy dendrogram link_color_func that colors each subtree by
    PALETTE6[cluster-1] whenever every leaf under it belongs to the same
    (possibly merged) cluster, so dendrogram branch colors always match the
    same cluster's color in the pie chart / UMAP / stat panels -- rather
    than scipy's own default color cycle, which has no relationship to the
    cluster numbering used elsewhere on the page.
    """
    n = len(leaf_cluster)
    leaves_under = [None] * (2 * n - 1)
    for i in range(n):
        leaves_under[i] = frozenset((i,))
    for m in range(n - 1):
        a, b = int(Z[m, 0]), int(Z[m, 1])
        leaves_under[n + m] = leaves_under[a] | leaves_under[b]

    def link_color_func(node_id):
        labels = {leaf_cluster[l] for l in leaves_under[node_id]}
        if len(labels) == 1:
            cl = next(iter(labels))
            return palette[(cl - 1) % len(palette)]
        return default_color

    return link_color_func


# ==================================================================== model-level (2a-2e)
outcome_step_data = {}
for okey, olabel, letter in OUTCOMES:
    rows = [stat_row(df[f"{okey}|{skey}_model_dev_exp"], slabel) for skey, slabel in STEP_DEFS]
    outcome_step_data[okey] = {"label": olabel, "letter": letter, "rows": rows}

any_model_cols = [f"{ok}|stage_5_model_dev_exp" for ok, _, _ in OUTCOMES]
n_any = int(df[any_model_cols].notna().any(axis=1).sum())
n_total = len(df)

full_model_summary = [
    {"label": outcome_step_data[ok]["label"], **outcome_step_data[ok]["rows"][-1]}
    for ok, _, _ in OUTCOMES
]
full_model_summary.sort(key=lambda r: r["median"], reverse=True)

# ==================================================================== add-one / drop-one (3a-3e)
outcome_addone_data = {}
outcome_droponw_data = {}
for okey, olabel, letter in OUTCOMES:
    prefix = f"{okey}|{FULL_STEP}_"
    add_rows = [stat_row(df[prefix + k], PREDICTOR_LABELS[k]) for k in PREDICTOR_LABELS]
    add_rows.sort(key=lambda r: (r["median"] if r["median"] is not None else -1), reverse=True)
    outcome_addone_data[okey] = add_rows
    drop_rows = [stat_row(df[prefix + k.replace("_add", "_drop")], PREDICTOR_LABELS[k]) for k in PREDICTOR_LABELS]
    drop_rows.sort(key=lambda r: (r["median"] if r["median"] is not None else -1), reverse=True)
    outcome_droponw_data[okey] = drop_rows

# ==================================================================== per-outcome clustering (4/5/6 a-e)
per_outcome_cluster = {}
for okey, olabel, letter in OUTCOMES:
    prefix = f"{okey}|{FULL_STEP}_"
    cols = [prefix + k for k in CLUSTER_KEYS]
    Xo_full = df[cols].copy()
    Xo_full.columns = [PREDICTOR_LABELS[k] for k in CLUSTER_KEYS]
    Xo = Xo_full.dropna()
    outlier_mask = Xo.abs().max(axis=1) > OUTLIER_ABS_THRESHOLD
    n_outliers = int(outlier_mask.sum())
    if n_outliers:
        print(f"  {okey}: excluding {n_outliers} numerically-unstable outlier subject(s) "
              f"(|add-one| > {OUTLIER_ABS_THRESHOLD}%): "
              f"{df.loc[Xo.index[outlier_mask], 'BDSPPatientID'].tolist()}")
        Xo = Xo[~outlier_mask]
    n = len(Xo)
    Z = linkage(Xo.values, method="ward")
    cutoff, k_raw = best_cutoff_for_k(Z, target_k=TARGET_K.get(okey, 6), min_cutoff=MIN_CUTOFF.get(okey))
    # Strictly the raw Ward/fcluster result -- no post-hoc merging of any
    # cluster, however similar two clusters' top drivers or tree distance
    # might be. Every cluster the hierarchical clustering actually produced
    # is kept and shown.
    labels = fcluster(Z, t=cutoff, criterion="distance")
    merged_groups = []
    k = len(set(labels))
    sizes = pd.Series(labels).value_counts().sort_index()
    # Display profiles use one-vs-rest contrast (distinctive_drivers), not
    # raw magnitude, so two clusters never get labeled by the same
    # predictor just because it happens to be the largest number in both.
    profiles = distinctive_drivers(Xo, labels, top_n=3)
    merge_note = (f", merged groups (Ward-tree-close, sharing top driver '{MERGE_DRIVER.get(okey)}'): {merged_groups}"
                  if merged_groups else "")
    print(f"{okey}: n={n}, cutoff={cutoff:.1f}, raw_k={k_raw}, final_k={k}{merge_note}, sizes={dict(sizes)}")

    # dendrogram -- colored via link_color_func so branch colors match the
    # SAME cluster's color in the pie chart / UMAP / stat panels (post-merge
    # cluster labels), not scipy's unrelated default color cycle.
    # Bigger figsize than before (was (10, 4)) so the dendrogram reads more
    # clearly in the combined 4/5 card.
    link_color_func = make_link_color_func(Z, labels, PALETTE6)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    dendrogram(Z, ax=ax, truncate_mode="lastp", p=40, link_color_func=link_color_func, no_labels=True)
    ax.axhline(cutoff, color="#898781", linestyle="--", linewidth=1)
    ax.set_title(f"{olabel}: Ward clustering (n={n}), cutoff={cutoff:.0f}, {k} clusters", fontsize=9.5)
    ax.set_ylabel("Ward distance")
    fig.tight_layout()
    dendro_path = f"{PROJECT_DIR}/bdsp_dendrogram_{okey}.png"
    fig.savefig(dendro_path, dpi=150)
    plt.close(fig)

    # UMAP -- widened figsize (was (6.2, 5.4)) and the legend is pinned
    # just outside the right edge of the axes (bbox_to_anchor) instead of
    # matplotlib's "best"-guess auto-placement, so it never sits on top of
    # scattered points regardless of cluster density/shape.
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=42)
    emb = reducer.fit_transform(Xo.values)
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for i, cl in enumerate(sorted(set(labels))):
        mask = labels == cl
        cname, cval = cluster_name(profiles, cl)
        legend_label = f"Cl. {cl}: {cname} (n={mask.sum()})" if cval is None else f"Cl. {cl}: {cname} {cval}% (n={mask.sum()})"
        ax.scatter(emb[mask, 0], emb[mask, 1], s=16 if mask.sum() > 1 else 45,
                   alpha=0.8, color=PALETTE6[i % len(PALETTE6)],
                   marker="o" if mask.sum() > 1 else "*", label=legend_label)
    ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
    ax.set_title(f"{olabel}: UMAP, colored by Ward cluster (n={n})", fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    fig.tight_layout()
    umap_path = f"{PROJECT_DIR}/bdsp_umap_{okey}.png"
    fig.savefig(umap_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # pie -- small slices (<8% of cohort, same convention as the local
    # pipeline's cluster_pie_chart.py) get a leader-line callout out to the
    # label instead of cramped in-wedge text. Bigger figsize than before
    # (was (5.6, 5.6)), with xlim/ylim loosened and label fontsize bumped
    # so the larger pie's callouts don't clip at the edges.
    SMALL_SLICE_FRAC = 0.08
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    colors = [PALETTE6[i % len(PALETTE6)] for i in range(len(sizes))]
    wedges, _ = ax.pie(sizes.values, colors=colors, startangle=90,
                        wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    for w, (cl, cnt) in zip(wedges, sizes.items()):
        ang = (w.theta1 + w.theta2) / 2
        cname, _ = cluster_name(profiles, cl)
        short_name = cname if len(cname) <= 20 else cname[:18] + "…"
        label = f"Cl.{cl}: {short_name}\n{cnt} ({cnt/n*100:.0f}%)"
        if cnt / n > SMALL_SLICE_FRAC:
            x, y = 0.7 * np.cos(np.radians(ang)), 0.7 * np.sin(np.radians(ang))
            ax.text(x, y, label, ha="center", va="center", fontsize=9,
                    color="white", fontweight="bold")
        else:
            edge_x, edge_y = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            label_x, label_y = 1.35 * np.cos(np.radians(ang)), 1.35 * np.sin(np.radians(ang))
            ha = "left" if edge_x >= 0 else "right"
            ax.annotate(label, xy=(edge_x, edge_y), xytext=(label_x, label_y),
                        ha=ha, va="center", fontsize=9, color="#0b0b0b", fontweight="bold",
                        arrowprops=dict(arrowstyle="-", color="#898781", lw=0.9,
                                        connectionstyle="arc3,rad=0"))
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.7, 1.7)
    ax.set_title(f"{olabel}: cluster share (n={n}, {k} clusters)", fontsize=9.5)
    fig.tight_layout()
    pie_path = f"{PROJECT_DIR}/bdsp_pie_{okey}.png"
    fig.savefig(pie_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    per_outcome_cluster[okey] = {
        "n": n, "cutoff": cutoff, "k": k, "sizes": sizes, "profiles": profiles, "n_outliers": n_outliers,
        "merged_groups": merged_groups, "merge_driver": MERGE_DRIVER.get(okey),
        "dendro_b64": b64(dendro_path), "umap_b64": b64(umap_path), "pie_b64": b64(pie_path),
    }

# ==================================================================== bonus: correlation + biclustering (apnea_hypopnea)
CLUSTER_PREFIX = f"apnea_hypopnea|{FULL_STEP}_"
cluster_cols = [CLUSTER_PREFIX + k for k in CLUSTER_KEYS]
Xc_full = df[cluster_cols].copy()
Xc_full.columns = [PREDICTOR_LABELS[k] for k in CLUSTER_KEYS]
Xc = Xc_full.dropna()
Xc = Xc[Xc.abs().max(axis=1) <= OUTLIER_ABS_THRESHOLD]
N = len(Xc)
Zc = linkage(Xc.values, method="ward")

CLINICAL = ["AHI", "OAI", "CAI", "HypI", "ArI", "TotalSleepTimeInHours", "SleepEfficiency"]
corr_df = pd.concat([Xc, df.loc[Xc.index, CLINICAL]], axis=1)
corr = corr_df.corr(method="spearman")
corr_link = linkage(pdist(corr.values, metric="euclidean"), method="average")
corr_order = dendrogram(corr_link, no_plot=True)["leaves"]
corr_reordered = corr.iloc[corr_order, corr_order]

fig, ax = plt.subplots(figsize=(9.5, 9.5))
im = ax.imshow(corr_reordered.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_reordered))); ax.set_xticklabels(corr_reordered.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr_reordered))); ax.set_yticklabels(corr_reordered.columns, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman r")
ax.set_title(f"BDSP apnea/hypopnea full-model predictors + clinical metrics (n={N})", fontsize=10)
fig.tight_layout()
fig.savefig(f"{PROJECT_DIR}/bdsp_correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.close(fig)

names = corr.columns.tolist()
cvals = corr.values
pairs = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        pairs.append((names[i], names[j], cvals[i, j]))
pairs.sort(key=lambda t: -abs(t[2]))
top_pairs = pairs[:8]

# "Biclustering": rows AND columns are the same predictor/clinical-metric
# labels (not subjects) -- the same 27x27 Spearman matrix as the correlation
# figure above, just reordered by sorting each variable by its mean
# correlation with everything else (descending) instead of hierarchical
# clustering, so strongly-positive-correlating variables pack toward one
# corner and negative/weak ones toward the other -- reds together, blues
# together. Symmetric matrix, so the same order is used for both axes.
sort_order = np.argsort(-corr.mean(axis=1).values)
mat = corr.values[np.ix_(sort_order, sort_order)]
names_ordered = [corr.columns[i] for i in sort_order]

fig, ax_main = plt.subplots(figsize=(9.5, 9.5))
im = ax_main.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
ax_main.set_xticks(range(len(names_ordered)))
ax_main.set_xticklabels(names_ordered, rotation=90, fontsize=8)
ax_main.set_yticks(range(len(names_ordered)))
ax_main.set_yticklabels(names_ordered, fontsize=8)
fig.colorbar(im, ax=ax_main, shrink=0.8, label="Spearman r")
ax_main.set_title(f"Predictors x predictors, sorted by mean correlation (n={N})\npositive-correlating (red) grouped together, negative (blue) grouped together", fontsize=10)
fig.tight_layout()
fig.savefig(f"{PROJECT_DIR}/bdsp_biclustered_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("All figures written.")

# ==================================================================== HTML build

def bar_rows_html(rows, scale_max):
    out = []
    for r in rows:
        if r["median"] is None:
            out.append(f'''
      <div class="bar-row">
        <div class="bar-label">{r["step"]}</div>
        <div class="bar-track"><span class="bar-na">no data</span></div>
      </div>''')
            continue
        pct = round(r["median"] / scale_max * 100, 2) if scale_max else 0
        p25pct = round(r["p25"] / scale_max * 100, 2) if scale_max else 0
        p75pct = round(r["p75"] / scale_max * 100, 2) if scale_max else 0
        # Clamp to the track's bounds -- a negative p25 (common for weak
        # add/drop-one predictors) would otherwise push the error bar left
        # of the track entirely, overlapping the predictor-name label.
        p25pct_c = max(0.0, min(100.0, p25pct))
        p75pct_c = max(0.0, min(100.0, p75pct))
        err_w = max(p75pct_c - p25pct_c, 0)
        # Value label clears whichever is further right: the fill or the
        # error bar's right whisker -- so the % text never sits inside the
        # IQR bracket.
        label_left = max(pct, p75pct_c)
        tip = f'{r["step"]}: median {r["median"]}% (IQR {r["p25"]}\u2013{r["p75"]}%, n={r["n"]})'
        out.append(f'''
      <div class="bar-row">
        <div class="bar-label">{r["step"]}</div>
        <div class="bar-track">
          <div class="bar-fill" style="width:{pct}%" title="{tip}"></div>
          <div class="err-bar" style="left:{p25pct_c}%;width:{err_w}%" title="{tip}"></div>
          <div class="bar-value" style="left:calc({label_left}% + 6px)">{r["median"]}%</div>
        </div>
      </div>''')
    return "".join(out)


summary_scale = round(max(r["p75"] for r in full_model_summary) * 1.1, 1)
summary_rows_html = "".join(f'''
      <div class="bar-row">
        <div class="bar-label">{r["label"]}</div>
        <div class="bar-track">
          <div class="bar-fill summary" style="width:{round(r["median"]/summary_scale*100,2)}%" title="{r["label"]}: median {r["median"]}% (IQR {r["p25"]}\u2013{r["p75"]}%, n={r["n"]})"></div>
          <div class="err-bar" style="left:{round(r["p25"]/summary_scale*100,2)}%;width:{round((r["p75"]-r["p25"])/summary_scale*100,2)}%"></div>
          <div class="bar-value" style="left:calc({round(r["median"]/summary_scale*100,2)}% + 6px)">{r["median"]}%</div>
        </div>
      </div>''' for r in full_model_summary)


def stat_panel(sizes, profiles, n, k):
    rows = []
    for i, (cl, cnt) in enumerate(sizes.items()):
        cname, _ = cluster_name(profiles, cl)
        rows.append(f'<div class="stat-row-item"><span class="label"><span class="swatch" style="background:{PALETTE6[i % len(PALETTE6)]}"></span>Cl. {cl}: {cname}</span>'
                     f'<span class="value">{int(cnt)} &middot; {cnt/n*100:.0f}%</span></div>')
    return "".join(rows)


def profile_panel(sizes, profiles):
    rows = []
    for i, cl in enumerate(sizes.index):
        drivers = ", ".join(f"{name} ({val}%)" for name, val, z in profiles[cl][:3])
        rows.append(
            f'<div class="stat-row-item" style="flex-direction:column; align-items:stretch; gap:4px;">'
            f'<span class="label"><span class="swatch" style="background:{PALETTE6[i % len(PALETTE6)]}"></span>Cl. {cl} &mdash; top 3 drivers</span>'
            f'<span class="value" style="white-space:normal; font-weight:500;">{drivers}</span></div>'
        )
    return "".join(rows)


model_sections, addone_sections, pie_dendro_sections, umap_sections = [], [], [], []
for okey, olabel, letter in OUTCOMES:
    od = outcome_step_data[okey]
    valid_vals = [r["p75"] for r in od["rows"] if r["median"] is not None]
    scale_max = round(max(valid_vals) * 1.12, 1)
    n_full = od["rows"][-1]["n"]
    model_sections.append(f'''
    <div class="card">
      <p class="fig-tag">Figure 2{letter}</p>
      <h2>Model-level deviance explained &mdash; {olabel}</h2>
      <p class="desc">Median deviance explained (%) as predictor groups are added, in order, to the model (n={n_full}). Error bars show the interquartile range (25th&ndash;75th percentile).</p>
      <div>{bar_rows_html(od["rows"], scale_max)}</div>
    </div>''')

    ao_rows = outcome_addone_data[okey]
    do_rows = outcome_droponw_data[okey]
    ao_valid = [r["p75"] for r in ao_rows if r["median"] is not None]
    do_valid = [r["p75"] for r in do_rows if r["median"] is not None]
    ao_scale = round(max(ao_valid) * 1.12, 1) if ao_valid else 1
    do_scale = round(max(do_valid) * 1.12, 1) if do_valid else 1
    addone_sections.append(f'''
    <div class="card">
      <p class="fig-tag">Figure 3{letter} &mdash; add-one</p>
      <h2>Add-one deviance explained, by predictor &mdash; {olabel}</h2>
      <p class="desc">Full model decomposed into each predictor's add-one deviance-explained share (n varies slightly per predictor). Error bars show IQR. Sorted high to low.</p>
      <div>{bar_rows_html(ao_rows, ao_scale)}</div>
    </div>
    <div class="card">
      <p class="fig-tag">Figure 3{letter} &mdash; drop-one</p>
      <h2>Drop-one deviance explained, by predictor &mdash; {olabel}</h2>
      <p class="desc">Same full model and same predictors, drop-one share instead: how much deviance explained is lost when that one predictor is removed from the full model. Error bars show IQR. Sorted high to low.</p>
      <div>{bar_rows_html(do_rows, do_scale)}</div>
    </div>''')

    pc = per_outcome_cluster[okey]
    outlier_note = (f" {pc['n_outliers']} numerically-unstable outlier subject excluded (|add-one| &gt; {OUTLIER_ABS_THRESHOLD:.0f}%, a fit-instability artifact, not a real effect)."
                     if pc["n_outliers"] else "")
    merge_note = (" " + "; ".join(f"raw clusters {g} merged (Ward-tree-close, all led by {pc['merge_driver']})"
                                   for g in pc["merged_groups"]) + "."
                  if pc["merged_groups"] else "")
    target_k = TARGET_K.get(okey, 6)
    # Dendrogram is Figure 4{letter}, pie chart is Figure 5{letter} (dendrogram
    # shown first since it's the structure the pie/UMAP colors are drawn
    # from), combined into one card so the two views of the same clusters
    # sit side by side with one shared stat panel (they'd otherwise show
    # identical cluster-size lists twice).
    pie_dendro_sections.append(f'''
    <div class="card">
      <p class="fig-tag">Figures 4{letter} &amp; 5{letter}</p>
      <h2>Hierarchical structure &amp; cluster share &mdash; {olabel}</h2>
      <p class="desc">Ward clusters on this outcome's own {len(CLUSTER_KEYS)}-predictor add-one profile (same predictors as Figure 3{letter}'s add-one chart, excluding RxSupine and the never-fit PLM-history columns), cut at the distance giving closest to {target_k} clusters (n={pc["n"]}, cutoff={pc["cutoff"]:.0f}, {pc["k"]} final clusters). Same cluster colors in both images and in Figure 6{letter}'s UMAP.{outlier_note}{merge_note}</p>
      <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 14px;">
        <div class="img-frame eqh"><img src="data:image/png;base64,{pc["dendro_b64"]}" alt="Ward dendrogram for {olabel}" /></div>
        <div class="img-frame eqh"><img src="data:image/png;base64,{pc["pie_b64"]}" alt="Cluster share pie chart for {olabel}" /></div>
      </div>
      <div class="stat-panel" style="margin-top:14px;"><h3>Cluster sizes</h3><div class="stat-list">{stat_panel(pc["sizes"], pc["profiles"], pc["n"], pc["k"])}</div></div>
    </div>''')
    umap_sections.append(f'''
    <div class="card">
      <p class="fig-tag">Figure 6{letter}</p>
      <h2>UMAP embedding &mdash; {olabel}</h2>
      <p class="desc">Same predictors and same Ward cluster colors as Figures 4{letter}/5{letter}, laid out in 2D by UMAP (n={pc["n"]}). UMAP supplies only the layout; cluster identity comes from Ward linkage.</p>
      <div class="figure-grid">
        <figure style="margin:0;"><div class="img-frame"><img src="data:image/png;base64,{pc["umap_b64"]}" alt="UMAP embedding for {olabel}" /></div></figure>
        <div class="stat-panel"><h3>What distinguishes them</h3><div class="stat-list">{profile_panel(pc["sizes"], pc["profiles"])}</div></div>
      </div>
    </div>''')

pairs_html = "".join(
    f'<tr><td>{a} &harr; {b}</td><td class="r {"pos" if r>=0 else "neg"}">{r:+.2f}</td></tr>'
    for a, b, r in top_pairs
)
corr_b64 = b64(f"{PROJECT_DIR}/bdsp_correlation_matrix.png")
bicluster_b64 = b64(f"{PROJECT_DIR}/bdsp_biclustered_heatmap.png")

html = f'''<title>Deviance analysis &mdash; BDSP figures</title>
<style>
  .viz-root {{
    color-scheme: light;
    --surface-1:      #fcfcfb;
    --page:           #f9f9f7;
    --text-primary:   #0b0b0b;
    --text-secondary: #52514e;
    --text-muted:     #898781;
    --grid:           #e1e0d9;
    --border:         rgba(11,11,11,0.10);
    --seq-450: #2a78d6;
    --seq-500: #256abf;
    --series-2: #eb6834;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:where(:not([data-theme="light"])) .viz-root {{
      color-scheme: dark;
      --surface-1:      #1a1a19;
      --page:           #0d0d0d;
      --text-primary:   #ffffff;
      --text-secondary: #c3c2b7;
      --text-muted:     #898781;
      --grid:           #2c2c2a;
      --border:         rgba(255,255,255,0.10);
      --seq-450: #3987e5;
      --seq-500: #4d94e8;
      --series-2: #d95926;
    }}
  }}
  :root[data-theme="dark"] .viz-root {{
    color-scheme: dark;
    --surface-1:      #1a1a19;
    --page:           #0d0d0d;
    --text-primary:   #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted:     #898781;
    --grid:           #2c2c2a;
    --border:         rgba(255,255,255,0.10);
    --seq-450: #3987e5;
    --seq-500: #4d94e8;
    --series-2: #d95926;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--page); }}
  .viz-root {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--page); color: var(--text-primary); padding: 32px 20px 64px; }}
  .wrap {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ font-size: 22px; font-weight: 650; margin: 0 0 4px; }}
  .subtitle {{ color: var(--text-secondary); font-size: 14px; margin: 0 0 12px; line-height: 1.5; max-width: 68ch; }}
  .callout {{ font-size: 13px; color: var(--text-secondary); line-height: 1.55; background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; margin: 0 0 20px; max-width: 68ch; }}
  .callout b {{ color: var(--text-primary); }}
  .section-divider {{ font-size: 13px; font-weight: 650; letter-spacing: 0.04em; text-transform: uppercase; color: var(--text-muted); margin: 36px 0 12px; border-top: 1px solid var(--grid); padding-top: 20px; }}
  .card {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 20px 22px 22px; margin-bottom: 20px; }}
  .fig-tag {{ font-size: 11px; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase; color: var(--seq-450); margin: 0 0 4px; }}
  .card h2 {{ font-size: 16px; font-weight: 650; margin: 0 0 2px; }}
  .card .desc {{ font-size: 12.5px; color: var(--text-secondary); margin: 0 0 18px; max-width: 66ch; }}
  .bar-row {{ display: flex; align-items: center; min-height: 24px; margin-bottom: 3px; position: relative; }}
  .bar-label {{ width: 215px; flex: 0 0 215px; font-size: 12px; color: var(--text-secondary); padding-right: 10px; text-align: right; }}
  .bar-track {{ flex: 1; position: relative; height: 18px; overflow: hidden; }}
  .bar-fill {{ position: absolute; left: 0; top: 0; height: 18px; border-radius: 0 4px 4px 0; background: var(--seq-450); cursor: default; }}
  .bar-fill:hover {{ background: var(--seq-500); }}
  .bar-fill.summary {{ background: var(--series-2); }}
  .bar-fill.summary:hover {{ filter: brightness(0.92); }}
  .err-bar {{ position: absolute; top: 3px; height: 12px; border-left: 1.5px solid var(--text-primary); border-right: 1.5px solid var(--text-primary); opacity: 0.5; pointer-events: none; }}
  .err-bar::after {{ content: ""; position: absolute; top: 50%; left: 0; right: 0; height: 0; border-top: 1.5px solid var(--text-primary); }}
  .bar-value {{ position: absolute; top: 0; height: 18px; display: flex; align-items: center; font-size: 11.5px; color: var(--text-primary); font-variant-numeric: tabular-nums; white-space: nowrap; pointer-events: none; }}
  .bar-na {{ font-size: 11.5px; color: var(--text-muted); font-style: italic; line-height: 18px; }}
  .foot-note {{ font-size: 11.5px; color: var(--text-muted); margin-top: 4px; max-width: 68ch; }}
  .figure-grid {{ display: grid; grid-template-columns: minmax(0, 7fr) minmax(220px, 3fr); gap: 18px; align-items: start; }}
  @media (max-width: 680px) {{ .figure-grid {{ grid-template-columns: 1fr; }} }}
  .img-frame {{ background: var(--page); border: 1px solid var(--border); border-radius: 8px; padding: 10px; overflow-x: auto; }}
  .img-frame img {{ display: block; width: 100%; height: auto; border-radius: 4px; }}
  .img-frame.eqh {{ aspect-ratio: 2.1 / 1; display: flex; align-items: center; justify-content: center; padding: 10px; }}
  .img-frame.eqh img {{ height: 100%; width: 100%; object-fit: contain; }}
  .stat-panel {{ background: var(--page); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }}
  .stat-panel h3 {{ font-size: 10.5px; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase; color: var(--text-muted); margin: 0 0 10px; }}
  .stat-list {{ display: flex; flex-direction: column; gap: 9px; }}
  .stat-row-item {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; font-size: 12.5px; border-bottom: 1px solid var(--grid); padding-bottom: 8px; }}
  .stat-row-item:last-child {{ border-bottom: none; padding-bottom: 0; }}
  .stat-row-item .label {{ color: var(--text-secondary); }}
  .stat-row-item .value {{ font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .swatch {{ width: 9px; height: 9px; border-radius: 2px; flex: 0 0 9px; display: inline-block; margin-right: 6px; }}
  table.pairs {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  table.pairs th, table.pairs td {{ text-align: left; padding: 5px 4px; border-bottom: 1px solid var(--grid); }}
  table.pairs th {{ font-size: 10px; letter-spacing: 0.05em; text-transform: uppercase; color: var(--text-muted); font-weight: 650; }}
  table.pairs td.r {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 650; }}
  table.pairs td.r.pos {{ color: var(--seq-450); }}
  table.pairs td.r.neg {{ color: var(--series-2); }}
</style>

<div class="viz-root">
  <div class="wrap">
    <h1>BDSP deviance analysis &mdash; full figure set</h1>
    <p class="subtitle">Model-level, add-one, drop-one deviance explained, and Ward/UMAP clustering for five respiratory-event outcome definitions. Source: <code>deviance_results_08262026_N1206.csv</code>.</p>
    <p class="callout">
      <b>{n_total:,} BDSP sessions in the cohort; {n_any:,} ({n_any/n_total*100:.1f}%) have model output.</b> Per-outcome full-model n: apnea/hypopnea {outcome_step_data["apnea_hypopnea"]["rows"][-1]["n"]}, apnea {outcome_step_data["apnea"]["rows"][-1]["n"]}, hypopnea {outcome_step_data["hypopnea"]["rows"][-1]["n"]}, obstructive {outcome_step_data["obstructive_apnea"]["rows"][-1]["n"]}, central {outcome_step_data["central_apnea"]["rows"][-1]["n"]}. The figures below are computed on the sessions with a completed fit for each outcome.
    </p>

    <div class="card">
      <p class="fig-tag">Summary</p>
      <h2>Full-model deviance explained, by outcome</h2>
      <p class="desc">Same five outcomes' full models (last step of Figures 2a&ndash;2e), side by side on a shared scale, with IQR error bars.</p>
      <div>{summary_rows_html}</div>
    </div>

    <div class="section-divider">Figures 2a&ndash;2e &middot; model-level deviance explained</div>
    {"".join(model_sections)}

    <div class="section-divider">Figures 3a&ndash;3e &middot; add-one &amp; drop-one deviance explained, by predictor</div>
    {"".join(addone_sections)}

    <div class="section-divider">Figures 4a&ndash;4e &amp; 5a&ndash;5e &middot; hierarchical structure &amp; cluster share, per outcome</div>
    {"".join(pie_dendro_sections)}

    <div class="section-divider">Figures 6a&ndash;6e &middot; UMAP embedding, per outcome</div>
    {"".join(umap_sections)}

    <div class="section-divider">Bonus &middot; combined view (apnea/hypopnea outcome)</div>
    <div class="card">
      <p class="fig-tag">Correlation</p>
      <h2>Which predictors move together</h2>
      <p class="desc">Spearman correlation across the {len(CLUSTER_KEYS)} apnea/hypopnea full-model add-one predictors plus 7 clinical sleep metrics (n={N}), hierarchically reordered.</p>
      <div class="figure-grid">
        <figure style="margin:0;"><div class="img-frame"><img src="data:image/png;base64,{corr_b64}" alt="Correlation matrix heatmap" /></div></figure>
        <div class="stat-panel"><h3>Strongest pairs</h3><div style="overflow-x:auto;"><table class="pairs"><thead><tr><th>Pair</th><th style="text-align:right">r</th></tr></thead><tbody>{pairs_html}</tbody></table></div></div>
      </div>
    </div>

    <p class="foot-note">Medians/IQRs computed per outcome/step/predictor over every session with a non-missing value (n shown on hover). Each outcome's clustering (4/5/6) uses that outcome's own add-one predictor set, cut at whichever Ward distance lands closest to 6 clusters for that outcome.</p>
  </div>
</div>
'''

open(out_path, "w", encoding="utf-8").write(html)
print(f"Wrote {out_path}")