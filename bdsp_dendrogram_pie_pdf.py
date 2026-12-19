"""
Standalone publication-figure PDF: dendrogram + pie chart side by side, per
outcome, both panels the SAME (square-ish) height -- the dendrogram is
redrawn to fit the pie chart's height (opposite of the web artifact, which
does the reverse: shrinks the pie to match the dendrogram's wide shape).
A PNG can't be resized this way without distortion, so both panels are
redrawn from scratch here as matplotlib subplots sharing one figure size.

Same clustering methodology as build_bdsp_full.py's per-outcome loop (no
merging -- strictly the raw Ward/fcluster result; the one known
numerically-unstable outlier subject excluded; cluster names via one-vs-rest
distinctive-driver contrast; small pie slices get leader-line callouts).
This script only recomputes the Ward linkage/cutoff/labels per outcome
(cheap) -- it does NOT refit UMAP, so it's much faster than a full
build_bdsp_full.py run.

Run: python3 bdsp_dendrogram_pie_pdf.py
Writes: bdsp_dendrogram_pie_figures.pdf (one page per outcome, 5 pages)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
CSV_PATH = f"{PROJECT_DIR}/deviance_results_08262026_N1206.csv"
OUT_PDF = f"{PROJECT_DIR}/bdsp_dendrogram_pie_figures.pdf"

df = pd.read_csv(CSV_PATH)

OUTCOMES = [
    ("apnea_hypopnea",     "Apnea / hypopnea"),
    ("apnea",              "Apnea"),
    ("hypopnea",           "Hypopnea"),
    ("obstructive_apnea",  "Obstructive apnea"),
    ("central_apnea",      "Central apnea"),
]
FULL_STEP = ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+"
             "history_apnea+history_arousal+history_plm+history_spindle(RxSupine)")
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
CLUSTER_KEYS = list(PREDICTOR_LABELS.keys())  # RxSupine already excluded above
PALETTE = ["#2a78d6", "#eb6834", "#3f8a5b", "#b6791f", "#7a6ba8", "#c3c2b7", "#c9467a"]
OUTLIER_ABS_THRESHOLD = 150.0
TARGET_K = {"apnea": 7}
MIN_CUTOFF = {"apnea": 150.0}
WEAK_CONTRAST_Z = 0.35


def best_cutoff_for_k(Z, target_k=6, min_cutoff=None):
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


def distinctive_drivers(Xo, cluster_labels, top_n=1):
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
    name, val, z = profiles[cl][0]
    if z < WEAK_CONTRAST_Z:
        return "Mixed/low-signal", None
    return name, val


def make_link_color_func(Z, leaf_cluster, palette, default_color="#c9c8c2"):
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
            return palette[(next(iter(labels)) - 1) % len(palette)]
        return default_color

    return link_color_func


with PdfPages(OUT_PDF) as pdf:
    for okey, olabel in OUTCOMES:
        prefix = f"{okey}|{FULL_STEP}_"
        cols = [prefix + k for k in CLUSTER_KEYS]
        Xo = df[cols].copy()
        Xo.columns = list(PREDICTOR_LABELS.values())
        Xo = Xo.dropna()
        Xo = Xo[Xo.abs().max(axis=1) <= OUTLIER_ABS_THRESHOLD]
        n = len(Xo)

        Z = linkage(Xo.values, method="ward")
        cutoff, k = best_cutoff_for_k(Z, target_k=TARGET_K.get(okey, 6), min_cutoff=MIN_CUTOFF.get(okey))
        labels = fcluster(Z, t=cutoff, criterion="distance")
        sizes = pd.Series(labels).value_counts().sort_index()
        profiles = distinctive_drivers(Xo, labels, top_n=1)

        # Pie chart keeps its full height; dendrogram gets a shorter panel
        # (70% of that height) rather than matching it exactly -- matching
        # made the dendrogram look too tall for how little vertical detail
        # it actually needs.
        fig = plt.figure(figsize=(11.5, 5.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[0.7, 0.3], width_ratios=[1, 1])
        ax_dendro = fig.add_subplot(gs[0, 0])
        ax_pie = fig.add_subplot(gs[:, 1])

        link_color_func = make_link_color_func(Z, labels, PALETTE)
        dendrogram(Z, ax=ax_dendro, truncate_mode="lastp", p=25, link_color_func=link_color_func, no_labels=True)
        ax_dendro.axhline(cutoff, color="#898781", linestyle="--", linewidth=1)
        ax_dendro.set_title(f"Ward dendrogram (n={n}, {k} clusters)", fontsize=10)
        ax_dendro.set_yticks([])
        for spine in ax_dendro.spines.values():
            spine.set_visible(False)

        colors = [PALETTE[i % len(PALETTE)] for i in range(len(sizes))]
        wedges, _ = ax_pie.pie(sizes.values, colors=colors, startangle=90,
                                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
        # Every slice gets a leader-line callout, not just small ones -- the
        # two-line "Cl.X: name / count (pct%)" label doesn't reliably fit
        # inside even a mid-sized wedge, so keep every label outside the pie
        # with a line pointing back to its slice. Alternate the label radius
        # so labels on adjacent slices don't collide.
        for i, (w, (cl, cnt)) in enumerate(zip(wedges, sizes.items())):
            ang = (w.theta1 + w.theta2) / 2
            cname, _ = cluster_name(profiles, cl)
            label = f"Cl.{cl}: {cname}\n{cnt} ({cnt/n*100:.0f}%)"
            edge_x, edge_y = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            label_r = 1.32 if i % 2 == 0 else 1.58
            label_x, label_y = label_r * edge_x, label_r * edge_y
            ha = "left" if edge_x >= 0 else "right"
            ax_pie.annotate(label, xy=(edge_x, edge_y), xytext=(label_x, label_y),
                             ha=ha, va="center", fontsize=7.5, color="#0b0b0b", fontweight="bold",
                             arrowprops=dict(arrowstyle="-", color="#898781", lw=0.9))
        ax_pie.set_xlim(-2.5, 2.5)
        ax_pie.set_ylim(-1.8, 1.8)
        ax_pie.set_title(f"Cluster share (n={n}, {k} clusters)", fontsize=10)

        fig.suptitle(f"{olabel}: hierarchical structure & cluster share", fontsize=12, y=1.01)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        print(f"{okey}: n={n}, cutoff={cutoff:.1f}, k={k} -> page written")

print(f"\nSaved {OUT_PDF}")
