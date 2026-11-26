"""
clustering_analysis.py
======================

Per-apnea-type profiling, cleaning, hierarchical clustering, and visualization of
the subject-level "add-one" deviance-explained results in ``deviance_results_n3072.csv``.

The five apnea event types analysed separately:
    apnea_hypopnea, apnea, hypopnea, obstructive_apnea, central_apnea

For each apnea type ``T`` the columns of interest are the full-model add-one predictor
columns:

    T|stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea
      +history_arousal+history_plm+history_spindle(RxSupine)_<predictor>_add

Each such column holds the deviance explained (percentage points) contributed by
adding ``<predictor>`` last to the full model, for that subject.

Pipeline per apnea type
-----------------------
1. Report summary statistics of every add-one column, including missing rate.
2. Drop subjects (rows) that are entirely missing across the columns of interest.
3. Drop columns that are entirely missing (``Hist_plm_short_add`` / ``Hist_plm_long_add``).
4. Fill every remaining NaN with 0 (a missing add-one contribution == no added deviance).
5. Remove the single extreme outlier subject.
6. Hierarchical clustering of the resulting complete dataset:
   winsorize (1/99 pct) -> RobustScaler -> Ward linkage on Euclidean distance.
   Cut height chosen by the maximum mean silhouette coefficient over k = 2..10.
   (A bootstrap cluster-stability check -- a lightweight stand-in for R's pvclust
   AU p-values -- is also printed.)

"Top 3 drivers" of a cluster
----------------------------
For a given cluster, rank the full-model add-one predictors by their MEDIAN add-one
deviance explained (percentage points) across the subjects in that cluster. The three
predictors with the highest median are that cluster's *drivers*: the measurement
domains that contribute most to model performance for that subgroup.

Plots produced (written under ``outputs/``)
------------------------------------------
1. plot1_model_summary/  -- one cross-apnea horizontal bar plot: median (IQR error bar)
   of each apnea type's full-model deviance explained, sorted descending, x-axis in %.
2. plot2_model_comparison/<T>.png -- horizontal bar plot comparing the model-level
   deviance explained across all 10 nested models for that apnea type, median + IQR,
   sorted descending.
3. plot3_dendro_pie/<T>.png -- dendrogram (left) + single pie (right, one wedge per
   cluster sized by subject count, labelled with top-3 drivers). Cluster colours are
   identical between the two panels.
4. plot4_umap/<T>.png -- 2-D UMAP embedding coloured by cluster (same colours).
5. plot5_corr/<T>.png -- Spearman correlation matrix across the full-model add-one
   predictors plus the sleep metrics (TotalSleepTimeInHours .. SpindleDuration_c4-m1),
   reordered by biclustering.
6. plot6_cluster_bars/<T>__<group>.png -- grouped bar plots (predictors + sleep
   metrics, z-scored) comparing clusters, with Kruskal-Wallis + Dunn post-hoc and
   significance stars (* p<0.05, ** p<0.01, *** p<0.001).

Run:  python3 clustering_analysis.py
"""

from __future__ import annotations

import os
import sys
import shutil
import subprocess
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import SpectralCoclustering

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "deviance_results_n3072.csv")
OUTDIR = os.path.join(HERE, "outputs")

APNEA_TYPES = ["apnea_hypopnea", "apnea", "hypopnea", "obstructive_apnea", "central_apnea"]

FULL_SPEC = (
    "stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea"
    "+history_arousal+history_plm+history_spindle(RxSupine)"
)

ALLMISS_DROP_FRAC = 1.0      # drop a column only if its missing fraction is >= this
OUTLIER_ROBUST_Z = 20.0      # per-row max robust |z| above which a subject is flagged
OUTLIER_GAP_RATIO = 3.0      # lone-outlier rule: drop worst only if >= this x next-worst
K_RANGE = range(2, 11)       # candidate numbers of clusters for the silhouette scan
WINSOR_PCT = (1.0, 99.0)     # per-predictor winsorizing limits before scaling
RANDOM_STATE = 0
N_BOOT = 100                 # bootstrap resamples for the cluster-stability check

SIG_LEVELS = [(0.001, "***"), (0.01, "**"), (0.05, "*")]

SLEEP_METRIC_START = "TotalSleepTimeInHours"
SLEEP_METRIC_END = "SpindleDuration_c4-m1"

# Okabe-Ito colour-blind-safe qualitative palette, ordered for adjacent separation.
CLUSTER_PALETTE = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#F0E442",  # yellow
    "#999999",  # grey
    "#000000",  # black
    "#661100",  # dark brown
]

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.random.seed(RANDOM_STATE)


# --------------------------------------------------------------------------------------
# Optional dependency: scikit-posthocs (Dunn's test). Falls back to a local implementation.
# --------------------------------------------------------------------------------------
def _load_posthocs():
    try:
        import scikit_posthocs as sp  # noqa: F401

        return sp
    except ImportError:
        pass
    try:
        print("Installing scikit-posthocs ...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", "scikit-posthocs"]
        )
        import scikit_posthocs as sp  # noqa: F401

        return sp
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  could not install scikit-posthocs ({exc}); using local Dunn's test.")
        return None


_SP = _load_posthocs()


def dunn_test(groups: dict[object, np.ndarray]) -> pd.DataFrame:
    """Dunn's all-pairs test with Holm correction. Returns a p-value DataFrame.

    Uses scikit-posthocs when available, otherwise a local rank-sum implementation
    with tie correction (Dunn, 1964).
    """
    labels = list(groups)
    if _SP is not None:
        vals, grp = [], []
        for lab, arr in groups.items():
            vals.extend(arr.tolist())
            grp.extend([lab] * len(arr))
        df = pd.DataFrame({"v": vals, "g": grp})
        return _SP.posthoc_dunn(df, val_col="v", group_col="g", p_adjust="holm")

    all_vals = np.concatenate([groups[l] for l in labels])
    ranks = stats.rankdata(all_vals)
    N = len(all_vals)
    # tie correction term
    _, counts = np.unique(all_vals, return_counts=True)
    ties = np.sum(counts ** 3 - counts)
    sigma_factor = (N * (N + 1) / 12.0) - ties / (12.0 * (N - 1))

    idx = 0
    mean_rank, n_i = {}, {}
    for lab in labels:
        m = len(groups[lab])
        mean_rank[lab] = ranks[idx:idx + m].mean()
        n_i[lab] = m
        idx += m

    raw = {}
    for a, b in combinations(labels, 2):
        se = np.sqrt(sigma_factor * (1.0 / n_i[a] + 1.0 / n_i[b]))
        z = (mean_rank[a] - mean_rank[b]) / se if se > 0 else 0.0
        raw[(a, b)] = 2.0 * stats.norm.sf(abs(z))

    # Holm correction across the pair family
    pairs = list(raw)
    ordered = sorted(pairs, key=lambda p: raw[p])
    m = len(ordered)
    adj = {}
    running = 0.0
    for i, p in enumerate(ordered):
        val = min(1.0, (m - i) * raw[p])
        running = max(running, val)
        adj[p] = running

    out = pd.DataFrame(1.0, index=labels, columns=labels, dtype=float)
    for (a, b), v in adj.items():
        out.loc[a, b] = v
        out.loc[b, a] = v
    return out


def stars(p: float) -> str:
    for thr, mark in SIG_LEVELS:
        if p < thr:
            return mark
    return ""


# --------------------------------------------------------------------------------------
# Column helpers
# --------------------------------------------------------------------------------------
def add_cols(df: pd.DataFrame, t: str) -> list[str]:
    prefix = f"{t}|{FULL_SPEC}_"
    return [c for c in df.columns if c.startswith(prefix) and c.endswith("_add")]


def model_dev_cols(df: pd.DataFrame, t: str) -> list[str]:
    return [
        c for c in df.columns
        if c.startswith(f"{t}|") and c.endswith("_model_dev_exp")
    ]


def full_model_dev_col(df: pd.DataFrame, t: str) -> str:
    return f"{t}|{FULL_SPEC}_model_dev_exp"


def sleep_metric_cols(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    i0 = cols.index(SLEEP_METRIC_START)
    i1 = cols.index(SLEEP_METRIC_END)
    return cols[i0:i1 + 1]


def short_name(col: str) -> str:
    """'...(RxSupine)_HeartRate_add' -> 'HeartRate'."""
    tail = col.split(")_", 1)[-1]
    if tail.endswith("_add"):
        tail = tail[:-4]
    return tail


def model_spec(col: str, t: str) -> str:
    """'T|stage_5+body_position(RxSupine)_model_dev_exp' -> 'stage_5+body_position'."""
    name = col[len(t) + 1:]
    name = name[:-len("_model_dev_exp")]
    return name.replace("(RxSupine)", "")


def model_incremental_labels(cols: list[str], t: str) -> list[str]:
    """Label each nested model by the predictor block it adds over the previous one,
    e.g. ['stage_5', '+body_position', '+time', ..., '+history_spindle']."""
    specs = [model_spec(c, t).split("+") for c in cols]
    labels = []
    prev: set[str] = set()
    for parts in specs:
        added = [p for p in parts if p not in prev]
        labels.append("+".join(added) if prev else "+".join(parts))
        prev = set(parts)
    return labels


# --------------------------------------------------------------------------------------
# Summary statistics
# --------------------------------------------------------------------------------------
def summarize(matrix: pd.DataFrame) -> pd.DataFrame:
    n = len(matrix)
    rows = []
    for c in matrix.columns:
        s = matrix[c]
        v = s.dropna()
        rows.append({
            "column": c,
            "n_present": int(v.shape[0]),
            "n_missing": int(s.isna().sum()),
            "missing_rate": s.isna().mean(),
            "mean": v.mean() if len(v) else np.nan,
            "sd": v.std() if len(v) else np.nan,
            "min": v.min() if len(v) else np.nan,
            "q25": v.quantile(0.25) if len(v) else np.nan,
            "median": v.median() if len(v) else np.nan,
            "q75": v.quantile(0.75) if len(v) else np.nan,
            "max": v.max() if len(v) else np.nan,
        })
    out = pd.DataFrame(rows)
    out.attrs["n_subjects"] = n
    return out


# --------------------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------------------
def clean_matrix(df: pd.DataFrame, t: str):
    """Return (X, kept_ids, report) for the complete, outlier-free add-one matrix."""
    cols = add_cols(df, t)
    raw = df[cols].copy()
    raw.columns = [short_name(c) for c in cols]
    raw.index = df["BDSPPatientID"].values

    report = {"n_raw_rows": raw.shape[0], "n_raw_cols": raw.shape[1]}

    # 2. drop rows entirely missing across the columns of interest
    all_missing_rows = raw.isna().all(axis=1)
    step1 = raw.loc[~all_missing_rows]
    report["n_allmissing_rows_dropped"] = int(all_missing_rows.sum())
    report["n_rows_after_rowdrop"] = step1.shape[0]

    # 3. drop columns entirely missing (missing fraction >= ALLMISS_DROP_FRAC)
    col_missing = step1.isna().mean()
    drop_cols = col_missing[col_missing >= ALLMISS_DROP_FRAC].index.tolist()
    step2 = step1.drop(columns=drop_cols)
    report["cols_dropped"] = drop_cols
    report["n_cols_after_coldrop"] = step2.shape[1]
    report["residual_missing_by_col"] = (
        step2.isna().mean().loc[lambda s: s > 0].sort_values(ascending=False).to_dict()
    )

    # 4. fill remaining NaN with 0
    filled = step2.fillna(0.0)

    # 5. remove the single extreme outlier subject
    #    (per-row max robust |z| = |x - median| / IQR across predictors; drop the one
    #     subject whose worst predictor is most extreme, provided it clears the threshold)
    med = filled.median()
    iqr = filled.quantile(0.75) - filled.quantile(0.25)
    iqr = iqr.replace(0.0, np.nan)
    robust_z = (filled - med).abs().div(iqr, axis=1)
    row_max_z = robust_z.max(axis=1).sort_values(ascending=False)
    flagged = row_max_z[row_max_z > OUTLIER_ROBUST_Z]
    report["flagged_subjects"] = {int(k): float(v) for k, v in flagged.items()}

    # Remove the worst subject only when it is a *lone* outlier: either it is the only
    # subject over the threshold, or it stands well clear of the rest of the tail
    # (worst robust |z| >= OUTLIER_GAP_RATIO x the next-worst). Otherwise the tail is a
    # gradient, not an outlier, and nothing is dropped.
    drop = []
    if len(flagged) == 1:
        drop = [flagged.index[0]]
    elif len(flagged) >= 2 and flagged.iloc[0] >= OUTLIER_GAP_RATIO * flagged.iloc[1]:
        drop = [flagged.index[0]]
    report["outlier_subject"] = {int(d): float(row_max_z[d]) for d in drop}
    X = filled.drop(index=drop)
    report["n_rows_complete"] = X.shape[0]

    return X, X.index.to_numpy(), report


# --------------------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------------------
def winsorize(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = a.copy().astype(float)
    for j in range(out.shape[1]):
        lb, ub = np.nanpercentile(out[:, j], [lo, hi])
        out[:, j] = np.clip(out[:, j], lb, ub)
    return out


def cluster(X: pd.DataFrame):
    """winsorize -> RobustScaler -> Ward linkage; choose k by max silhouette."""
    Xw = winsorize(X.to_numpy(), *WINSOR_PCT)
    Xs = RobustScaler().fit_transform(Xw)

    Z = linkage(Xs, method="ward")

    sils = {}
    for k in K_RANGE:
        labels_k = fcluster(Z, t=k, criterion="maxclust")
        if len(np.unique(labels_k)) < 2:
            continue
        sils[k] = silhouette_score(Xs, labels_k, metric="euclidean")
    k_star = max(sils, key=sils.get)
    labels = fcluster(Z, t=k_star, criterion="maxclust")

    stability = bootstrap_stability(Xs, k_star)
    return {
        "Xs": Xs,
        "Z": Z,
        "labels": labels,
        "k_star": k_star,
        "silhouettes": sils,
        "stability": stability,
    }


def bootstrap_stability(Xs: np.ndarray, k: int, n_boot: int = N_BOOT) -> dict[int, float]:
    """Mean Jaccard overlap of each reference cluster across bootstrap resamples."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = Xs.shape[0]
    ref = fcluster(linkage(Xs, method="ward"), t=k, criterion="maxclust")
    ref_sets = {c: set(np.where(ref == c)[0]) for c in np.unique(ref)}
    acc = {c: [] for c in ref_sets}

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        uniq = np.unique(idx)
        if len(uniq) < k + 1:
            continue
        bl = fcluster(linkage(Xs[uniq], method="ward"), t=k, criterion="maxclust")
        boot_sets = [set(uniq[bl == c].tolist()) for c in np.unique(bl)]
        for c, rs in ref_sets.items():
            best = 0.0
            for bs in boot_sets:
                inter = len(rs & bs)
                union = len(rs | bs)
                if union:
                    best = max(best, inter / union)
            acc[c].append(best)

    return {int(c): float(np.mean(v)) if v else float("nan") for c, v in acc.items()}


R_SCRIPT_PATH = os.path.join(HERE, "pvclust_au.R")
PVCLUST_NBOOT = 1000          # bootstrap replicates per resample size (pvclust/publication default)


def _find_rscript() -> str | None:
    exe = shutil.which("Rscript")
    if exe:
        return exe
    for candidate in ("/opt/homebrew/bin/Rscript", "/usr/local/bin/Rscript"):
        if os.path.exists(candidate):
            return candidate
    return None


def run_pvclust_au(X: pd.DataFrame, Xs: np.ndarray, k_star: int, t: str,
                    nboot: int = PVCLUST_NBOOT) -> pd.DataFrame | None:
    """Real pvclust (R) multiscale-bootstrap AU p-values for the same winsorized +
    robust-scaled matrix / Ward-linkage cut already used by cluster(). Answers the
    caveat directly: is the k_star split (which bootstrap_stability already flagged
    as only 0.28-0.48 Jaccard-stable for the small peeled-off group) actually
    AU-significant? Returns a DataFrame with one row per cluster (k, cluster, n, au, bp),
    or None if R/pvclust isn't available.
    """
    rscript = _find_rscript()
    if rscript is None:
        print("  [pvclust] Rscript not found on PATH -- skipping AU p-value check")
        return None

    in_dir = _ensure("pvclust_input")
    in_csv = os.path.join(in_dir, f"{t}.csv")
    pd.DataFrame(Xs, columns=X.columns, index=X.index).reset_index(names="BDSPPatientID").to_csv(
        in_csv, index=False
    )

    out_prefix = os.path.join(_ensure("pvclust"), t)
    ncores = max(1, (os.cpu_count() or 2) - 1)
    cmd = [rscript, R_SCRIPT_PATH, in_csv, out_prefix, str(k_star), str(nboot), str(ncores)]
    print(f"  [pvclust] running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        print(f"  [pvclust] {line}")
    if proc.returncode != 0:
        print(f"  [pvclust] FAILED (exit {proc.returncode}):\n{proc.stderr}")
        return None

    kstar_csv = f"{out_prefix}_kstar_au.csv"
    if not os.path.exists(kstar_csv):
        print(f"  [pvclust] expected output {kstar_csv} missing")
        return None
    return pd.read_csv(kstar_csv)


def cluster_colors(labels: np.ndarray) -> dict[int, str]:
    return {int(lab): CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)]
            for i, lab in enumerate(sorted(np.unique(labels)))}


def top_drivers(X: pd.DataFrame, labels: np.ndarray, lab: int, n: int = 3) -> list[str]:
    sub = X.loc[labels == lab]
    return sub.median().sort_values(ascending=False).head(n).index.tolist()


# --------------------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------------------
def _ensure(subdir: str) -> str:
    path = os.path.join(OUTDIR, subdir)
    os.makedirs(path, exist_ok=True)
    return path


def _hbar_median_iqr(ax, names, med, lo, hi, colors=None, xlabel="%"):
    order = np.argsort(med)[::-1]
    names = [names[i] for i in order]
    med = np.asarray(med)[order]
    err = np.vstack([med - np.asarray(lo)[order], np.asarray(hi)[order] - med])
    y = np.arange(len(names))[::-1]
    bar_colors = None
    if colors is not None:
        bar_colors = [colors[i] for i in order]
    ax.barh(y, med, xerr=err, color=bar_colors or "#4C78A8",
            error_kw=dict(ecolor="#444444", capsize=3, lw=1), height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#DDDDDD", lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# --------------------------------------------------------------------------------------
# Plot 1: cross-apnea model-level deviance explained
# --------------------------------------------------------------------------------------
def plot1_model_summary(per_type_full_dev: dict[str, pd.Series]):
    names, med, lo, hi = [], [], [], []
    for t, s in per_type_full_dev.items():
        names.append(t)
        med.append(s.median())
        lo.append(s.quantile(0.25))
        hi.append(s.quantile(0.75))

    fig, ax = plt.subplots(figsize=(8, 3.6))
    _hbar_median_iqr(ax, names, med, lo, hi,
                     xlabel="Model-level deviance explained (%)")
    ax.set_title("Full-model deviance explained across apnea types\n"
                 "(bar = median across subjects, error bar = IQR)", fontsize=10)
    fig.tight_layout()
    out = os.path.join(_ensure("plot1_model_summary"),
                       "model_level_deviance_summary.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Plot 2: per-apnea model comparison across nested models
# --------------------------------------------------------------------------------------
def plot2_model_comparison(df: pd.DataFrame, t: str, keep_ids: np.ndarray):
    cols = model_dev_cols(df, t)
    sub = df.loc[df["BDSPPatientID"].isin(keep_ids), cols]
    inc = model_incremental_labels(cols, t)
    names = [f"M{i + 1}: {lab}" for i, lab in enumerate(inc)]
    med = sub.median().to_numpy()
    lo = sub.quantile(0.25).to_numpy()
    hi = sub.quantile(0.75).to_numpy()

    fig, ax = plt.subplots(figsize=(10, 4.8))
    _hbar_median_iqr(ax, names, med, lo, hi,
                     xlabel="Model-level deviance explained (%)")
    ax.set_title(f"{t}: model-level deviance explained across nested models\n"
                 "median across subjects, error bar = IQR; label = predictor block added",
                 fontsize=9)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.88, bottom=0.12)
    out = os.path.join(_ensure("plot2_model_comparison"), f"{t}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Plot 3: dendrogram + pie
# --------------------------------------------------------------------------------------
def plot3_dendro_pie(res: dict, X: pd.DataFrame, colors: dict[int, str], t: str):
    Z, labels, k_star = res["Z"], res["labels"], res["k_star"]
    n = len(labels)

    # link_color_func: colour each link by the cluster of its descendant leaves
    leaf_cluster = {i: labels[i] for i in range(n)}
    link_cluster = {}
    for i, (a, b, _, _) in enumerate(Z):
        a, b = int(a), int(b)
        ca = leaf_cluster.get(a) if a < n else link_cluster.get(a)
        cb = leaf_cluster.get(b) if b < n else link_cluster.get(b)
        cur = ca if ca == cb else None
        link_cluster[n + i] = cur

    def lcf(node_id):
        c = link_cluster.get(node_id)
        return colors[int(c)] if c is not None else "#BBBBBB"

    # cut height: midpoint between the merge that creates k_star clusters and the next
    heights = np.sort(Z[:, 2])
    cut = (heights[-(k_star)] + heights[-(k_star - 1)]) / 2 if k_star > 1 else heights[-1]

    fig, (axd, axp) = plt.subplots(1, 2, figsize=(16, 6.5),
                                   gridspec_kw={"width_ratios": [1.7, 1]})

    dendrogram(Z, ax=axd, no_labels=True, color_threshold=cut,
               link_color_func=lcf)
    axd.axhline(cut, color="#888888", ls="--", lw=1)
    axd.set_title(f"{t}: Ward dendrogram  (k = {k_star}, "
                  f"silhouette = {res['silhouettes'][k_star]:.3f})", fontsize=10)
    axd.set_ylabel("Ward linkage distance")
    for spine in ("top", "right"):
        axd.spines[spine].set_visible(False)

    counts = pd.Series(labels).value_counts().sort_index()
    total = int(counts.sum())
    wedge_colors = [colors[int(c)] for c in counts.index]
    wedges, _ = axp.pie(counts.values, colors=wedge_colors,
                        startangle=90, counterclock=False,
                        wedgeprops=dict(edgecolor="white", linewidth=2))
    leg_labels = []
    for c in counts.index:
        drv = top_drivers(X, labels, int(c))
        leg_labels.append(f"C{int(c)}  n={counts[c]} ({counts[c] / total:.0%})  "
                          f"drivers: {', '.join(drv)}")
    axp.legend(wedges, leg_labels, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               frameon=False, fontsize=8)
    axp.set_title("Cluster sizes and top-3 drivers", fontsize=10)

    fig.text(0.5, 0.015,
             "driver = add-one predictor with the highest median deviance explained "
             "within its cluster; cluster colours match the dendrogram",
             ha="center", fontsize=8, style="italic")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.9,
                        bottom=0.10 + 0.028 * len(counts))
    out = os.path.join(_ensure("plot3_dendro_pie"), f"{t}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Plot 4: UMAP
# --------------------------------------------------------------------------------------
def plot4_umap(res: dict, colors: dict[int, str], t: str):
    import umap  # local import: slow to load

    emb = umap.UMAP(random_state=RANDOM_STATE, n_neighbors=30, min_dist=0.1).fit_transform(
        res["Xs"]
    )
    labels = res["labels"]
    fig, ax = plt.subplots(figsize=(7, 6))
    for c in sorted(np.unique(labels)):
        m = labels == c
        ax.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.7,
                   color=colors[int(c)], label=f"C{int(c)} (n={m.sum()})")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"{t}: UMAP embedding of the add-one predictor space", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out = os.path.join(_ensure("plot4_umap"), f"{t}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Plot 5: Spearman correlation matrix, biclustered
# --------------------------------------------------------------------------------------
def plot5_corr(df: pd.DataFrame, X: pd.DataFrame, t: str):
    sleep = sleep_metric_cols(df)
    sleep_df = df.set_index("BDSPPatientID").loc[X.index, sleep]
    feat = pd.concat([X, sleep_df], axis=1)
    feat = feat.loc[:, feat.nunique() > 1]

    corr = feat.corr(method="spearman")
    M = corr.to_numpy()
    M = np.nan_to_num(M, nan=0.0)

    n_bic = min(5, max(2, M.shape[0] // 8))
    try:
        model = SpectralCoclustering(n_clusters=n_bic, random_state=RANDOM_STATE)
        model.fit(M + 1.0)  # shift to keep non-negative
        order = np.argsort(model.row_labels_)
    except Exception:
        order = np.arange(M.shape[0])

    Mo = M[np.ix_(order, order)]
    names = [corr.columns[i] for i in order]

    fig, ax = plt.subplots(figsize=(0.22 * len(names) + 3, 0.22 * len(names) + 3))
    im = ax.imshow(Mo, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_title(f"{t}: Spearman correlation (add-one predictors + sleep metrics)\n"
                 f"reordered by spectral biclustering", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman rho")
    fig.tight_layout()
    out = os.path.join(_ensure("plot5_corr"), f"{t}.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Plot 6: grouped bars per cluster with KW + Dunn
# --------------------------------------------------------------------------------------
FEATURE_GROUPS = {
    "sleep_architecture": [
        "TotalSleepTimeInHours", "SleepEfficiency", "WASOInMinutes",
        "SleepLatencyInMinutes", "REMLatencyInMinutes", "N1TimeInMinutes",
        "N2TimeInMinutes", "N3TimeInMinutes", "NREMTimeInMinutes", "REMTimeInMinutes",
        "N1Perc", "N2Perc", "N3Perc", "NREMPerc", "REMPerc",
    ],
    "apnea_arousal_plm_indices": [
        "AHI", "OAI", "CAI", "HypI", "AHI_NREM", "OAI_NREM", "CAI_NREM", "HypI_NREM",
        "AHI_REM", "OAI_REM", "CAI_REM", "HypI_REM", "RERAI", "ArI", "ArI_NREM",
        "ArI_REM", "PLMI", "PLMI_NREM", "PLMI_REM",
    ],
    "position_and_spindles": [
        "SupinePerc", "NREMSupinePerc", "REMSupinePerc", "LateralPerc",
        "NREMLateralPerc", "REMLateralPerc", "SpindleDensity_c4-m1",
        "SpindleFrequency_c4-m1", "SpindleAmplitude_c4-m1", "SpindleDuration_c4-m1",
    ],
}


def _zscore(s: pd.Series) -> pd.Series:
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0.0


def plot6_cluster_bars(df, X, res, colors, t):
    labels = res["labels"]
    uniq = sorted(np.unique(labels))
    sleep_full = df.set_index("BDSPPatientID").loc[X.index]

    groups = {"add_one_predictors": list(X.columns)}
    groups.update(FEATURE_GROUPS)

    outs = []
    for gname, feats in groups.items():
        if gname == "add_one_predictors":
            data = X.copy()
        else:
            feats = [f for f in feats if f in sleep_full.columns]
            data = sleep_full[feats].copy()
        data = data.loc[:, data.nunique() > 1]
        if data.shape[1] == 0:
            continue
        dataz = data.apply(_zscore)

        feats = list(data.columns)
        nfeat = len(feats)
        fig, ax = plt.subplots(figsize=(max(8, 0.85 * nfeat), 5.5))
        width = 0.8 / len(uniq)
        xbase = np.arange(nfeat)

        group_top = np.zeros(nfeat)
        for gi, c in enumerate(uniq):
            m = labels == c
            g = dataz.loc[m]
            med = g.median().reindex(feats).to_numpy()
            q1 = g.quantile(0.25).reindex(feats).to_numpy()
            q3 = g.quantile(0.75).reindex(feats).to_numpy()
            err = np.vstack([med - q1, q3 - med])          # non-negative by construction
            xpos = xbase + gi * width - 0.4 + width / 2
            ax.bar(xpos, med, width=width * 0.95, color=colors[int(c)],
                   label=f"C{int(c)}", yerr=err,
                   error_kw=dict(ecolor="#666666", lw=0.7, capsize=2))
            group_top = np.maximum(group_top, np.maximum(q3, med))

        # KW + Dunn per feature
        for fi, f in enumerate(feats):
            arrs = {c: dataz.loc[labels == c, f].dropna().to_numpy() for c in uniq}
            arrs = {c: a for c, a in arrs.items() if len(a) >= 3}
            if len(arrs) < 2:
                continue
            try:
                H, p_kw = stats.kruskal(*arrs.values())
            except ValueError:
                continue
            if p_kw >= 0.05:
                continue
            pmat = dunn_test(arrs)
            sig_pairs = [(a, b, pmat.loc[a, b])
                         for a, b in combinations(list(arrs), 2)
                         if pmat.loc[a, b] < 0.05]
            if not sig_pairs:
                continue
            level = group_top[fi] + 0.15
            step = 0.35
            for j, (a, b, pv) in enumerate(sorted(sig_pairs, key=lambda x: x[2])):
                ia, ib = uniq.index(a), uniq.index(b)
                xa = xbase[fi] + ia * width - 0.4 + width / 2
                xb = xbase[fi] + ib * width - 0.4 + width / 2
                yy = level + j * step
                ax.plot([xa, xa, xb, xb], [yy, yy + 0.08, yy + 0.08, yy],
                        lw=0.8, color="#333333")
                ax.text((xa + xb) / 2, yy + 0.06, stars(pv), ha="center",
                        va="bottom", fontsize=9)

        ax.set_xticks(xbase)
        ax.set_xticklabels(feats, rotation=90, fontsize=7)
        ax.set_ylabel("z-score (per feature, across complete subjects)")
        ax.set_title(f"{t} - {gname}: cluster comparison\n"
                     "Kruskal-Wallis + Dunn (Holm); * p<0.05  ** p<0.01  *** p<0.001",
                     fontsize=10)
        ax.legend(frameon=False, fontsize=8, ncol=len(uniq))
        ax.grid(axis="y", color="#DDDDDD", lw=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        out = os.path.join(_ensure("plot6_cluster_bars"), f"{t}__{gname}.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        outs.append(out)
    return outs


def plot_silhouette(res: dict, t: str):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ks = list(res["silhouettes"])
    vs = [res["silhouettes"][k] for k in ks]
    ax.plot(ks, vs, "-o", color="#4C78A8")
    ax.axvline(res["k_star"], color="#D55E00", ls="--", lw=1,
               label=f"k* = {res['k_star']}")
    ax.set_xlabel("number of clusters k")
    ax.set_ylabel("mean silhouette coefficient")
    ax.set_title(f"{t}: silhouette vs. k", fontsize=10)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out = os.path.join(_ensure("diagnostics"), f"{t}_silhouette_vs_k.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    os.makedirs(OUTDIR, exist_ok=True)
    print(f"Reading {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"  {df.shape[0]} subjects x {df.shape[1]} columns\n")
    missing_key = [c for c in ("BDSPPatientID", SLEEP_METRIC_START, SLEEP_METRIC_END)
                   if c not in df.columns]
    if missing_key or df.shape[1] < 100 or df.shape[0] < 100:
        raise SystemExit(
            f"{CSV_PATH} does not look like the expected wide results file "
            f"(shape={df.shape}, missing columns={missing_key}). Aborting.")

    per_type_full_dev = {}
    cleaned_ids = {}

    for t in APNEA_TYPES:
        print("=" * 88)
        print(f"APNEA TYPE: {t}")
        print("=" * 88)

        # 1. summary statistics (raw add-one columns, incl. missing rate)
        cols = add_cols(df, t)
        raw = df[cols].copy()
        raw.columns = [short_name(c) for c in cols]
        summ = summarize(raw)
        sdir = _ensure("summary_stats")
        summ_path = os.path.join(sdir, f"{t}_add_predictor_summary.csv")
        summ.to_csv(summ_path, index=False)
        print(f"\nSummary statistics of the {len(cols)} add-one columns "
              f"(n = {summ.attrs['n_subjects']} subjects):")
        with pd.option_context("display.width", 200,
                               "display.max_columns", 20,
                               "display.float_format", lambda x: f"{x:.3f}"):
            print(summ[["column", "n_present", "n_missing", "missing_rate",
                        "mean", "sd", "min", "median", "max"]].to_string(index=False))
        print(f"  -> written to {summ_path}")

        # 2-5. cleaning
        X, keep_ids, rep = clean_matrix(df, t)
        cleaned_ids[t] = keep_ids
        print(f"\nCleaning:")
        print(f"  raw:                       {rep['n_raw_rows']} x {rep['n_raw_cols']}")
        print(f"  all-missing rows dropped:  {rep['n_allmissing_rows_dropped']} "
              f"-> {rep['n_rows_after_rowdrop']} rows")
        print(f"  all-missing cols dropped:  {rep['cols_dropped']} "
              f"-> {rep['n_cols_after_coldrop']} cols")
        print(f"  residual missing by col (filled with 0): "
              f"{ {k: round(v, 4) for k, v in rep['residual_missing_by_col'].items()} }")
        print(f"  subjects flagged (robust |z| > {OUTLIER_ROBUST_Z}): "
              f"{ {k: round(v, 1) for k, v in rep['flagged_subjects'].items()} }")
        print(f"  outlier subject removed (worst): {rep['outlier_subject']}")
        print(f"  complete dataset:          {rep['n_rows_complete']} x {X.shape[1]}")

        # 6. clustering
        res = cluster(X)
        colors = cluster_colors(res["labels"])
        print(f"\nHierarchical clustering (Ward / Euclidean, robust-scaled):")
        print(f"  silhouette by k: "
              f"{ {k: round(v, 3) for k, v in res['silhouettes'].items()} }")
        print(f"  chosen k* = {res['k_star']}  "
              f"(silhouette = {res['silhouettes'][res['k_star']]:.3f})")
        sizes = pd.Series(res["labels"]).value_counts().sort_index()
        print(f"  cluster sizes: { {int(k): int(v) for k, v in sizes.items()} }")
        print(f"  bootstrap Jaccard stability: "
              f"{ {k: round(v, 3) for k, v in res['stability'].items()} }")
        for c in sorted(np.unique(res["labels"])):
            print(f"    C{c} top-3 drivers: {top_drivers(X, res['labels'], int(c))}")

        print(f"\n  pvclust (R) AU p-values for the k={res['k_star']} split:")
        au_df = run_pvclust_au(X, res["Xs"], res["k_star"], t)
        if au_df is not None:
            for _, row in au_df.iterrows():
                au_str = "NA" if pd.isna(row["au"]) else f"{row['au']:.3f}"
                bp_str = "NA" if pd.isna(row["bp"]) else f"{row['bp']:.3f}"
                print(f"    cluster {int(row['cluster'])}: n={int(row['n'])}, "
                      f"AU={au_str}, BP={bp_str}")
            res["pvclust_au"] = au_df

        # per-apnea full-model deviance explained (cleaned, outlier-free)
        fcol = full_model_dev_col(df, t)
        per_type_full_dev[t] = (
            df.loc[df["BDSPPatientID"].isin(keep_ids), fcol].dropna()
        )

        # cluster assignments
        adir = _ensure("cluster_assignments")
        pd.DataFrame({"BDSPPatientID": X.index, "cluster": res["labels"]}).to_csv(
            os.path.join(adir, f"{t}.csv"), index=False
        )

        # plots 2-6 + diagnostic
        print("\nWriting plots:")
        for p in [
            plot_silhouette(res, t),
            plot2_model_comparison(df, t, keep_ids),
            plot3_dendro_pie(res, X, colors, t),
            plot4_umap(res, colors, t),
            plot5_corr(df, X, t),
        ]:
            print(f"  {p}")
        for p in plot6_cluster_bars(df, X, res, colors, t):
            print(f"  {p}")
        print()

    # plot 1 (cross-apnea)
    print("=" * 88)
    p1 = plot1_model_summary(per_type_full_dev)
    print(f"Cross-apnea summary plot: {p1}")
    print("\nDone.  All outputs under:", OUTDIR)


if __name__ == "__main__":
    main()
