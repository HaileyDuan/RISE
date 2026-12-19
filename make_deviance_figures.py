"""Deviance-explained bar figures (model-level cumulative build, add-one, drop-one).

One panel per outcome (a-e). Bars = cohort median, whiskers = IQR (25th-75th pct).
Reads datarunningforproject/deviance_results_n3072.csv; writes figures_deviance/.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "datarunningforproject", "deviance_results_n3072.csv")
OUT_DIR = os.path.join(HERE, "figures_deviance")

# The paper reports three outcomes only, in the order of Table 2 and the Figure 3/S3
# captions (hypopnea top, obstructive apnea middle, central apnea bottom).
OUTCOMES = [
    ("hypopnea", "Hypopnea"),
    ("obstructive_apnea", "Obstructive apnea"),
    ("central_apnea", "Central apnea"),
]
PANEL_LETTERS = "abc"

# Cumulative build: (column model spec, bar label)
# No PLM step: limb movement was never a predictor (history_plm in the column names adds nothing).
STEPS = [
    ("stage_5", "Baseline model: Sleep stages only"),
    ("stage_5+body_position", "+ Body position"),
    ("stage_5+body_position+time", "+ Time of night"),
    ("stage_5+body_position+time+sleep_depth", "+ Sleep depth (CAISR P(N3))"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv", "+ Heart rate & HRV"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2", "+ SpO2"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea", "+ Apnea history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal",
     "+ Arousal history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal"
     "+history_plm+history_spindle", "Full model: + spindle history"),
]
FULL_SPEC = STEPS[-1][0]

# Individual predictor terms (PLM terms omitted: not estimable, all NaN)
TERMS = [
    ("N1", "N1 stage"),
    ("N2", "N2 stage"),
    ("N3", "N3 stage"),
    ("R", "REM stage"),
    ("Supine", "Supine position"),
    ("RxSupine", "REM × supine"),
    ("TimeOfDayRadian", "Time of night"),
    ("SleepDepth", "Sleep depth (CAISR P(N3))"),
    ("HeartRate", "Heart rate"),
    ("HRV_SDNN", "HRV (SDNN)"),
    ("SpO2", "SpO2"),
    ("Hist_obstructive_apnea_short", "Obst. apnea hist. (short)"),
    ("Hist_obstructive_apnea_long", "Obst. apnea hist. (long)"),
    ("Hist_central_apnea_short", "Central apnea hist. (short)"),
    ("Hist_central_apnea_long", "Central apnea hist. (long)"),
    ("Hist_hypopnea_short", "Hypopnea hist. (short)"),
    ("Hist_hypopnea_long", "Hypopnea hist. (long)"),
    ("Hist_arousal_short", "Arousal hist. (short)"),
    ("Hist_arousal_long", "Arousal hist. (long)"),
    ("Hist_spindle_short", "Spindle hist. (short)"),
    ("Hist_spindle_long", "Spindle hist. (long)"),
]

BAR_COLOR = "#4a7fd4"
FULL_COLOR = BAR_COLOR  # same color as the other bars, as in the paper


def col(outcome, spec, suffix):
    # Baseline (sleep stage only) has no body position, so no RxSupine interaction
    tag = "" if spec == "stage_5" else "(RxSupine)"
    return f"{outcome}|{spec}{tag}_{suffix}"


def summarize(series):
    s = series.dropna()
    return s.median(), s.quantile(0.25), s.quantile(0.75), len(s)


def draw_panel(ax, labels, stats, highlight_last, letter, title, xlabel):
    med = np.array([m for m, _, _, _ in stats])
    q1 = np.array([a for _, a, _, _ in stats])
    q3 = np.array([b for _, _, b, _ in stats])
    y = np.arange(len(labels))[::-1]
    colors = [BAR_COLOR] * len(labels)
    if highlight_last:
        colors[-1] = FULL_COLOR
    ax.barh(y, med, color=colors, height=0.7, zorder=2)
    ax.errorbar(med, y, xerr=[med - q1, q3 - med], fmt="none", ecolor="#333333",
                elinewidth=0.9, capsize=4, zorder=3)
    xmax = np.nanmax(q3)
    for yi, m, hi in zip(y, med, q3):
        ax.text(hi + xmax * 0.015, yi, f"{m:.1f}%", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    if highlight_last:
        pass  # full-model label kept in regular weight, as in the paper
    xmin = min(0, np.nanmin(q1) * 1.1)
    ax.set_xlim(xmin, xmax * 1.18)
    ax.axvline(0, color="#999999", lw=0.8, zorder=1)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e5e5", zorder=0)
    ax.set_title(f"{letter}. {title}", loc="left", fontsize=12, fontweight="bold")


def make_figure(df, kind, path_stem):
    ncols = 1
    nrows = len(OUTCOMES)
    height = 3.8 if kind == "model" else 6.8
    fig, axes = plt.subplots(nrows, ncols, figsize=(8, height * nrows), squeeze=False)
    for i, (outcome, name) in enumerate(OUTCOMES):
        ax = axes.flat[i]
        # every panel uses only subjects with a full-model fit, so all steps share one
        # subject set (matches Table 2 and the captions' n)
        df_all = df
        df = df_all[df_all[col(outcome, FULL_SPEC, "model_dev_exp")].notna()]
        if kind == "model":
            labels = [lab for _, lab in STEPS]
            stats = [summarize(df[col(outcome, spec, "model_dev_exp")]) for spec, _ in STEPS]
            xlabel = "Deviance explained (%), median [IQR]"
            highlight = True
        else:
            raw = [(lab, summarize(df[col(outcome, FULL_SPEC, f"{t}_{kind}")])) for t, lab in TERMS]
            raw = [r for r in raw if r[1][3] > 0]
            raw.sort(key=lambda r: r[1][0], reverse=True)
            labels = [lab for lab, _ in raw]
            stats = [s for _, s in raw]
            word = "Add-one" if kind == "add" else "Drop-one"
            xlabel = f"{word} share of full-model deviance explained (%), median [IQR]"
            highlight = False
        draw_panel(ax, labels, stats, highlight, PANEL_LETTERS[i], name, xlabel)
        df = df_all
    for ax in list(axes.flat)[len(OUTCOMES):]:
        ax.axis("off")
    fig.tight_layout(h_pad=2.5, w_pad=3)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    make_figure(df, "model", os.path.join(OUT_DIR, "fig2_model_level_cumulative"))
    make_figure(df, "add", os.path.join(OUT_DIR, "fig3_add_one"))
    make_figure(df, "drop", os.path.join(OUT_DIR, "figS3_drop_one"))
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
