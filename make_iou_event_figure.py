"""Event-prediction IoU figure (cross-validated actual vs predicted 1-s event trace).

Reads iou_new_subjects.csv (from analysis_iou_new.py --cv); writes
figures_deviance/fig_iou_event_prediction.{png,pdf}.
  a. Occupancy IoU per outcome: model vs block-permutation chance
  b. Onset IoU per outcome: model vs chance
  c. % of subjects whose IoU exceeds chance (z > 1.96), occupancy vs onset
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "figures_deviance")

OUTCOMES = [
    ("apnea_hypopnea", "Apnea/\nhypopnea"),
    ("apnea", "Apnea"),
    ("hypopnea", "Hypopnea"),
    ("obstructive_apnea", "Obstructive\napnea"),
    ("central_apnea", "Central\napnea"),
]
MODEL = "#2a78d6"      # categorical slot 1
ONSET = "#eb6834"      # categorical slot 2
CHANCE = "#9a9893"     # neutral gray: chance is a reference, not a series
INK = "#52514e"


def box(ax, data, pos, color):
    bp = ax.boxplot(data, positions=pos, widths=0.32, showfliers=False, patch_artist=True,
                    whis=(5, 95), medianprops=dict(color="white", lw=1.6),
                    whiskerprops=dict(color=color, lw=1.2), capprops=dict(color=color, lw=1.2))
    for b in bp["boxes"]:
        b.set(facecolor=color, edgecolor=color)


def iou_panel(ax, d, edef, letter, title):
    x = np.arange(len(OUTCOMES))
    sub = d[d.event_def == edef]
    model = [sub.loc[sub.target == t, "iou"].dropna() for t, _ in OUTCOMES]
    chance = [sub.loc[sub.target == t, "null_iou_mean"].dropna() for t, _ in OUTCOMES]
    box(ax, model, x - 0.18, MODEL)
    box(ax, chance, x + 0.18, CHANCE)
    for xi, m in zip(x, model):
        ax.text(xi - 0.18, np.percentile(m, 95), f"{m.median():.3f}", ha="center", va="bottom",
                fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in OUTCOMES], fontsize=9)
    ax.set_ylabel("Per-subject IoU", fontsize=9.5)
    ax.set_title(f"{letter}. {title}", loc="left", fontsize=11.5, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=MODEL), plt.Rectangle((0, 0), 1, 1, color=CHANCE)],
              labels=["Model (cross-validated)", "Chance (block permutation)"], frameon=False,
              fontsize=8.5, loc="upper right")


def main():
    d = pd.read_csv(os.path.join(HERE, "iou_new_subjects.csv"))
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    iou_panel(axes[0], d, "occupancy", "a", "Event occupancy (any 1-s bin inside an event)")
    iou_panel(axes[1], d, "onset", "b", "Event onset (1-s bin containing the onset)")

    ax = axes[2]
    x = np.arange(len(OUTCOMES))
    for off, edef, color, lab in [(-0.19, "occupancy", MODEL, "Occupancy"), (0.19, "onset", ONSET, "Onset")]:
        pct = [(d[(d.event_def == edef) & (d.target == t)].iou_z > 1.96).mean() * 100 for t, _ in OUTCOMES]
        bars = ax.bar(x + off, pct, width=0.36, color=color, label=lab, zorder=2)
        for b, p in zip(bars, pct):
            ax.text(b.get_x() + b.get_width() / 2, p + 1.2, f"{p:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in OUTCOMES], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Subjects above chance (%, z > 1.96)", fontsize=9.5)
    ax.set_title("c. Subjects predicted better than chance", loc="left", fontsize=11.5, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", zorder=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout(w_pad=2.5)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_iou_event_prediction.{ext}"), dpi=300, bbox_inches="tight")
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
