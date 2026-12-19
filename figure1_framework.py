"""
Figure 1. Illustration of the apnea prediction framework -- schematic
overview figure (not a data plot), matching the layout of the reference
template: apnea event train, predictor list, P(OSA event) = f(Predictors)
formula, and a contribution pie chart.

The pie chart's four slices are placeholders ("?%"), same as the reference
template -- the "?" is intentional, illustrating that the fitted model is
what PRODUCES these contribution percentages (Results/Fig. 2a-c give the
actual numbers); this figure is a conceptual framework diagram, not a
data figure, so it doesn't pre-empt the real numbers shown later.

The event train, predictor bullet list, and bottom signal-trace panel are
schematic illustrations of the framework's structure, not derived from
any single subject's real recording -- consistent with the reference
template, which is itself illustrative rather than a data figure.

Run: python3 figure1_framework.py
Writes: figure1_framework.png
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow

# ── Pie chart: illustrative wedges only, real numbers withheld ("?%") ─────
# Wedge sizes are just visually plausible (not computed from data) --
# the point of this figure is the "?", not the proportions.
pie_labels = ["Apnea history", "Limb movements", "Arousal", "Sleep stages"]
pie_values = [41.0, 25.2, 24.4, 9.5]
pie_colors = ["#2b5f78", "#2d6a2d", "#c9762f", "#5aa0c9"]  # apnea, limb, arousal, stage

fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 2.4, 1.3], width_ratios=[1.55, 1])

# ── Top: apnea event train ────────────────────────────────────────────────
ax_train = fig.add_subplot(gs[0, :])
rng = np.random.default_rng(3)
event_times = np.sort(rng.uniform(0.5, 9.5, 8))
ax_train.vlines(event_times, 0, 1, color="#2b3a67", lw=2.2)
ax_train.hlines(0, 0, 10, color="#2b3a67", lw=1.2)
ax_train.text(0, 1.6, "Apnea event train", fontsize=15, fontweight="bold", ha="left")
ax_train.set_xlim(-0.3, 10)
ax_train.set_ylim(-0.3, 2.1)
ax_train.axis("off")

# ── Middle-left: predictor list + arrow + formula ──────────────────────────
ax_pred = fig.add_subplot(gs[1, 0])
ax_pred.axis("off")
ax_pred.text(0, 1.0, "Predictors :", fontsize=14, fontweight="bold", va="top")
predictors = [
    "Apnea history (short & long)",
    "Stages (5 stages)",
    "Sleep depth (CAISR P(N3))",
    "Chin EMG",
    "Heart rate",
    "Heart rate variability",
    "Arousal",
    "Limb movements",
    "SpO2",
    "Time of night",
]
y0 = 0.90
dy = 0.082
for i, p in enumerate(predictors):
    ax_pred.text(0.22, y0 - i * dy, f"•  {p}", fontsize=12.5, va="top")

ax_pred.annotate(
    "", xy=(0.98, 0.46), xytext=(0.80, 0.46),
    xycoords="axes fraction",
    arrowprops=dict(arrowstyle="-|>", lw=3, color="#8a8a8a", mutation_scale=28),
)
ax_pred.text(1.00, 0.50, "Apnea event\noccurrence", fontsize=13, fontweight="bold", va="bottom")
ax_pred.text(0, 0.10, r"$P(\mathrm{OSA\ event\ occurs}) = f(\mathrm{Predictors})$", fontsize=14)
ax_pred.set_xlim(0, 1.5)
ax_pred.set_ylim(0, 1.05)

# ── Middle-right: contribution pie chart (real data) ────────────────────────
ax_pie = fig.add_subplot(gs[1, 1])
wedges, _ = ax_pie.pie(
    pie_values,
    colors=pie_colors,
    startangle=90,
    counterclock=False,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
)
ax_pie.text(0, 0, "Contribution\n%", fontsize=13, fontweight="bold", ha="center", va="center", color="white")
label_pos = [
    (1.35, 0.55, "Sleep stages"),
    (1.55, 0.05, "Apnea history"),
    (1.3, -0.55, "Arousal"),
    (-1.35, -0.35, "Limb\nmovements"),
]
label_colors = [pie_colors[3], pie_colors[0], pie_colors[2], pie_colors[1]]
for (x, y, name), c in zip(label_pos, label_colors):
    ax_pie.text(x, y, f"{name}\n? %", fontsize=11.5, fontweight="bold",
                ha="center", va="center", color=c)
ax_pie.set_xlim(-2.0, 2.0)
ax_pie.set_ylim(-1.4, 1.4)

# ── Bottom: illustrative signal trace ───────────────────────────────────────
ax_sig = fig.add_subplot(gs[2, :])
t = np.linspace(0, 90, 900)
base = 10 + 6 * np.sin(t / 7.0) ** 2 * (0.4 + 0.6 * np.sin(t / 23.0) ** 2)
noise = rng.normal(0, 0.6, len(t))
trace = np.clip(base + noise, 0, None)
onset_idx = np.sort(rng.choice(np.arange(60, 840, 1), size=7, replace=False))
ax_sig.plot(t, trace, color="black", lw=1.5)
ax_sig.scatter(t[onset_idx], trace[onset_idx], color="#b0208a", zorder=5, s=45)
ax_sig.set_xlabel("Time (s)", fontsize=12)
ax_sig.set_xlim(0, 90)
ax_sig.set_ylim(0, 22)
ax_sig.spines[["top", "right"]].set_visible(False)
ax_sig.plot([2, 12], [-2.6, -2.6], color="black", lw=2.5, clip_on=False)
ax_sig.text(7, -3.6, "10 sec", ha="center", fontsize=10)

fig.suptitle("Figure 1. Illustration of the apnea prediction framework", fontsize=15, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("figure1_framework.png", dpi=200, bbox_inches="tight")
print("Saved figure1_framework.png")
