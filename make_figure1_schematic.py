"""
make_figure1_schematic.py
Figure 1 in the layout of the original concept slide: event train, predictor list,
arrow to event onset, contribution pie, and an illustrative event-probability trace.
Pie = median cumulative deviance-explained increments for obstructive apnea (Fig. 2 order),
as a share of the full model (median 30.4%), from deviance_results_n3072.csv:
  stage+position+time+sleep depth (CAISR P(N3)) 7.48, HR+HRV 6.43, SpO2 1.69, apnea hist 11.21,
  arousal hist 3.11, spindle hist 0.51  (sum 30.43)
(Limb-movement history was not a predictor: Hist_plm_* are empty for every subject,
 so the history_plm step adds 0 and the 0.51 increment is spindle history alone.)
Usage: .venv/bin/python make_figure1_schematic.py
Writes figures_deviance/fig1_schematic.{png,pdf}
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow

INK = "#1f1f1f"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

fig = plt.figure(figsize=(11, 7.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 11); ax.set_ylim(0, 7.4); ax.axis("off")

# ---- event train (top) ----
ev = np.array([0.95, 1.75, 2.35, 2.95, 4.0, 4.9, 5.4, 5.85])   # same times as bottom trace (x units)
ax.text(0.05, 7.2, "Respiratory event train", fontsize=15, va="center", color=INK)
x0, x1 = 0.25, 6.0
ax.plot([x0, x1], [6.75, 6.75], color="#555", lw=1)
ax.vlines(ev, 6.75, 6.98, color="#2b3a9e", lw=2)

# ---- predictor list ----
preds = ["Sleep stage (5 stages)", "Body position (supine)", "Time of night",
         "Sleep depth (CAISR P(N3))", "Heart rate", "Heart rate variability", "SpO$_2$",
         "Apnea history (obstructive, central,\nhypopnea; short & long)",
         "Arousal history (short & long)", "Spindle history (short & long)", "REM × supine"]
ax.text(0.05, 4.65, "Predictors:", fontsize=15, va="center", color=INK)
y = 6.5
for p in preds:
    ax.text(1.45, y, "•", fontsize=14, va="top", color=INK)
    ax.text(1.65, y, p, fontsize=12.5, va="top", color=INK, linespacing=1.05)
    y -= 0.25 * (p.count("\n") + 1) + 0.07

# ---- arrow + outcome ----
ax.add_patch(FancyArrow(4.55, 4.65, 0.55, 0, width=0.32, head_width=0.62, head_length=0.3,
                        length_includes_head=True, color="#a8a8a8", lw=0))
ax.text(5.55, 4.65, "Respiratory\nevent onset", fontsize=15, va="center", color=INK, linespacing=1.1)

# ---- contribution pie (obstructive apnea, real values) ----
labels = ["Sleep stage, position, time\n& sleep depth (CAISR P(N3))", "Heart rate & HRV", "SpO$_2$",
          "Apnea history", "Arousal history", "Spindle history"]
vals = np.array([7.48, 6.43, 1.69, 11.21, 3.11, 0.51])
cols = ["#5b9bd5", "#c0504d", "#8064a2", "#3b5f7f", "#d4824a", "#4a7a3a"]
pax = fig.add_axes([0.66, 0.42, 0.30, 0.36])
w, _ = pax.pie(vals, colors=cols, startangle=90, counterclock=False,
               wedgeprops=dict(edgecolor="white", linewidth=1.5))
pct = 100 * vals / vals.sum()
pax.set_aspect("equal")
fig.text(0.81, 0.83, "Contribution to deviance explained\n(obstructive apnea)", ha="center",
         fontsize=13, color=INK, linespacing=1.1)
ly = 0.37
for lab, p, c in zip(labels, pct, cols):
    lab1 = lab.replace("limb- ", "limb-")  # keep "\n": the sleep-depth label needs two lines
    nlines = lab1.count("\n") + 1
    ly -= 0.0105 * (nlines - 1)  # centre a two-line entry on its swatch
    fig.patches.append(plt.Rectangle((0.665, ly - 0.008), 0.016, 0.022, transform=fig.transFigure, color=c))
    fig.text(0.69, ly, f"{lab1}", fontsize=11.5, va="center", color=INK, linespacing=1.1)
    fig.text(0.975, ly, f"{p:.0f}%", fontsize=11.5, va="center", ha="right", color=INK, fontweight="bold")
    ly -= 0.04 + 0.0105 * (nlines - 1)

# ---- P(event) = f(predictors) + illustrative probability trace ----
ax.text(0.05, 1.95, r"P(event onset) = $f$(predictors)", fontsize=15, va="center", color=INK)
tax = fig.add_axes([0.03, 0.035, 0.53, 0.19])
rng = np.random.default_rng(3)
xs = np.linspace(x0, x1, 2000)
p = np.zeros_like(xs); last = x0
for e in list(ev) + [x1 + 0.4]:
    m = (xs >= last) & (xs < e)
    s = (xs[m] - last) / (e - last)
    p[m] = 2 + 20 * s ** 2.2 + 2.5 * np.sin(18 * xs[m]) * s
    last = e
p = np.clip(p + 0.4 * rng.standard_normal(len(xs)), 0, None)
tax.plot(xs, p, color=INK, lw=1.3)
pk = np.interp(ev - 0.005, xs, p)
tax.plot(ev - 0.005, pk, "o", ms=7, mfc="#b0399a", mec="#6a1f5c")
tax.set_xlim(x0 - 0.1, x1 + 0.05); tax.set_ylim(-0.5, 27)
for s in ("top", "right", "bottom"): tax.spines[s].set_visible(False)
tax.set_xticks([]); tax.set_yticks([]); tax.set_ylabel("Probability", fontsize=11, family="sans-serif")
tax.text(x1, -1.5, "Time", ha="right", va="top", fontsize=11, family="sans-serif")

out = "figures_deviance/fig1_schematic"
fig.savefig(out + ".png", dpi=300, facecolor="white"); fig.savefig(out + ".pdf", facecolor="white")
print("wrote", out, "pie %:", np.round(pct, 1))
