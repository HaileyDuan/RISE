"""
make_figure1_framework.py
Figure 1: schematic of the RISE framework (illustrative, simulated signals).
Left: example 10-min segment (sleep stage, body position, SpO2, heart rate,
scored events, causal exponential-decay history, model event rate).
Right: predictor groups -> per-subject Poisson GLM -> outputs.
Usage: .venv/bin/python make_figure1_framework.py
Writes figures_deviance/fig1_framework.{png,pdf}
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, MUTED, GRID = "#2f2e2c", "#6b6a66", "#d9d7d2"
EVT, ARO, LAM, SHORT, LONG = "#c8551c", "#7a5bb0", "#2a68c2", "#c8551c", "#e9a27a"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "text.color": INK,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
rng = np.random.default_rng(7)

# ---------------- simulated 10-min segment (1-s resolution) ----------------
t = np.arange(0, 600)
stage = np.select([t < 40, t < 80, t < 300, t < 420, t < 500], [0, 1, 2, 3, 2], 4)  # 0 W,1 N1,2 N2,3 N3,4 R
supine = ((t >= 150) & (t < 470)).astype(int)
onsets = np.array([95, 128, 166, 199, 236, 270, 352, 437, 466, 497, 522, 548, 573])
arousals = onsets + 18 + rng.integers(0, 5, len(onsets))
arousals = arousals[arousals < 600]

def decay(ev, half):
    h = np.zeros_like(t, dtype=float); k = np.log(2) / half
    for e in ev:
        m = t > e; h[m] += np.exp(-k * (t[m] - e))
    return h
h_short, h_long = decay(onsets, 60), decay(onsets, 180)
h_ar = decay(arousals, 15)
spo2 = 96.0 + 0.3 * rng.standard_normal(len(t))
hr = 62.0 + 0.8 * rng.standard_normal(len(t))
for e in onsets:
    spo2 -= 3.5 * np.exp(-0.5 * ((t - e - 22) / 6.0) ** 2)
for a in arousals:
    hr += 11 * np.exp(-0.5 * ((t - a - 4) / 4.0) ** 2)
lin = -4.0 + 0.6 * (stage == 2) + 1.0 * (stage == 4) - 0.8 * (stage == 3) - 2.5 * (stage == 0) \
      + 0.5 * supine + 0.9 * h_short + 0.4 * h_long + 0.3 * h_ar
lam = np.exp(lin)

# ---------------- layout ----------------
fig = plt.figure(figsize=(11.5, 5.6))
gs = fig.add_gridspec(7, 2, width_ratios=[1.15, 1], height_ratios=[1, .7, .9, .9, .75, 1, 1],
                      left=0.115, right=0.985, top=0.93, bottom=0.08, wspace=0.12, hspace=0.35)
axs = [fig.add_subplot(gs[i, 0]) for i in range(7)]
for a in axs[1:]:
    a.sharex(axs[0])

def style(a, label, last=False):
    a.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8.5, labelpad=6)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.tick_params(length=2, labelsize=7)
    if not last: a.tick_params(labelbottom=False)
    a.set_xlim(0, 600)

a = axs[0]; a.step(t, -stage, where="post", color=INK, lw=1.3)
a.set_yticks([0, -1, -2, -3, -4], ["W", "N1", "N2", "N3", "R"]); style(a, "Sleep stage")
a = axs[1]; a.step(t, supine, where="post", color=INK, lw=1.3)
a.set_yticks([0, 1], ["Other", "Supine"]); a.set_ylim(-.3, 1.3); style(a, "Body position")
a = axs[2]; a.plot(t, spo2, color=INK, lw=0.9); a.set_yticks([92, 96]); style(a, "SpO₂ (%)")
a = axs[3]; a.plot(t, hr, color=INK, lw=0.9); a.set_yticks([60, 75]); style(a, "Heart rate\n(bpm)")
a = axs[4]
a.vlines(onsets, 0.55, 1.0, color=EVT, lw=1.6); a.vlines(arousals, 0.0, 0.45, color=ARO, lw=1.6)
a.set_yticks([0.775, 0.225], ["Hypopnea", "Arousal"]); a.set_ylim(-.1, 1.1)
for lbl in a.get_yticklabels():
    lbl.set_color(INK)
style(a, "Scored\nevents")
a = axs[5]
a.plot(t, h_short, color=SHORT, lw=1.3, label="short window")
a.plot(t, h_long, color=LONG, lw=1.3, label="long window")
a.set_yticks([]); style(a, "Hypopnea\nhistory")
a.legend(loc="upper left", frameon=False, fontsize=7, ncol=2, handlelength=1.5, borderaxespad=0)
a = axs[6]
a.fill_between(t, 0, lam, color=LAM, alpha=.18, lw=0); a.plot(t, lam, color=LAM, lw=1.3)
a.vlines(onsets, 0, lam.max() * 0.12, color=EVT, lw=1.2)
a.set_yticks([]); style(a, "Model event\nrate λ(t)", last=True)
a.set_xticks(np.arange(0, 601, 120), [str(x // 60) for x in np.arange(0, 601, 120)])
a.set_xlabel("Time (min)", fontsize=8)
fig.text(0.115, 0.965, "A   Example 10-min segment (simulated)", fontweight="bold", fontsize=10)

# ---------------- right: predictors -> GLM -> outputs ----------------
R = fig.add_subplot(gs[:, 1]); R.set_xlim(0, 1); R.set_ylim(-0.03, 1.03); R.axis("off")
fig.text(0.545, 0.965, "B   Model and analyses", fontweight="bold", fontsize=10)

def box(y0, h, title, lines, fc):
    R.add_patch(FancyBboxPatch((0.02, y0), 0.96, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                               fc=fc, ec=MUTED, lw=0.8))
    R.text(0.05, y0 + h - 0.03, title, fontweight="bold", fontsize=9.3, va="top")
    y = y0 + h - 0.085
    for head, body in lines:
        if head:
            R.text(0.05, y, head, fontweight="bold", fontsize=8.2, va="top", color=MUTED)
            R.text(0.275, y, body, fontsize=8.2, va="top", wrap=True)
        else:
            R.text(0.05, y, body, fontsize=8.2, va="top")
        y -= 0.045 * (body.count("\n") + 1) + 0.015

def arrow(y1, y2):
    R.add_patch(FancyArrowPatch((0.5, y1), (0.5, y2), arrowstyle="-|>", mutation_scale=13, color=INK, lw=1.3))

box(0.62, 0.38, "Predictors (computed causally, per 0.1-s bin)", [
    ("Context", "Sleep stage · body position · time of night\n· REM × supine"),
    ("Physiology", "SO power · heart rate · HRV (SDNN) · SpO₂"),
    ("Event history", "Obstructive apnea · central apnea · hypopnea\n· arousal · spindle · limb movement\n(exponential decay, short and long window)"),
], "#f4f3f0")
arrow(0.615, 0.555)
box(0.37, 0.18, "Poisson GLM, fit per subject (ridge penalty)", [
    (None, "log λ(t) = β₀ + Σₖ βₖ xₖ(t)"),
    (None, "P(event onset in bin) ≈ λ(t) · Δt"),
], "#e8eef8")
arrow(0.365, 0.305)
box(0.0, 0.30, "Analyses", [
    ("1", "Deviance explained: full model, add-one,\ndrop-one (Table 2; Figs. 2, 3, S3)"),
    ("2", "Held-out event prediction: IoU vs chance (Table 3)"),
    ("3", "Phenotypes: PCA octants vs CVD (Table 4)"),
], "#f4f3f0")

out = "figures_deviance/fig1_framework"
fig.savefig(out + ".png", dpi=300, facecolor="white"); fig.savefig(out + ".pdf", facecolor="white")
print("wrote", out)
