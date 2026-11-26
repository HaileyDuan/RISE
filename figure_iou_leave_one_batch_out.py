"""
Leave-one-batch-out cross-validation figure: intersection-over-union (IoU)
of the top-5 predictor set (by median add-one deviance explained) between
each held-out batch and the pooled remaining seven, for all eight batches.
Same house style (horizontal bars) as Figures 2a-2c.

Run: python3 figure_iou_leave_one_batch_out.py
Writes: figure_iou_leave_one_batch_out.png
"""
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("iou_leave_one_batch_out.csv")
df["batch_label"] = df["held_out_batch"].str.replace("batch", "Batch ")
df = df.sort_values("held_out_batch", ascending=False)

shared_top5 = df["held_out_top_5"].iloc[0]

fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.barh(df["batch_label"], df["iou"], color="#3f6fb4", height=0.6)
for bar, val in zip(bars, df["iou"]):
    ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
            va="center", fontsize=10)

ax.set_xlim(0, 1.15)
ax.set_xlabel("IoU (held-out batch's top-5 vs. pooled remaining seven)")
ax.set_title("Leave-one-batch-out stability of top-5 predictor set", fontsize=13, fontweight="bold", pad=12)
ax.spines[["top", "right"]].set_visible(False)
ax.axvline(1.0, color="#999999", lw=1, linestyle="--", zorder=0)

fig.text(
    0.5, -0.02,
    f"Shared top-5 set (identical for every held-out batch):\n{shared_top5}",
    ha="center", fontsize=9.5, style="italic", wrap=True,
)

plt.tight_layout()
plt.savefig("figure_iou_leave_one_batch_out.png", dpi=200, bbox_inches="tight")
print("Saved figure_iou_leave_one_batch_out.png")
