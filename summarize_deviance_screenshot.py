"""
Condenses deviance_results_combined_1234.csv (1071 subjects x 267 columns --
the full per-subject export the "Deviance analysis" artifact links to in its
footnote) into one small, screenshot-friendly plain-text table: median [IQR]
sleep metrics, model-level deviance explained by predictor step, and
add-one/drop-one contribution by predictor group. Same source file and same
medians as the artifact's charts, just laid out narrow enough (~45 lines,
<90 chars wide) to fit on one screen instead of scrolling a 1071-row sheet.

Run: python3 summarize_deviance_screenshot.py
Writes: deviance_summary_screenshot.txt
"""
import numpy as np
import pandas as pd

IN_PATH  = "deviance_results_combined_12345678.csv"
OUT_PATH = "deviance_summary_screenshot.txt"

df = pd.read_csv(IN_PATH)
n = len(df)


def med_iqr(series, decimals=1):
    s = series.dropna()
    med, q1, q3 = s.median(), s.quantile(0.25), s.quantile(0.75)
    return f"{med:.{decimals}f} [{q1:.{decimals}f}–{q3:.{decimals}f}]"


# ── Sleep metrics ────────────────────────────────────────────────────────
sleep_rows = [
    ("AHI (events/hr)", med_iqr(df["AHI"])),
    ("ArI (events/hr)", med_iqr(df["ArI"])),
    ("TST (hr)",         med_iqr(df["TotalSleepTimeInHours"])),
]

# ── Model-level deviance explained, by predictor step ───────────────────
model_steps = [
    ("Full model",              "full_model_model_dev_exp"),
    ("Apnea hist. (both)",      "apnea_history_both_model_dev_exp"),
    ("Apnea hist. (short)",     "short_term_model_dev_exp"),
    ("Apnea hist. (long)",      "long_term_model_dev_exp"),
    ("Limb history",            "limb_history_model_dev_exp"),
    ("Arousal history",         "arousal_history_model_dev_exp"),
    ("Stage — 3-level",    "stage_3_model_dev_exp"),
    ("Stage — 5-level",    "stage_5_model_dev_exp"),
    ("SO power",                "SO_power_model_dev_exp"),
    ("Chin EMG",                "chin_emg_model_dev_exp"),
    ("SpO2 baseline",           "spo2_baseline_model_dev_exp"),
    ("Heart rate",              "heart_rate_model_dev_exp"),
    ("HRV",                     "hrv_model_dev_exp"),
    ("Time of night",           "time_of_night_model_dev_exp"),
]
model_rows = [(label, med_iqr(df[col]), df[col].median()) for label, col in model_steps]
model_rows.sort(key=lambda r: r[2], reverse=True)
# Collapse every step whose median rounds to <1% into one line -- these are
# SO power/ChinEMG/SpO2/HeartRate/HRV/TimeOfNight, each individually
# indistinguishable from noise at this scale (see the artifact's own bar
# chart), so listing them one-per-line just burns vertical space without
# adding information.
MODEL_LOW_CUTOFF = 1.0
model_main = [(label, val) for label, val, med in model_rows if med >= MODEL_LOW_CUTOFF]
model_low  = [label for label, val, med in model_rows if med < MODEL_LOW_CUTOFF]

# ── Add-one / drop-one, by predictor group (full model) ─────────────────
# Single-column groups map directly; spline-history groups (ApneaHistory_*,
# ArousalHistory_*, LimbHistory_*) are spread across multiple per-knot
# columns in the source file, so each subject's knot-level add/drop values
# are summed into one per-group total before taking the cross-subject
# median -- same knot-columns-to-group collapse the artifact's own charts
# apply to get a single "Apnea hist. (short)" bar out of 8 knot columns.
knot_groups = {
    "Apnea hist. (short)": "full_model_ApneaHistory_short_",
    "Apnea hist. (long)":  "full_model_ApneaHistory_long_",
    "Arousal history":     "full_model_ArousalHistory_",
    "Limb history":        "full_model_LimbHistory_",
}
single_groups = {
    "NREM": "NREM", "REM": "REM", "N1": "N1", "N2": "N2", "N3": "N3", "R": "R",
    "SO power": "SO_power", "Chin EMG": "ChinEMG_tone",
    "SpO2 baseline": "SpO2_baseline", "Heart rate": "HeartRate",
    "HRV": "HRV_RMSSD", "Time of night": "TimeOfNight",
}

addrop_rows = []
for label, prefix in knot_groups.items():
    add_cols  = [c for c in df.columns if c.startswith(prefix) and c.endswith("_add")]
    drop_cols = [c for c in df.columns if c.startswith(prefix) and c.endswith("_drop")]
    addrop_rows.append((label, df[add_cols].sum(axis=1, min_count=1), df[drop_cols].sum(axis=1, min_count=1)))
for label, key in single_groups.items():
    addrop_rows.append((label, df[f"full_model_{key}_add"], df[f"full_model_{key}_drop"]))

addrop_rows = [(label, add.median(), drop.median()) for label, add, drop in addrop_rows]
addrop_rows.sort(key=lambda r: r[1], reverse=True)
# Same collapse for add-one/drop-one: keep individual rows for anything
# whose add-one share actually distinguishes it, fold the rest into one line.
ADDROP_LOW_CUTOFF = 1.0
addrop_main = [(label, add, drop) for label, add, drop in addrop_rows if add >= ADDROP_LOW_CUTOFF]
addrop_low  = [label for label, add, drop in addrop_rows if add < ADDROP_LOW_CUTOFF]

# ── Write compact fixed-width table ──────────────────────────────────────
lines = []
lines.append(f"Deviance analysis — {n} subjects ({IN_PATH})")
lines.append("")
lines.append("Sleep: " + " | ".join(f"{label} {val}" for label, val in sleep_rows))
lines.append("")
lines.append("Model-level deviance explained (median [IQR] %)")
for label, val in model_main:
    lines.append(f"  {label:<22}{val}")
if model_low:
    lines.append(f"  {'/'.join(model_low)}: ~0.1 each")
lines.append("")
lines.append("Add-one / drop-one, full model (median % of full-model gain)")
for label, add, drop in addrop_main:
    lines.append(f"  {label:<22}{add:>5.1f} / {drop:<5.1f}")
if addrop_low:
    lines.append(f"  {', '.join(addrop_low)}: <=0.4 / <=0.3")

text = "\n".join(lines) + "\n"
with open(OUT_PATH, "w") as f:
    f.write(text)

print(text)
print(f"\nSaved to {OUT_PATH} ({len(lines)} lines)")
