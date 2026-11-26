"""
Rebuilds the "Deviance analysis" artifact's HTML with batch10 (on top of
batch9 and batch11) folded in, same shape as rebuild_artifact_batch9_11.py
but starting from deviance_results_combined_123456789_10_11.csv (batch1-8
combined + batch9 + batch10 + batch11) -- all 11 batches, every one now
complete. Individual batch1-8 files still don't exist on disk, so the
footnote reports "batch1-8" as one group rather than per-individual-batch
counts; batch9, batch10, and batch11 each have their own surviving results
file, so those get their own breakdown entries.

Usage: python3 rebuild_artifact_all.py [out.html]
"""
import json
import os
import re
import sys

import pandas as pd

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
TEMPLATE_PATH = os.path.join(PROJECT_DIR, "artifact_template.html")
DEMO_BATCH_COUNT = 273  # batch3's subject count -- only batch with demo (sex/age) data merged in

out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT_DIR, "artifact_rebuilt_all.html")

combined_path = os.path.join(PROJECT_DIR, "deviance_results_combined_123456789_10_11.csv")

# Per-batch subject counts, straight from each batch's own results file
# (batch1's file is the unsuffixed deviance_results.csv). The combined file is
# a plain concat of these, so their sum must equal its row count.
_BATCH_FILES = {
    "batch1": "deviance_results.csv", "batch2": "deviance_results_batch2.csv",
    "batch3": "deviance_results_batch3.csv", "batch4": "deviance_results_batch4.csv",
    "batch5": "deviance_results_batch5.csv", "batch6": "deviance_results_batch6.csv",
    "batch7": "deviance_results_batch7.csv", "batch8": "deviance_results_batch8.csv",
    "batch9": "deviance_results_batch9.csv", "batch10": "deviance_results_batch10.csv",
    "batch11": "deviance_results_batch11.csv",
}
batch_n = {b: len(pd.read_csv(os.path.join(PROJECT_DIR, f))) for b, f in _BATCH_FILES.items()}

df = pd.read_csv(combined_path)
n = len(df)
assert n == sum(batch_n.values()), (
    f"combined file has {n} rows, expected {sum(batch_n.values())} "
    f"({batch_n})")


def short_id(subject):
    """Last 6 digits of the subject's numeric ID -- matches the artifact's
    "Subject IDs shortened to their last 6 digits" footnote.
    """
    digits = re.sub(r"\D", "", subject)
    return digits[-6:] if len(digits) >= 6 else digits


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
chartBMedian = [{"group": label, "value": round(df[col].median(), 1)} for label, col in model_steps]
chartBMedian.sort(key=lambda r: r["value"], reverse=True)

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
chartC = []
for label, prefix in knot_groups.items():
    add_cols  = [c for c in df.columns if c.startswith(prefix) and c.endswith("_add")]
    drop_cols = [c for c in df.columns if c.startswith(prefix) and c.endswith("_drop")]
    chartC.append({"group": label,
                    "add": round(df[add_cols].sum(axis=1, min_count=1).median(), 1),
                    "drop": round(df[drop_cols].sum(axis=1, min_count=1).median(), 1)})
for label, key in single_groups.items():
    chartC.append({"group": label,
                    "add": round(df[f"full_model_{key}_add"].median(), 1),
                    "drop": round(df[f"full_model_{key}_drop"].median(), 1)})

metrics = [
    {"subject": short_id(row["subject"]), "AHI": round(row["AHI"], 1),
     "ArI": round(row["ArI"], 1), "TST": round(row["TotalSleepTimeInHours"], 1)}
    for _, row in df.iterrows()
]

# ── One-page summary (mirrors summarize_deviance_screenshot.py) ────────────
def med_iqr(series, decimals=1):
    s = series.dropna()
    med, q1, q3 = s.median(), s.quantile(0.25), s.quantile(0.75)
    return f"{med:.{decimals}f} [{q1:.{decimals}f}–{q3:.{decimals}f}]"


LOW_CUTOFF = 1.0
summary_lines = [f"Deviance analysis — {n} subjects ({os.path.basename(combined_path)})", ""]

sleep_parts = [
    f"AHI (events/hr) {med_iqr(df['AHI'])}",
    f"ArI (events/hr) {med_iqr(df['ArI'])}",
    f"TST (hr) {med_iqr(df['TotalSleepTimeInHours'])}",
]
summary_lines.append("Sleep: " + " | ".join(sleep_parts))
summary_lines.append("")

summary_lines.append("Model-level deviance explained (median [IQR] %)")
model_main = [r for r in chartBMedian if r["value"] >= LOW_CUTOFF]
model_low  = [r["group"] for r in chartBMedian if r["value"] < LOW_CUTOFF]
model_iqr_by_col = {label: med_iqr(df[col]) for label, col in model_steps}
for row in model_main:
    summary_lines.append(f"  {row['group']:<22}{model_iqr_by_col[row['group']]}")
if model_low:
    summary_lines.append(f"  {'/'.join(model_low)}: ~0.1 each")
summary_lines.append("")

summary_lines.append("Add-one / drop-one, full model (median % of full-model gain)")
addrop_sorted = sorted(chartC, key=lambda r: -r["add"])
addrop_main = [r for r in addrop_sorted if r["add"] >= LOW_CUTOFF]
addrop_low  = [r["group"] for r in addrop_sorted if r["add"] < LOW_CUTOFF]
for row in addrop_main:
    summary_lines.append(f"  {row['group']:<22}{row['add']:>5.1f} / {row['drop']:<5.1f}")
if addrop_low:
    summary_lines.append(f"  {', '.join(addrop_low)}: <=0.4 / <=0.3")

one_page_summary = "\n".join(summary_lines)

# ── Full per-subject export (backs the "Export table" button) ──────────────
export_cols = [c for c in df.columns if c.endswith("_model_dev_exp") or c.endswith("_add") or c.endswith("_drop")]

demo_path = os.path.join(PROJECT_DIR, "deviance_results_batch3_with_demo.csv")
demo_df = pd.read_csv(demo_path)[["subject", "sex", "age", "age_grp"]]
df_demo = df.merge(demo_df, on="subject", how="left")


def clean(v):
    return None if pd.isna(v) else (round(float(v), 2) if isinstance(v, float) else v)


export_matrix = [[clean(v) for v in row] for row in df_demo[export_cols].itertuples(index=False)]

demo_groups = []
for (sex, age_grp), g in df_demo.dropna(subset=["sex", "age_grp"]).groupby(["sex", "age_grp"]):
    demo_groups.append({
        "label": f"{sex}, {age_grp}",
        "n": len(g),
        "values": [clean(g[c].mean()) for c in export_cols],
    })
demo_groups.sort(key=lambda r: r["label"])

export_data = {
    "cols": export_cols,
    "subject": [short_id(s) for s in df_demo["subject"]],
    "sex": [clean(v) if not pd.isna(v) else "" for v in df_demo["sex"]],
    "age": [clean(v) for v in df_demo["age"]],
    "age_grp": [v if not pd.isna(v) else "" for v in df_demo["age_grp"]],
    "AHI": [clean(v) for v in df_demo["AHI"]],
    "ArI": [clean(v) for v in df_demo["ArI"]],
    "TST": [clean(v) for v in df_demo["TotalSleepTimeInHours"]],
    "matrix": export_matrix,
    "demoGroups": demo_groups,
}

data = {
    "n": n,
    "medianFull": round(df["full_model_model_dev_exp"].median(), 1),
    "medianAHI": round(df["AHI"].median(), 1),
    "medianArI": round(df["ArI"].median(), 1),
    "chartBMedian": chartBMedian,
    "chartC": chartC,
    "metrics": metrics,
    "export": export_data,
    "onePageSummary": one_page_summary,
}
data_json = json.dumps(data, ensure_ascii=False)

template = open(TEMPLATE_PATH, encoding="utf-8").read()

template = re.sub(r"<title>Deviance analysis — [\d,]+ subjects</title>",
                   f"<title>Deviance analysis — {n} subjects</title>", template)
template = re.sub(r"<h1>Deviance analysis — [\d,]+ subjects</h1>",
                   f"<h1>Deviance analysis — {n} subjects</h1>", template)
template = re.sub(r"\(blank for the other \d+\)",
                   f"(blank for the other {n - DEMO_BATCH_COUNT})", template)
template = re.sub(r"across all [\d,]+ subjects", f"across all {n} subjects", template)

batch_breakdown = " + ".join(f"{batch_n[b]} from {b}" for b in _BATCH_FILES)
template = re.sub(
    r"n = [\d,]+ successful subjects \([^)]+\)\. Full results: [\w.]+\.",
    f"n = {n} successful subjects ({batch_breakdown}). Full results: {os.path.basename(combined_path)}.",
    template,
)
template = re.sub(r"const DATA = \{.*?\};", lambda m: f"const DATA = {data_json};", template, count=1, flags=re.S)
template = re.sub(r"deviance_full_export_\d+_subjects", f"deviance_full_export_{n}_subjects", template)

with open(out_path, "w", encoding="utf-8") as f:
    f.write(template)

print(f"n={n}, medianFull={data['medianFull']}, medianAHI={data['medianAHI']}, medianArI={data['medianArI']}")
print(f"Wrote {out_path}")
