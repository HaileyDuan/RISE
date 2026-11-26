"""
Recomputes the "Deviance analysis" artifact's embedded DATA object from a
deviance_results_combined_*.csv file, using the exact same methodology as
summarize_deviance_screenshot.py (median add-one/drop-one per predictor
group, spline-history knot columns summed into one group value). Prints
the DATA JSON on stdout so it can be spliced into the artifact's saved
HTML in place of the old `const DATA = {...};` line.

Usage: python3 build_artifact_data.py <combined_csv_path>
"""
import json
import re
import sys

import pandas as pd

IN_PATH = sys.argv[1] if len(sys.argv) > 1 else "deviance_results_combined_1234.csv"

df = pd.read_csv(IN_PATH)
n = len(df)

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


def short_id(subject):
    """Last 6 digits of the subject's numeric ID (strips sub-S0001.../_ses-N.h5
    wrapper) -- matches the artifact's stated "Subject IDs shortened to their
    last 6 digits" footnote.
    """
    digits = re.sub(r"\D", "", subject)
    return digits[-6:] if len(digits) >= 6 else digits


metrics = [
    {"subject": short_id(row["subject"]), "AHI": round(row["AHI"], 1),
     "ArI": round(row["ArI"], 1), "TST": round(row["TotalSleepTimeInHours"], 1)}
    for _, row in df.iterrows()
]

data = {
    "n": n,
    "medianFull": round(df["full_model_model_dev_exp"].median(), 1),
    "medianAHI": round(df["AHI"].median(), 1),
    "medianArI": round(df["ArI"].median(), 1),
    "chartBMedian": chartBMedian,
    "chartC": chartC,
    "metrics": metrics,
}

print(json.dumps(data, ensure_ascii=False))
