"""
Builds a new artifact from deviance_results_partial_with_figure_marks.xlsx --
Figures 2a-2e exactly as specified in that workbook's Sheet3 ("figure marks"):
model-level deviance explained, by nested predictor-stack step, one figure per
respiratory-event outcome target (apnea/hypopnea combined, apnea, hypopnea,
obstructive apnea, central apnea).

This is a separate BDSP multi-session dataset from the local h5 batch pipeline
(deviance_analysis.py) that feeds the other two artifacts -- different column
schema (nested nested nested add-one predictor stack per outcome), and as of
this run only 387 of 3072 sessions have any model output at all (a partial
export, per the filename).

Usage: python3 build_bdsp_figures_artifact.py [out.html]
"""
import json
import sys

import pandas as pd

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
XLSX_PATH = f"{PROJECT_DIR}/deviance_results_partial_with_figure_marks.xlsx"
out_path = sys.argv[1] if len(sys.argv) > 1 else f"{PROJECT_DIR}/bdsp_figures_2a_2e.html"

df = pd.read_excel(XLSX_PATH, sheet_name="deviance_results2")

OUTCOMES = [
    ("apnea_hypopnea",     "Apnea / hypopnea", "2a"),
    ("apnea",              "Apnea",            "2b"),
    ("hypopnea",           "Hypopnea",         "2c"),
    ("obstructive_apnea",  "Obstructive apnea","2d"),
    ("central_apnea",      "Central apnea",    "2e"),
]
STEP_DEFS = [
    ("stage_5", "Sleep stage (5-level)"),
    ("stage_5+body_position(RxSupine)", "+ Body position"),
    ("stage_5+body_position+time(RxSupine)", "+ Time of night"),
    ("stage_5+body_position+time+sleep_depth(RxSupine)", "+ SO power"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv(RxSupine)", "+ Heart rate & HRV"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2(RxSupine)", "+ SpO2"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea(RxSupine)", "+ Apnea history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal(RxSupine)", "+ Arousal history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm(RxSupine)", "+ PLM history"),
    ("stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm+history_spindle(RxSupine)", "+ Spindle history (full model)"),
]

outcome_data = {}
for okey, olabel, figid in OUTCOMES:
    rows = []
    for skey, slabel in STEP_DEFS:
        col = f"{okey}|{skey}_model_dev_exp"
        s = df[col]
        n = int(s.notna().sum())
        med = round(float(s.median()), 1) if n else None
        rows.append({"step": slabel, "median": med, "n": n})
    outcome_data[okey] = {"label": olabel, "figid": figid, "rows": rows}

any_model_cols = [f"{ok}|stage_5_model_dev_exp" for ok, _, _ in OUTCOMES]
n_any = int(df[any_model_cols].notna().any(axis=1).sum())
n_total = len(df)

full_model_summary = [
    {"label": outcome_data[ok]["label"], "value": outcome_data[ok]["rows"][-1]["median"],
     "n": outcome_data[ok]["rows"][-1]["n"]}
    for ok, _, _ in OUTCOMES
]
full_model_summary.sort(key=lambda r: r["value"], reverse=True)
top_max = max(r["value"] for r in full_model_summary)


def bar_rows_html(rows, scale_max, id_prefix):
    out = []
    for i, r in enumerate(rows):
        if r["median"] is None:
            out.append(f'''
      <div class="bar-row">
        <div class="bar-label">{r["step"]}</div>
        <div class="bar-track"><span class="bar-na">no data</span></div>
      </div>''')
            continue
        pct = round(r["median"] / scale_max * 100, 1) if scale_max else 0
        out.append(f'''
      <div class="bar-row">
        <div class="bar-label">{r["step"]}</div>
        <div class="bar-track">
          <div class="bar-fill" style="width:{pct}%" title="{r["step"]}: {r["median"]}% (n={r["n"]})"></div>
          <div class="bar-value" style="left:calc({pct}% + 6px)">{r["median"]}%</div>
        </div>
      </div>''')
    return "".join(out)


summary_scale = round(top_max * 1.08, 1)
summary_rows_html = "".join(f'''
      <div class="bar-row">
        <div class="bar-label">{r["label"]}</div>
        <div class="bar-track">
          <div class="bar-fill summary" style="width:{round(r["value"]/summary_scale*100,1)}%" title="{r["label"]}: {r["value"]}% (n={r["n"]})"></div>
          <div class="bar-value" style="left:calc({round(r["value"]/summary_scale*100,1)}% + 6px)">{r["value"]}%</div>
        </div>
      </div>''' for r in full_model_summary)

sections_html = []
for okey, olabel, figid in OUTCOMES:
    od = outcome_data[okey]
    scale_max = round(max(r["median"] for r in od["rows"] if r["median"] is not None) * 1.12, 1)
    n_full = od["rows"][-1]["n"]
    sections_html.append(f'''
    <div class="card">
      <p class="fig-tag">Figure {figid}</p>
      <h2>Model-level deviance explained &mdash; {olabel}</h2>
      <p class="desc">Median deviance explained (%) as predictor groups are added, in order, to the model &mdash; sleep stage alone through the full model (n={n_full} sessions with a complete fit). Each step's model is refit from scratch on that step's predictor set, not derived from the full model.</p>
      <div id="{figid}">{bar_rows_html(od["rows"], scale_max, figid)}</div>
    </div>''')

html = f'''<title>Deviance analysis &mdash; BDSP figures 2a&ndash;2e</title>
<style>
  .viz-root {{
    color-scheme: light;
    --surface-1:      #fcfcfb;
    --page:           #f9f9f7;
    --text-primary:   #0b0b0b;
    --text-secondary: #52514e;
    --text-muted:     #898781;
    --grid:           #e1e0d9;
    --border:         rgba(11,11,11,0.10);
    --seq-450: #2a78d6;
    --seq-500: #256abf;
    --series-2: #eb6834;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:where(:not([data-theme="light"])) .viz-root {{
      color-scheme: dark;
      --surface-1:      #1a1a19;
      --page:           #0d0d0d;
      --text-primary:   #ffffff;
      --text-secondary: #c3c2b7;
      --text-muted:     #898781;
      --grid:           #2c2c2a;
      --border:         rgba(255,255,255,0.10);
      --seq-450: #3987e5;
      --seq-500: #4d94e8;
      --series-2: #d95926;
    }}
  }}
  :root[data-theme="dark"] .viz-root {{
    color-scheme: dark;
    --surface-1:      #1a1a19;
    --page:           #0d0d0d;
    --text-primary:   #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted:     #898781;
    --grid:           #2c2c2a;
    --border:         rgba(255,255,255,0.10);
    --seq-450: #3987e5;
    --seq-500: #4d94e8;
    --series-2: #d95926;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--page); }}
  .viz-root {{
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--page);
    color: var(--text-primary);
    padding: 32px 20px 64px;
  }}
  .wrap {{ max-width: 900px; margin: 0 auto; }}
  h1 {{ font-size: 22px; font-weight: 650; margin: 0 0 4px; }}
  .subtitle {{ color: var(--text-secondary); font-size: 14px; margin: 0 0 12px; line-height: 1.5; max-width: 68ch; }}
  .callout {{
    font-size: 13px; color: var(--text-secondary); line-height: 1.55;
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 14px; margin: 0 0 28px; max-width: 68ch;
  }}
  .callout b {{ color: var(--text-primary); }}
  .card {{
    background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 22px 22px; margin-bottom: 20px;
  }}
  .fig-tag {{
    font-size: 11px; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--seq-450); margin: 0 0 4px;
  }}
  .card h2 {{ font-size: 16px; font-weight: 650; margin: 0 0 2px; }}
  .card .desc {{ font-size: 12.5px; color: var(--text-secondary); margin: 0 0 18px; max-width: 66ch; }}
  .bar-row {{ display: flex; align-items: center; min-height: 24px; margin-bottom: 3px; position: relative; }}
  .bar-label {{
    width: 215px; flex: 0 0 215px; font-size: 12px; color: var(--text-secondary);
    padding-right: 10px; text-align: right;
  }}
  .bar-track {{ flex: 1; position: relative; height: 18px; }}
  .bar-fill {{
    position: absolute; left: 0; top: 0; height: 18px; border-radius: 0 4px 4px 0;
    background: var(--seq-450); cursor: default;
  }}
  .bar-fill:hover {{ background: var(--seq-500); }}
  .bar-fill.summary {{ background: var(--series-2); }}
  .bar-fill.summary:hover {{ filter: brightness(0.92); }}
  .bar-value {{
    position: absolute; top: 0; height: 18px; display: flex; align-items: center;
    font-size: 11.5px; color: var(--text-primary); font-variant-numeric: tabular-nums;
    white-space: nowrap; pointer-events: none;
  }}
  .bar-na {{ font-size: 11.5px; color: var(--text-muted); font-style: italic; line-height: 18px; }}
  .foot-note {{ font-size: 11.5px; color: var(--text-muted); margin-top: 4px; max-width: 68ch; }}
</style>

<div class="viz-root">
  <div class="wrap">
    <h1>BDSP deviance analysis &mdash; Figures 2a&ndash;2e</h1>
    <p class="subtitle">Model-level Poisson-GLM deviance explained for five respiratory-event outcome definitions, built up one predictor group at a time (sleep stage &rarr; body position &rarr; time of night &rarr; SO power &rarr; heart rate/HRV &rarr; SpO2 &rarr; apnea/arousal/PLM/spindle history). Source: <code>deviance_results_partial_with_figure_marks.xlsx</code>, sheet "deviance_results2" &mdash; figure definitions from that workbook's own Sheet3.</p>
    <p class="callout">
      <b>This is a partial export.</b> The workbook covers {n_total:,} BDSP sessions (all site {df["SiteID"].iloc[0]}), but as of this snapshot only <b>{n_any}</b> ({n_any/n_total*100:.1f}%) have any model output at all &mdash; the rest are still queued upstream. Per-outcome n narrows further at each step (central apnea's full model: n={outcome_data["central_apnea"]["rows"][-1]["n"]}) since a subject needs enough of that event type to fit. Medians below describe only the sessions completed so far and will shift as more come in.
    </p>

    <div class="card">
      <p class="fig-tag">Summary</p>
      <h2>Full-model deviance explained, by outcome</h2>
      <p class="desc">Same five outcomes' full models (last step of figures 2a&ndash;2e below), side by side on a shared scale &mdash; central apnea events are far more predictable from this predictor set than hypopnea or the combined apnea/hypopnea outcome.</p>
      <div>{summary_rows_html}</div>
    </div>
{"".join(sections_html)}
    <p class="foot-note">Medians computed per outcome/step over every session with a non-missing value for that step (n shown per row on hover, and per-figure in each card's description). Pipeline: nested Poisson-GLM predictor stack, RxSupine-referenced body position; source workbook lists these as Figures 2a&ndash;2e in its own Sheet3.</p>
  </div>
</div>
'''

open(out_path, "w", encoding="utf-8").write(html)
print(f"Wrote {out_path}")
print(f"n_total={n_total}  n_any={n_any}")
for r in full_model_summary:
    print(f"  {r['label']:22s} full-model median = {r['value']}%  (n={r['n']})")
