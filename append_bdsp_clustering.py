import base64

PROJECT_DIR = "/Users/haileyduan/Documents/Project Folder"
html_path = f"{PROJECT_DIR}/bdsp_figures_2a_2e.html"
html = open(html_path, encoding="utf-8").read()

N = 248
SIZES = {1: 90, 2: 158}
PROFILE = {
    1: [("Arousal hist. (long)", 14.2), ("Sleep depth (CAISR P(N3))", 13.5), ("Hypopnea hist. (long)", 11.7)],
    2: [("Hypopnea hist. (long)", 25.3), ("Arousal hist. (long)", 19.2), ("Sleep depth (CAISR P(N3))", 19.0)],
}
PAIRS = [
    ("Hypopnea hist. (short) ↔ Hypopnea hist. (long)", "+0.96", "pos"),
    ("Obst. apnea hist. (short) ↔ Obst. apnea hist. (long)", "+0.94", "pos"),
    ("Central apnea hist. (short) ↔ Central apnea hist. (long)", "+0.90", "pos"),
    ("AHI ↔ HypI", "+0.88", "pos"),
    ("Spindle hist. (short) ↔ Spindle hist. (long)", "+0.84", "pos"),
    ("Arousal hist. (short) ↔ Arousal hist. (long)", "+0.83", "pos"),
    ("TotalSleepTimeInHours ↔ SleepEfficiency", "+0.74", "pos"),
    ("N3 ↔ Sleep depth (CAISR P(N3))", "+0.71", "pos"),
]
PALETTE = ["#2a78d6", "#eb6834", "#3f8a5b", "#b6791f", "#7a6ba8", "#c3c2b7"]

def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode("ascii")

corr_b64 = b64(f"{PROJECT_DIR}/bdsp_correlation_matrix.png")
dendro_b64 = b64(f"{PROJECT_DIR}/bdsp_hierarchical_dendrogram.png")
umap_b64 = b64(f"{PROJECT_DIR}/bdsp_umap_clusters.png")
pie_b64 = b64(f"{PROJECT_DIR}/bdsp_cluster_pie_chart.png")

extra_css = '''
  .figure-grid {
    display: grid;
    grid-template-columns: minmax(0, 7fr) minmax(220px, 3fr);
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 680px) { .figure-grid { grid-template-columns: 1fr; } }
  .img-frame {
    background: var(--page); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; overflow-x: auto;
  }
  .img-frame img { display: block; width: 100%; height: auto; border-radius: 4px; }
  .stat-panel {
    background: var(--page); border: 1px solid var(--border); border-radius: 8px;
    padding: 14px 16px;
  }
  .stat-panel h3 {
    font-size: 10.5px; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--text-muted); margin: 0 0 10px;
  }
  .stat-list { display: flex; flex-direction: column; gap: 9px; }
  .stat-row-item {
    display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
    font-size: 12.5px; border-bottom: 1px solid var(--grid); padding-bottom: 8px;
  }
  .stat-row-item:last-child { border-bottom: none; padding-bottom: 0; }
  .stat-row-item .label { color: var(--text-secondary); }
  .stat-row-item .value { font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .swatch { width: 9px; height: 9px; border-radius: 2px; flex: 0 0 9px; display: inline-block; margin-right: 6px; }
  table.pairs { width: 100%; border-collapse: collapse; font-size: 12px; }
  table.pairs th, table.pairs td { text-align: left; padding: 5px 4px; border-bottom: 1px solid var(--grid); }
  table.pairs th { font-size: 10px; letter-spacing: 0.05em; text-transform: uppercase; color: var(--text-muted); font-weight: 650; }
  table.pairs td.r { text-align: right; font-variant-numeric: tabular-nums; font-weight: 650; }
  table.pairs td.r.pos { color: var(--seq-450); }
  table.pairs td.r.neg { color: var(--series-2); }
'''
html = html.replace(
    '  .foot-note { font-size: 11.5px; color: var(--text-muted); margin-top: 4px; max-width: 68ch; }\n</style>',
    '  .foot-note { font-size: 11.5px; color: var(--text-muted); margin-top: 4px; max-width: 68ch; }\n' + extra_css + '</style>'
)

ward_sizes_html = "".join(
    f'<div class="stat-row-item"><span class="label"><span class="swatch" style="background:{PALETTE[i]}"></span>Cluster {cl}</span>'
    f'<span class="value">{cnt} &middot; {cnt/N*100:.0f}%</span></div>'
    for i, (cl, cnt) in enumerate(SIZES.items())
)
ward_profile_html = "".join(
    f'<div class="stat-row-item"><span class="label"><span class="swatch" style="background:{PALETTE[i]}"></span>Cluster {cl} top driver</span>'
    f'<span class="value">{PROFILE[cl][0][0]} ({PROFILE[cl][0][1]}%)</span></div>'
    for i, cl in enumerate(SIZES.keys())
)
pairs_html = "".join(
    f'<tr><td>{label}</td><td class="r {sign}">{val}</td></tr>' for label, val, sign in PAIRS
)

new_sections = f'''
    <div class="card">
      <p class="fig-tag">Clustering &middot; Ward hierarchical</p>
      <h2>Do sessions group by which predictor drove their risk?</h2>
      <p class="desc">Ward-linkage clustering on the 20-predictor apnea/hypopnea full-model add-one profile (same predictors as Figure 2a's full model, excluding RxSupine and the never-fit PLM-history columns), restricted to the {N} complete-case sessions with every predictor present. No standardization &mdash; the raw percentage scale is what a Poisson-GLM add-one share means physically.</p>
      <div class="figure-grid">
        <figure style="margin:0;">
          <div class="img-frame"><img src="data:image/png;base64,{dendro_b64}" alt="Ward hierarchical clustering dendrogram" /></div>
        </figure>
        <div class="stat-panel">
          <h3>Cluster sizes (n={N})</h3>
          <div class="stat-list">{ward_sizes_html}</div>
        </div>
      </div>
    </div>

    <div class="card">
      <p class="fig-tag">Clustering &middot; UMAP embedding</p>
      <h2>Same clusters, 2D layout</h2>
      <p class="desc">UMAP reduction of the same 20-predictor profile to 2D, points colored by the Ward cluster assignment above &mdash; UMAP supplies only the 2D layout, the cluster color comes from Ward linkage, not the embedding itself.</p>
      <div class="figure-grid">
        <figure style="margin:0;">
          <div class="img-frame"><img src="data:image/png;base64,{umap_b64}" alt="UMAP scatter plot colored by cluster" /></div>
        </figure>
        <div class="stat-panel">
          <h3>What distinguishes them</h3>
          <div class="stat-list">{ward_profile_html}</div>
        </div>
      </div>
    </div>

    <div class="card">
      <p class="fig-tag">Clustering &middot; cluster-size breakdown</p>
      <h2>Share of cohort</h2>
      <p class="desc">Same Ward assignments as proportions of the {N} complete-case sessions &mdash; one dominant cluster (hypopnea + arousal history driven) and one smaller, less history-driven group.</p>
      <div class="figure-grid">
        <figure style="margin:0;">
          <div class="img-frame"><img src="data:image/png;base64,{pie_b64}" alt="Pie chart of cluster shares" /></div>
        </figure>
        <div class="stat-panel">
          <h3>Note</h3>
          <div class="stat-list"><div class="stat-row-item"><span class="label">Complete-case n</span><span class="value">{N} of 387 with any model output</span></div></div>
        </div>
      </div>
    </div>

    <div class="card">
      <p class="fig-tag">Correlation &middot; predictor co-variation</p>
      <h2>Which predictors move together</h2>
      <p class="desc">Spearman correlation across the 20 apnea/hypopnea full-model add-one predictors plus 7 clinical sleep metrics (n={N}), hierarchically reordered so correlated blocks sit adjacent.</p>
      <div class="figure-grid">
        <figure style="margin:0;">
          <div class="img-frame"><img src="data:image/png;base64,{corr_b64}" alt="Correlation matrix heatmap" /></div>
        </figure>
        <div class="stat-panel">
          <h3>Strongest pairs</h3>
          <div style="overflow-x:auto;">
            <table class="pairs">
              <thead><tr><th>Pair</th><th style="text-align:right">r</th></tr></thead>
              <tbody>{pairs_html}</tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
'''

marker = '<p class="foot-note">'
idx = html.index(marker)
html = html[:idx] + new_sections + "\n    " + html[idx:]

open(html_path, "w", encoding="utf-8").write(html)
print("wrote", html_path, "size", len(html))
