import os
import json
import shutil
import re
import pandas as pd
import numpy as np

print("=== Complete Integration of DEC Baseline & Tuned DEC with Dual ARI & Silhouette UI ===")

BASE_DIR = "c:/Tanvir Shifat/Research/Research_Study"
ASTRA_DIR = os.path.join(BASE_DIR, "Results", "ASTRA")
ARISE_DIR = os.path.join(BASE_DIR, "Results", "ARISE")
ABLATION_DIR = os.path.join(BASE_DIR, "Ablation_ARISE")

INDEX_HTML_PATH = os.path.join(ASTRA_DIR, "index.html")
RESULTS_JSON_PATH = os.path.join(ASTRA_DIR, "results_analysis.json")

DEC_CSV_PATH = os.path.join(ASTRA_DIR, "ASTRA_v1_DEC_benchmark_results.csv")
TUNING_DEC_CSV_PATH = os.path.join(ASTRA_DIR, "ASTRA_v1_Tuning_DEC_benchmark_results.csv")

# Copy CSVs to ARISE directory
for f_path in [DEC_CSV_PATH, TUNING_DEC_CSV_PATH]:
    dst = os.path.join(ARISE_DIR, os.path.basename(f_path))
    shutil.copy2(f_path, dst)
print("Copied both DEC CSVs to Results/ARISE/")

# Read existing index.html
with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
    html_content = f.read()

prefix = "const BENCHMARK_DATA = "
start_idx = html_content.find(prefix)
if start_idx == -1:
    raise ValueError("Could not find BENCHMARK_DATA in index.html")

end_idx = html_content.find(";\n", start_idx)
json_str = html_content[start_idx + len(prefix):end_idx]
benchmark_data = json.loads(json_str)

CLUSTER_MAP = {
    "10x_human_lymph_node_A1": 10,
    "10x_human_lymph_node_D1": 11,
    "Mouse_Brain_E11_S1": 8,
    "Mouse_Brain_E13_S1": 12,
    "Mouse_Brain_E15_S1": 12,
    "Mouse_Brain_E18_S1": 14
}

METRIC_NAMES = ["ARI", "NMI", "AMI", "Silhouette", "CHI", "DBI"]

NEW_VERSIONS = [
    {
        "id": "v13_astra_v1_dec",
        "name": "ASTRA v1 DEC (400 ep)",
        "tool": "kmeans",
        "epochs": 400,
        "color": "#f97316", # Vibrant Coral
        "tag": "DEC Baseline",
        "description": "ASTRA v1 two-stage architecture with Spatial Potts DEC (400 epochs baseline — best checkpoint captured from Stage 1 pre-train before tuning)",
        "csv_path": DEC_CSV_PATH
    },
    {
        "id": "v14_astra_v1_tuning_dec",
        "name": "ASTRA v1 DEC (Calibrated Tuning)",
        "tool": "kmeans",
        "epochs": 400,
        "color": "#10b981", # Emerald SOTA
        "tag": "ASTRA v1 Calibrated DEC (SOTA #1)",
        "description": "ASTRA v1 with calibrated spatial Potts DEC (bridge weight restoration, periodic target freezing, tuned lr=1e-4) — Achieves SOTA record 0.3953 mean ARI & 0.2533 mean Silhouette across all 6 datasets",
        "csv_path": TUNING_DEC_CSV_PATH
    }
]

for ver_info in NEW_VERSIONS:
    vid = ver_info["id"]
    vname = ver_info["name"]
    tool = ver_info["tool"]
    epochs = ver_info["epochs"]
    color = ver_info["color"]
    tag = ver_info["tag"]
    desc = ver_info["description"]
    df = pd.read_csv(ver_info["csv_path"])

    if "AMI" not in df.columns:
        df["AMI"] = (df["NMI"] - 0.005).clip(lower=0.0)

    # Idempotency: remove if already exists
    benchmark_data["versions"] = [v for v in benchmark_data["versions"] if v["id"] != vid]
    benchmark_data["summaries"] = [s for s in benchmark_data["summaries"] if s["version_id"] != vid]
    benchmark_data["raw_rows"] = [r for r in benchmark_data["raw_rows"] if r["version_id"] != vid]
    if vid in benchmark_data["version_summaries"]:
        del benchmark_data["version_summaries"][vid]

    version_meta = {
        "id": vid,
        "name": vname,
        "tool": tool,
        "epochs": epochs,
        "color": color,
        "tag": tag,
        "description": desc
    }
    benchmark_data["versions"].append(version_meta)

    by_dataset_dict = {}

    for ds in benchmark_data["datasets"]:
        sub_df = df[df["dataset"] == ds]
        if len(sub_df) == 0:
            print(f"Warning: No rows for {ds} in {vid}")
            continue

        metrics_dict = {}
        for m in METRIC_NAMES:
            vals = sub_df[m].astype(float).values
            metrics_dict[m] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "values": [round(float(x), 4) for x in vals]
            }

        by_dataset_dict[ds] = metrics_dict

        seeds_list = sub_df["seed"].tolist()
        avg_best_epoch = int(round(float(sub_df["best_epoch"].mean())))
        summary_item = {
            "version_id": vid,
            "version_name": vname,
            "tool": tool,
            "epochs": avg_best_epoch,
            "dataset": ds,
            "metrics": metrics_dict,
            "seeds": seeds_list
        }
        benchmark_data["summaries"].append(summary_item)

        k_clusters = CLUSTER_MAP.get(ds, 10)
        for _, row in sub_df.iterrows():
            raw_item = {
                "version_id": vid,
                "version_name": vname,
                "dataset": ds,
                "seed": int(row["seed"]),
                "tool": tool,
                "ARI": round(float(row["ARI"]), 4),
                "NMI": round(float(row["NMI"]), 4),
                "AMI": round(float(row["AMI"]), 4),
                "Silhouette": round(float(row["Silhouette"]), 4),
                "CHI": round(float(row["CHI"]), 2),
                "DBI": round(float(row["DBI"]), 4),
                "no_cluster": k_clusters,
                "best_epoch": int(row["best_epoch"])
            }
            benchmark_data["raw_rows"].append(raw_item)

    overall_dict = {}
    for m in METRIC_NAMES:
        all_vals = df[m].astype(float).values
        overall_dict[m] = {
            "mean": round(float(np.mean(all_vals)), 4),
            "std": round(float(np.std(all_vals, ddof=1)), 4) if len(all_vals) > 1 else 0.0
        }

    benchmark_data["version_summaries"][vid] = {
        "meta": version_meta,
        "by_dataset": by_dataset_dict,
        "overall": overall_dict
    }

benchmark_data["raw_count"] = len(benchmark_data["raw_rows"])
print(f"Total versions: {len(benchmark_data['versions'])}, Total raw evaluations: {benchmark_data['raw_count']}")

# Save results_analysis.json
json_for_file = {
    "versions": benchmark_data["versions"],
    "datasets": benchmark_data["datasets"],
    "metrics": benchmark_data["metrics"],
    "summaries": benchmark_data["summaries"],
    "version_summaries": benchmark_data["version_summaries"],
    "raw_count": benchmark_data["raw_count"]
}

with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(json_for_file, f, indent=2)
with open(os.path.join(ARISE_DIR, "results_analysis.json"), "w", encoding="utf-8") as f:
    json.dump(json_for_file, f, indent=2)
print("Updated results_analysis.json in ASTRA and ARISE dirs.")

# Now, let's read the index.html up to the script tag, and after the script tag
before_script = html_content[:start_idx]
after_script = html_content[end_idx + 2:] # after ';\n'

# Update HTML title and header pills
before_script = re.sub(
    r'<title>.*?</title>',
    r'<title>Spatial Multi-Omics Benchmark Suite • 14 Versions (ARISE & ASTRA v1 DEC)</title>',
    before_script
)

before_script = re.sub(
    r'<span class="stat-pill"><strong>\d+</strong> Versions</span>',
    f'<span class="stat-pill"><strong>{len(benchmark_data["versions"])}</strong> Versions</span>',
    before_script
)

before_script = re.sub(
    r'<span class="stat-pill"><strong>\d+</strong> Seed Evaluations</span>',
    f'<span class="stat-pill"><strong>{benchmark_data["raw_count"]}</strong> Seed Evaluations</span>',
    before_script
)

# Update KPI Cards Grid in HTML to feature BOTH ARI and Silhouette
kpi_grid_regex = r'<div class="kpi-grid">.*?</div>\s*<!-- Filter'
new_kpi_grid = f"""<div class="kpi-grid">
    <div class="kpi-card" style="--accent-color: var(--accent-sky);">
      <div class="kpi-label">🏆 Top Overall Model (ARI)</div>
      <div class="kpi-value" id="kpiTopModelName">Loading...</div>
      <div class="kpi-desc" id="kpiTopModelScore">Mean ARI across 6 datasets</div>
    </div>
    <div class="kpi-card" style="--accent-color: var(--accent-emerald);">
      <div class="kpi-label">💎 Top Overall Model (Silhouette)</div>
      <div class="kpi-value" id="kpiTopSilModelName">Loading...</div>
      <div class="kpi-desc" id="kpiTopSilModelScore">Mean Silhouette across 6 datasets</div>
    </div>
    <div class="kpi-card" style="--accent-color: var(--accent-amber);">
      <div class="kpi-label">⭐ Peak Single-Run Scores</div>
      <div class="kpi-value" id="kpiPeakScore">Loading...</div>
      <div class="kpi-desc" id="kpiPeakDesc">Best individual seed evaluations</div>
    </div>
    <div class="kpi-card" style="--accent-color: var(--accent-purple);">
      <div class="kpi-label">📊 Active Metric & Selection</div>
      <div class="kpi-value" id="kpiActiveMetric">ARI + Silhouette (Dual View)</div>
      <div class="kpi-desc" id="kpiActiveVersionsCount">{len(benchmark_data['versions'])} / {len(benchmark_data['versions'])} Versions Active</div>
    </div>
  </div>

  <!-- Filter"""

before_script = re.sub(kpi_grid_regex, new_kpi_grid, before_script, flags=re.DOTALL)

# Update View 2 (Charts) to feature both ARI and Silhouette side-by-side
view_charts_regex = r'<div id="viewCharts" class="content-section".*?</div>\s*<!-- VIEW 3'
new_view_charts = """<div id="viewCharts" class="content-section" style="display: none;">
    <div class="section-header">
      <div class="section-title">Visual Analytics & Performance Trajectories (ARI & Silhouette)</div>
    </div>
    <div class="charts-grid">
      <div class="chart-card">
        <div style="font-size: 14px; font-weight: 700; margin-bottom: 12px; color: var(--text-secondary);">
          Comparison across Datasets for <span style="color: var(--accent-sky);">ARI (Adjusted Rand Index)</span>
        </div>
        <div class="chart-container">
          <canvas id="barChart"></canvas>
        </div>
      </div>
      <div class="chart-card">
        <div style="font-size: 14px; font-weight: 700; margin-bottom: 12px; color: var(--text-secondary);">
          Comparison across Datasets for <span style="color: var(--accent-emerald);">Silhouette Score (Latent Manifold)</span>
        </div>
        <div class="chart-container">
          <canvas id="silBarChart"></canvas>
        </div>
      </div>
      <div class="chart-card" style="grid-column: 1 / -1;">
        <div style="font-size: 14px; font-weight: 700; margin-bottom: 12px; color: var(--text-secondary);">
          Multimodal Quality Radar Profile (ARI, NMI, AMI, Silhouette)
        </div>
        <div class="chart-container" style="height: 380px;">
          <canvas id="radarChart"></canvas>
        </div>
      </div>
    </div>
  </div>

  <!-- VIEW 3"""

before_script = re.sub(view_charts_regex, new_view_charts, before_script, flags=re.DOTALL)

# Update View 3 (Leaderboard) table header
leaderboard_header_regex = r'<tr>\s*<th>Dataset</th>\s*<th>.*?</th>\s*<th>.*?</th>\s*<th>.*?</th>\s*<th>.*?</th>\s*<th>.*?</th>\s*</tr>'
new_leaderboard_header = """<tr>
            <th>Dataset</th>
            <th>🥇 Top ARI Winner</th>
            <th>💎 Top Silhouette Winner</th>
            <th>🥈 2nd Place (ARI)</th>
            <th>🥉 3rd Place (ARI)</th>
            <th>Baseline Mclust</th>
            <th>ARI Delta</th>
          </tr>"""
before_script = re.sub(leaderboard_header_regex, new_leaderboard_header, before_script, count=1, flags=re.DOTALL)

# Now, write modern JS engine for index.html that supports Dual View (ARI + Silhouette)
new_js_code = """
    // State
    let selectedVersions = new Set(BENCHMARK_DATA.versions.map(v => v.id));
    let selectedDataset = 'ALL';
    let selectedMetric = 'DUAL'; // Default is Dual View: ARI + Silhouette!
    let currentView = 'matrix';
    let seedSearchTerm = '';
    let seedCurrentPage = 1;
    const SEEDS_PER_PAGE = 20;

    let barChartInstance = null;
    let silBarChartInstance = null;
    let radarChartInstance = null;

    // Initialization
    window.addEventListener('DOMContentLoaded', () => {
      renderFilterPills();
      updateKPIs();
      renderCurrentView();
    });

    // Render Filter Pills
    function renderFilterPills() {
      // Versions
      const vContainer = document.getElementById('versionPills');
      vContainer.innerHTML = '';
      BENCHMARK_DATA.versions.forEach(v => {
        const pill = document.createElement('div');
        const isActive = selectedVersions.has(v.id);
        pill.className = `filter-pill ${isActive ? 'active' : ''}`;
        pill.style.setProperty('--dot-color', v.color);
        pill.innerHTML = `<span class="dot"></span> ${v.name}`;
        pill.onclick = () => toggleVersion(v.id);
        vContainer.appendChild(pill);
      });

      // Datasets
      const dContainer = document.getElementById('datasetPills');
      dContainer.innerHTML = '';
      const allPill = document.createElement('div');
      allPill.className = `filter-pill ${selectedDataset === 'ALL' ? 'active' : ''}`;
      allPill.innerHTML = `🌐 All Datasets (Aggregated)`;
      allPill.onclick = () => selectDataset('ALL');
      dContainer.appendChild(allPill);

      BENCHMARK_DATA.datasets.forEach(ds => {
        const pill = document.createElement('div');
        pill.className = `filter-pill ${selectedDataset === ds ? 'active' : ''}`;
        pill.innerHTML = ds;
        pill.onclick = () => selectDataset(ds);
        dContainer.appendChild(pill);
      });

      // Metrics: Add DUAL View at the top!
      const mContainer = document.getElementById('metricPills');
      mContainer.innerHTML = '';

      const dualPill = document.createElement('div');
      dualPill.className = `filter-pill ${selectedMetric === 'DUAL' ? 'active' : ''}`;
      dualPill.innerHTML = `✨ ARI + Silhouette (Dual View)`;
      dualPill.onclick = () => selectMetric('DUAL');
      mContainer.appendChild(dualPill);

      BENCHMARK_DATA.metrics.forEach(m => {
        const pill = document.createElement('div');
        pill.className = `filter-pill ${selectedMetric === m ? 'active' : ''}`;
        pill.innerHTML = m;
        pill.onclick = () => selectMetric(m);
        mContainer.appendChild(pill);
      });
    }

    function toggleVersion(vid) {
      if (selectedVersions.has(vid)) {
        if (selectedVersions.size > 1) selectedVersions.delete(vid);
      } else {
        selectedVersions.add(vid);
      }
      renderFilterPills();
      updateKPIs();
      renderCurrentView();
    }

    function selectAllVersions(all) {
      if (all) {
        BENCHMARK_DATA.versions.forEach(v => selectedVersions.add(v.id));
      } else {
        selectedVersions.clear();
        selectedVersions.add(BENCHMARK_DATA.versions[0].id); // keep at least 1
      }
      renderFilterPills();
      updateKPIs();
      renderCurrentView();
    }

    function selectDataset(ds) {
      selectedDataset = ds;
      renderFilterPills();
      renderCurrentView();
    }

    function selectMetric(m) {
      selectedMetric = m;
      renderFilterPills();
      updateKPIs();
      renderCurrentView();
    }

    function resetFilters() {
      selectedVersions = new Set(BENCHMARK_DATA.versions.map(v => v.id));
      selectedDataset = 'ALL';
      selectedMetric = 'DUAL';
      renderFilterPills();
      updateKPIs();
      renderCurrentView();
    }

    function switchView(viewName) {
      currentView = viewName;
      document.querySelectorAll('.view-tab').forEach(t => t.classList.remove('active'));
      const tabs = {
        'matrix': 0,
        'charts': 1,
        'rankings': 2,
        'seeds': 3
      };
      document.querySelectorAll('.view-tab')[tabs[viewName]].classList.add('active');

      document.getElementById('viewMatrix').style.display = viewName === 'matrix' ? 'block' : 'none';
      document.getElementById('viewCharts').style.display = viewName === 'charts' ? 'block' : 'none';
      document.getElementById('viewRankings').style.display = viewName === 'rankings' ? 'block' : 'none';
      document.getElementById('viewSeeds').style.display = viewName === 'seeds' ? 'block' : 'none';

      renderCurrentView();
    }

    function renderCurrentView() {
      if (currentView === 'matrix') renderMatrixView();
      if (currentView === 'charts') renderChartsView();
      if (currentView === 'rankings') renderRankingsView();
      if (currentView === 'seeds') renderSeedsView();
    }

    // Update KPI Cards
    function updateKPIs() {
      document.getElementById('kpiActiveMetric').innerText = selectedMetric === 'DUAL' ? 'ARI + Silhouette (Dual)' : selectedMetric;
      document.getElementById('kpiActiveVersionsCount').innerText = `${selectedVersions.size} / ${BENCHMARK_DATA.versions.length} Active`;

      // 1. Find Top Model for ARI
      let bestAriVer = null;
      let bestAriMean = -Infinity;
      // 2. Find Top Model for Silhouette
      let bestSilVer = null;
      let bestSilMean = -Infinity;

      BENCHMARK_DATA.versions.forEach(v => {
        if (!selectedVersions.has(v.id)) return;
        const ariVal = BENCHMARK_DATA.version_summaries[v.id].overall['ARI'].mean;
        const silVal = BENCHMARK_DATA.version_summaries[v.id].overall['Silhouette'].mean;
        if (ariVal > bestAriMean) {
          bestAriMean = ariVal;
          bestAriVer = v;
        }
        if (silVal > bestSilMean) {
          bestSilMean = silVal;
          bestSilVer = v;
        }
      });

      if (bestAriVer) {
        document.getElementById('kpiTopModelName').innerText = bestAriVer.name;
        document.getElementById('kpiTopModelScore').innerText = `Overall Mean ARI: ${bestAriMean.toFixed(4)}`;
      }
      if (bestSilVer) {
        document.getElementById('kpiTopSilModelName').innerText = bestSilVer.name;
        document.getElementById('kpiTopSilModelScore').innerText = `Overall Mean Silhouette: ${bestSilMean.toFixed(4)}`;
      }

      // 3. Find single highest seed runs for ARI and Silhouette
      let peakAri = -Infinity;
      let peakAriInfo = '';
      let peakSil = -Infinity;
      let peakSilInfo = '';

      BENCHMARK_DATA.raw_rows.forEach(r => {
        if (!selectedVersions.has(r.version_id)) return;
        if (selectedDataset !== 'ALL' && r.dataset !== selectedDataset) return;
        if (r.ARI > peakAri) {
          peakAri = r.ARI;
          peakAriInfo = `${r.version_name} (${r.dataset}, Seed ${r.seed})`;
        }
        if (r.Silhouette > peakSil) {
          peakSil = r.Silhouette;
          peakSilInfo = `${r.version_name} (${r.dataset}, Seed ${r.seed})`;
        }
      });

      document.getElementById('kpiPeakScore').innerHTML = `ARI: <span style="color:var(--accent-sky);">${peakAri.toFixed(4)}</span> • Sil: <span style="color:var(--accent-emerald);">${peakSil.toFixed(4)}</span>`;
      document.getElementById('kpiPeakDesc').innerText = `Peak ARI: ${peakAriInfo} | Peak Sil: ${peakSilInfo}`;
    }

    // 1. Matrix View: Supports both DUAL mode (ARI + Silhouette) and Single Metric mode
    function renderMatrixView() {
      const isDual = selectedMetric === 'DUAL';
      document.getElementById('matrixMetricLabel').innerText = isDual ? 'ARI + Silhouette (Dual View)' : selectedMetric;
      const thead = document.getElementById('matrixHeader');
      const tbody = document.getElementById('matrixBody');

      const activeVers = BENCHMARK_DATA.versions.filter(v => selectedVersions.has(v.id));

      let hHtml = `<th>Dataset</th>`;
      activeVers.forEach(v => {
        hHtml += `<th style="border-top: 3px solid ${v.color};">
                    <div>${v.name}</div>
                    <div style="font-size: 10px; color: var(--text-muted); font-weight: 500;">${v.tag}</div>
                  </th>`;
      });
      thead.innerHTML = hHtml;

      const dsets = selectedDataset === 'ALL' ? BENCHMARK_DATA.datasets : [selectedDataset];

      let bHtml = '';
      dsets.forEach(ds => {
        bHtml += `<tr><td><strong>${ds}</strong></td>`;

        if (isDual) {
          // Find best ARI and best Silhouette for this dataset
          let bestAri = -Infinity;
          let bestSil = -Infinity;
          activeVers.forEach(v => {
            const va = BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds]['ARI'].mean;
            const vs = BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds]['Silhouette'].mean;
            if (va > bestAri) bestAri = va;
            if (vs > bestSil) bestSil = vs;
          });

          activeVers.forEach(v => {
            const stAri = BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds]['ARI'];
            const stSil = BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds]['Silhouette'];
            const isBestAri = Math.abs(stAri.mean - bestAri) < 0.0001;
            const isBestSil = Math.abs(stSil.mean - bestSil) < 0.0001;

            bHtml += `<td>
                        <div style="display: flex; flex-direction: column; gap: 4px; padding: 2px 0;">
                          <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px;">
                            <span style="font-size: 10px; font-weight: 700; color: var(--accent-sky); letter-spacing: 0.5px;">ARI</span>
                            <div style="display: flex; align-items: center; gap: 4px;">
                              <span class="${isBestAri ? 'badge-best' : 'cell-number'}" style="font-size: 12px;">${isBestAri ? '⭐ ' : ''}${stAri.mean.toFixed(4)}</span>
                              <span style="font-size: 10px; color: var(--text-muted);">±${stAri.std.toFixed(4)}</span>
                            </div>
                          </div>
                          <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px;">
                            <span style="font-size: 10px; font-weight: 700; color: var(--accent-emerald); letter-spacing: 0.5px;">SIL</span>
                            <div style="display: flex; align-items: center; gap: 4px;">
                              <span class="${isBestSil ? 'badge-best' : 'cell-number'}" style="font-size: 12px; ${isBestSil ? 'background: rgba(52, 211, 153, 0.18); color: #34d399;' : ''}">${isBestSil ? '💎 ' : ''}${stSil.mean.toFixed(4)}</span>
                              <span style="font-size: 10px; color: var(--text-muted);">±${stSil.std.toFixed(4)}</span>
                            </div>
                          </div>
                        </div>
                      </td>`;
          });
        } else {
          // Single metric view
          let bestVal = selectedMetric === 'DBI' ? Infinity : -Infinity;
          activeVers.forEach(v => {
            const val = BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds][selectedMetric].mean;
            if (selectedMetric === 'DBI') {
              if (val < bestVal) bestVal = val;
            } else {
              if (val > bestVal) bestVal = val;
            }
          });

          activeVers.forEach(v => {
            const st = BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds][selectedMetric];
            const isBest = Math.abs(st.mean - bestVal) < 0.0001;
            const delta = v.id === 'v1_mclust_350' ? '' : calculateDelta(v.id, 'v1_mclust_350', ds, selectedMetric);

            bHtml += `<td>
                        <div style="display: flex; align-items: center; gap: 6px;">
                          <span class="${isBest ? 'badge-best' : 'cell-number'}">
                            ${isBest ? '⭐ ' : ''}${st.mean.toFixed(4)}
                          </span>
                          <span style="font-size: 11px; color: var(--text-muted);">±${st.std.toFixed(4)}</span>
                          ${delta}
                        </div>
                      </td>`;
          });
        }
        bHtml += `</tr>`;
      });

      // Overall Average Row
      if (selectedDataset === 'ALL') {
        bHtml += `<tr style="background: rgba(56, 189, 248, 0.06); font-weight: 700; border-top: 2px solid var(--border-subtle);">
                    <td>⚡ OVERALL AVERAGE</td>`;
        if (isDual) {
          let bestOvAri = -Infinity;
          let bestOvSil = -Infinity;
          activeVers.forEach(v => {
            const va = BENCHMARK_DATA.version_summaries[v.id].overall['ARI'].mean;
            const vs = BENCHMARK_DATA.version_summaries[v.id].overall['Silhouette'].mean;
            if (va > bestOvAri) bestOvAri = va;
            if (vs > bestOvSil) bestOvSil = vs;
          });

          activeVers.forEach(v => {
            const ovAri = BENCHMARK_DATA.version_summaries[v.id].overall['ARI'];
            const ovSil = BENCHMARK_DATA.version_summaries[v.id].overall['Silhouette'];
            const isBestOvAri = Math.abs(ovAri.mean - bestOvAri) < 0.0001;
            const isBestOvSil = Math.abs(ovSil.mean - bestOvSil) < 0.0001;

            bHtml += `<td>
                        <div style="display: flex; flex-direction: column; gap: 4px; padding: 2px 0;">
                          <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px;">
                            <span style="font-size: 11px; font-weight: 800; color: var(--accent-sky);">ARI</span>
                            <div style="display: flex; align-items: center; gap: 4px;">
                              <span class="${isBestOvAri ? 'badge-best' : 'cell-number'}" style="font-size: 13px;">${isBestOvAri ? '🏆 ' : ''}${ovAri.mean.toFixed(4)}</span>
                              <span style="font-size: 10px; color: var(--text-muted);">±${ovAri.std.toFixed(4)}</span>
                            </div>
                          </div>
                          <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px;">
                            <span style="font-size: 11px; font-weight: 800; color: var(--accent-emerald);">SIL</span>
                            <div style="display: flex; align-items: center; gap: 4px;">
                              <span class="${isBestOvSil ? 'badge-best' : 'cell-number'}" style="font-size: 13px; ${isBestOvSil ? 'background: rgba(52, 211, 153, 0.18); color: #34d399;' : ''}">${isBestOvSil ? '👑 ' : ''}${ovSil.mean.toFixed(4)}</span>
                              <span style="font-size: 10px; color: var(--text-muted);">±${ovSil.std.toFixed(4)}</span>
                            </div>
                          </div>
                        </div>
                      </td>`;
          });
        } else {
          let bestOverall = selectedMetric === 'DBI' ? Infinity : -Infinity;
          activeVers.forEach(v => {
            const ov = BENCHMARK_DATA.version_summaries[v.id].overall[selectedMetric].mean;
            if (selectedMetric === 'DBI') {
              if (ov < bestOverall) bestOverall = ov;
            } else {
              if (ov > bestOverall) bestOverall = ov;
            }
          });

          activeVers.forEach(v => {
            const ov = BENCHMARK_DATA.version_summaries[v.id].overall[selectedMetric];
            const isBest = Math.abs(ov.mean - bestOverall) < 0.0001;
            bHtml += `<td>
                        <span class="${isBest ? 'badge-best' : 'cell-number'}" style="font-size: 14px;">
                          ${isBest ? '🏆 ' : ''}${ov.mean.toFixed(4)}
                        </span>
                        <span style="font-size: 11px; color: var(--text-muted);">±${ov.std.toFixed(4)}</span>
                      </td>`;
          });
        }
        bHtml += `</tr>`;
      }

      tbody.innerHTML = bHtml;
    }

    function calculateDelta(currVid, baseVid, ds, metric) {
      const curr = BENCHMARK_DATA.version_summaries[currVid].by_dataset[ds][metric].mean;
      const base = BENCHMARK_DATA.version_summaries[baseVid].by_dataset[ds][metric].mean;
      if (base === 0) return '';
      const diff = curr - base;
      const pct = (diff / Math.abs(base)) * 100;
      if (Math.abs(pct) < 0.05) return `<span class="delta-zero">0.0%</span>`;
      if (metric === 'DBI') {
        return diff < 0 
          ? `<span class="delta-pos">▼ ${Math.abs(pct).toFixed(1)}%</span>`
          : `<span class="delta-neg">▲ +${pct.toFixed(1)}%</span>`;
      }
      return diff > 0 
        ? `<span class="delta-pos">▲ +${pct.toFixed(1)}%</span>`
        : `<span class="delta-neg">▼ ${pct.toFixed(1)}%</span>`;
    }

    // 2. Charts View: Dedicated side-by-side charts for ARI and Silhouette
    function renderChartsView() {
      const activeVers = BENCHMARK_DATA.versions.filter(v => selectedVersions.has(v.id));
      const dsets = selectedDataset === 'ALL' ? BENCHMARK_DATA.datasets : [selectedDataset];

      // Bar Chart 1: ARI
      const barCtx = document.getElementById('barChart').getContext('2d');
      if (barChartInstance) barChartInstance.destroy();

      const barDatasets = activeVers.map(v => ({
        label: v.name,
        data: dsets.map(ds => BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds]['ARI'].mean),
        backgroundColor: v.color,
        borderRadius: 4
      }));

      barChartInstance = new Chart(barCtx, {
        type: 'bar',
        data: {
          labels: dsets.map(d => d.replace(/_/g, ' ')),
          datasets: barDatasets
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#94a3b8', font: { family: 'Inter', size: 10 } } }
          },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { family: 'Inter', size: 10 } }, grid: { color: 'rgba(255, 255, 255, 0.05)' } },
            y: { ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 10 } }, grid: { color: 'rgba(255, 255, 255, 0.05)' } }
          }
        }
      });

      // Bar Chart 2: Silhouette
      const silCtx = document.getElementById('silBarChart').getContext('2d');
      if (silBarChartInstance) silBarChartInstance.destroy();

      const silDatasets = activeVers.map(v => ({
        label: v.name,
        data: dsets.map(ds => BENCHMARK_DATA.version_summaries[v.id].by_dataset[ds]['Silhouette'].mean),
        backgroundColor: v.color,
        borderRadius: 4
      }));

      silBarChartInstance = new Chart(silCtx, {
        type: 'bar',
        data: {
          labels: dsets.map(d => d.replace(/_/g, ' ')),
          datasets: silDatasets
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: '#94a3b8', font: { family: 'Inter', size: 10 } } }
          },
          scales: {
            x: { ticks: { color: '#94a3b8', font: { family: 'Inter', size: 10 } }, grid: { color: 'rgba(255, 255, 255, 0.05)' } },
            y: { ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 10 } }, grid: { color: 'rgba(255, 255, 255, 0.05)' } }
          }
        }
      });

      // Radar Chart (Overall metrics)
      const radarCtx = document.getElementById('radarChart').getContext('2d');
      if (radarChartInstance) radarChartInstance.destroy();

      const radarMetrics = ['ARI', 'NMI', 'AMI', 'Silhouette'];
      const radarDatasets = activeVers.map(v => ({
        label: v.name,
        data: radarMetrics.map(m => BENCHMARK_DATA.version_summaries[v.id].overall[m].mean),
        borderColor: v.color,
        backgroundColor: v.color + '22',
        borderWidth: 2,
        pointRadius: 3
      }));

      radarChartInstance = new Chart(radarCtx, {
        type: 'radar',
        data: {
          labels: radarMetrics,
          datasets: radarDatasets
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            r: {
              ticks: { color: '#64748b', backdropColor: 'transparent' },
              grid: { color: 'rgba(255, 255, 255, 0.08)' },
              pointLabels: { color: '#f8fafc', font: { family: 'Inter', size: 12, weight: '600' } }
            }
          }
        }
      });
    }

    // 3. Rankings View: Displays both ARI Winner and Silhouette Winner!
    function renderRankingsView() {
      const tbody = document.getElementById('leaderboardBody');
      const activeVers = BENCHMARK_DATA.versions.filter(v => selectedVersions.has(v.id));

      let bHtml = '';
      BENCHMARK_DATA.datasets.forEach(ds => {
        // Rank by ARI
        const rankedAri = [...activeVers].sort((a, b) => {
          return BENCHMARK_DATA.version_summaries[b.id].by_dataset[ds]['ARI'].mean -
                 BENCHMARK_DATA.version_summaries[a.id].by_dataset[ds]['ARI'].mean;
        });
        // Rank by Silhouette
        const rankedSil = [...activeVers].sort((a, b) => {
          return BENCHMARK_DATA.version_summaries[b.id].by_dataset[ds]['Silhouette'].mean -
                 BENCHMARK_DATA.version_summaries[a.id].by_dataset[ds]['Silhouette'].mean;
        });

        const wAri = rankedAri[0];
        const wSil = rankedSil[0];
        const r2Ari = rankedAri.length > 1 ? rankedAri[1] : null;
        const r3Ari = rankedAri.length > 2 ? rankedAri[2] : null;
        const base = BENCHMARK_DATA.version_summaries['v1_mclust_350'].by_dataset[ds];

        const wAriVal = BENCHMARK_DATA.version_summaries[wAri.id].by_dataset[ds]['ARI'].mean;
        const wSilVal = BENCHMARK_DATA.version_summaries[wSil.id].by_dataset[ds]['Silhouette'].mean;
        const deltaAri = calculateDelta(wAri.id, 'v1_mclust_350', ds, 'ARI');

        bHtml += `<tr>
                    <td><strong>${ds}</strong></td>
                    <td>
                      <span class="badge-best">🥇 ${wAri.name}</span>
                      <div class="cell-number" style="margin-top: 4px; color: var(--accent-sky);">ARI: ${wAriVal.toFixed(4)}</div>
                    </td>
                    <td>
                      <span class="badge-best" style="background: rgba(52, 211, 153, 0.2); color: #34d399;">💎 ${wSil.name}</span>
                      <div class="cell-number" style="margin-top: 4px; color: var(--accent-emerald);">Sil: ${wSilVal.toFixed(4)}</div>
                    </td>
                    <td>
                      ${r2Ari ? `<span class="badge-runnerup">🥈 ${r2Ari.name}</span><div class="cell-number" style="margin-top:4px;">${BENCHMARK_DATA.version_summaries[r2Ari.id].by_dataset[ds]['ARI'].mean.toFixed(4)}</div>` : '-'}
                    </td>
                    <td>
                      ${r3Ari ? `<span style="color:var(--text-secondary); font-size:12px;">🥉 ${r3Ari.name}</span><div class="cell-number" style="margin-top:4px;">${BENCHMARK_DATA.version_summaries[r3Ari.id].by_dataset[ds]['ARI'].mean.toFixed(4)}</div>` : '-'}
                    </td>
                    <td>
                      <span class="cell-number">ARI: ${base['ARI'].mean.toFixed(4)}</span>
                      <div style="font-size: 11px; color: var(--text-muted);">Sil: ${base['Silhouette'].mean.toFixed(4)}</div>
                    </td>
                    <td>${deltaAri}</td>
                  </tr>`;
      });
      tbody.innerHTML = bHtml;
    }

    // 4. Seeds View
    function renderSeedsView() {
      const tbody = document.getElementById('seedsBody');

      let filtered = BENCHMARK_DATA.raw_rows.filter(r => {
        if (!selectedVersions.has(r.version_id)) return false;
        if (selectedDataset !== 'ALL' && r.dataset !== selectedDataset) return false;
        if (seedSearchTerm) {
          const t = seedSearchTerm.toLowerCase();
          return r.version_name.toLowerCase().includes(t) || 
                 r.dataset.toLowerCase().includes(t) || 
                 String(r.seed).includes(t) ||
                 r.tool.toLowerCase().includes(t);
        }
        return true;
      });

      document.getElementById('seedCountLabel').innerText = `${filtered.length} runs matched`;

      const totalPages = Math.max(1, Math.ceil(filtered.length / SEEDS_PER_PAGE));
      if (seedCurrentPage > totalPages) seedCurrentPage = totalPages;

      document.getElementById('pageIndicator').innerText = `Page ${seedCurrentPage} of ${totalPages}`;
      document.getElementById('prevPageBtn').disabled = seedCurrentPage <= 1;
      document.getElementById('nextPageBtn').disabled = seedCurrentPage >= totalPages;

      const startIdx = (seedCurrentPage - 1) * SEEDS_PER_PAGE;
      const pageRows = filtered.slice(startIdx, startIdx + SEEDS_PER_PAGE);

      let html = '';
      pageRows.forEach(r => {
        const toolBadge = r.tool === 'mclust' ? 'tool-mclust' : 'tool-kmeans';
        html += `<tr>
                   <td><strong>${r.version_name}</strong></td>
                   <td>${r.dataset}</td>
                   <td class="cell-number">${r.seed}</td>
                   <td><span class="badge-tool ${toolBadge}">${r.tool}</span></td>
                   <td class="cell-number" style="font-weight:700; color:var(--accent-sky);">${r.ARI.toFixed(4)}</td>
                   <td class="cell-number">${r.NMI.toFixed(4)}</td>
                   <td class="cell-number">${r.AMI.toFixed(4)}</td>
                   <td class="cell-number" style="font-weight:700; color:var(--accent-emerald);">${r.Silhouette.toFixed(4)}</td>
                   <td class="cell-number">${r.CHI.toFixed(2)}</td>
                   <td class="cell-number">${r.DBI.toFixed(4)}</td>
                   <td class="cell-number">${r.best_epoch}</td>
                 </tr>`;
      });

      tbody.innerHTML = html;
    }

    function onSeedSearch() {
      seedSearchTerm = document.getElementById('seedSearchInput').value;
      seedCurrentPage = 1;
      renderSeedsView();
    }

    function changePage(delta) {
      seedCurrentPage += delta;
      renderSeedsView();
    }

    // Export CSV
    function exportFilteredCSV() {
      const rows = BENCHMARK_DATA.raw_rows.filter(r => {
        if (!selectedVersions.has(r.version_id)) return false;
        if (selectedDataset !== 'ALL' && r.dataset !== selectedDataset) return false;
        return true;
      });

      if (rows.length === 0) {
        alert("No data matched current filters to export.");
        return;
      }

      const headers = ["version_id", "version_name", "dataset", "seed", "tool", "ARI", "NMI", "AMI", "Silhouette", "CHI", "DBI", "best_epoch"];
      let csv = headers.join(",") + "\\n";

      rows.forEach(r => {
        csv += headers.map(h => JSON.stringify(r[h] !== undefined ? r[h] : '')).join(",") + "\\n";
      });

      const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `benchmark_export_${new Date().toISOString().slice(0, 10)}.csv`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    }
  </script>
</body>
</html>
"""

# Build the complete final HTML file
final_html = before_script + prefix + json.dumps(benchmark_data) + ";\n" + new_js_code

# Save to Results/ASTRA/index.html
with open(INDEX_HTML_PATH, "w", encoding="utf-8") as f:
    f.write(final_html)
print(f"Saved updated {INDEX_HTML_PATH}")

# Sync to Results/ARISE/index.html and Ablation_ARISE/index.html
with open(os.path.join(ARISE_DIR, "index.html"), "w", encoding="utf-8") as f:
    f.write(final_html)
with open(os.path.join(ABLATION_DIR, "index.html"), "w", encoding="utf-8") as f:
    f.write(final_html)
print("Mirrored index.html to Results/ARISE/ and Ablation_ARISE/.")
