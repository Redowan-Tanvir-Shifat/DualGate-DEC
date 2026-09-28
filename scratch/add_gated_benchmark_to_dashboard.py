import os
import json
import shutil
import re
import pandas as pd
import numpy as np

# Base paths
BASE_DIR = r"c:\Tanvir Shifat\Research\Research_Study"
ASTRA_DIR = os.path.join(BASE_DIR, "Results", "ASTRA")
ARISE_DIR = os.path.join(BASE_DIR, "Results", "ARISE")
ABLATION_DIR = os.path.join(BASE_DIR, "Ablation_ARISE")

SOURCE_CSV = os.path.join(BASE_DIR, "ASTRA_Almost_Final", "Astra_Results", "ASTRA_v1_DEC_Gated_benchmark_results.csv")
TARGET_CSV_ASTRA = os.path.join(ASTRA_DIR, "ASTRA_v1_DEC_Gated_benchmark_results.csv")
TARGET_CSV_ARISE = os.path.join(ARISE_DIR, "ASTRA_v1_DEC_Gated_benchmark_results.csv")

# Copy CSVs
shutil.copy2(SOURCE_CSV, TARGET_CSV_ASTRA)
if os.path.exists(ARISE_DIR):
    shutil.copy2(SOURCE_CSV, TARGET_CSV_ARISE)
print(f"Copied CSV to {TARGET_CSV_ASTRA}")

# Read index.html
INDEX_PATH = os.path.join(ASTRA_DIR, "index.html")
with open(INDEX_PATH, "r", encoding="utf-8") as f:
    html_content = f.read()

prefix = "const BENCHMARK_DATA = "
start_idx = html_content.find(prefix)
if start_idx == -1:
    raise ValueError("Could not find BENCHMARK_DATA in index.html")

end_idx = html_content.find(";\n", start_idx)
json_str = html_content[start_idx + len(prefix):end_idx]
benchmark_data = json.loads(json_str)

existing_version_ids = [v["id"] for v in benchmark_data["versions"]]
print("Existing versions:", existing_version_ids)

CLUSTER_MAP = {
    "10x_human_lymph_node_A1": 10,
    "10x_human_lymph_node_D1": 11,
    "Mouse_Brain_E11_S1": 8,
    "Mouse_Brain_E13_S1": 12,
    "Mouse_Brain_E15_S1": 12,
    "Mouse_Brain_E18_S1": 14
}

METRIC_NAMES = ["ARI", "NMI", "AMI", "Silhouette", "CHI", "DBI"]

new_version_info = {
    "id": "v16_astra_v1_dec_gated",
    "name": "ASTRA-GF DEC (Gated Fusion)",
    "tool": "kmeans",
    "epochs": 400,
    "color": "#06b6d4", # Electric Cyan
    "tag": "ASTRA-GF Gated DEC (NEW ALL-TIME SOTA)",
    "description": "ASTRA-GF with hierarchical spot-adaptive gated attention (within-modality spatial gate + cross-modality gate) and Spatial Potts Consensus DEC — Achieves all-time record 0.4002 mean ARI & 0.2938 mean Silhouette across all 6 benchmark datasets",
    "csv_path": SOURCE_CSV
}

vid = new_version_info["id"]

# Remove previous instance if re-running
if vid in existing_version_ids:
    print(f"Version {vid} already in BENCHMARK_DATA, replacing...")
    benchmark_data["versions"] = [v for v in benchmark_data["versions"] if v["id"] != vid]
    benchmark_data["summaries"] = [s for s in benchmark_data["summaries"] if s["version_id"] != vid]
    benchmark_data["raw_rows"] = [r for r in benchmark_data["raw_rows"] if r["version_id"] != vid]
    if vid in benchmark_data["version_summaries"]:
        del benchmark_data["version_summaries"][vid]

# Load and compute stats
df = pd.read_csv(SOURCE_CSV)

version_meta = {
    "id": vid,
    "name": new_version_info["name"],
    "tool": new_version_info["tool"],
    "epochs": new_version_info["epochs"],
    "color": new_version_info["color"],
    "tag": new_version_info["tag"],
    "description": new_version_info["description"]
}
benchmark_data["versions"].append(version_meta)

by_dataset_dict = {}

for ds in benchmark_data["datasets"]:
    sub_df = df[df["dataset"] == ds]
    if len(sub_df) == 0:
        print(f"Warning: No rows for {ds}")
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
    summary_item = {
        "version_id": vid,
        "version_name": new_version_info["name"],
        "tool": new_version_info["tool"],
        "epochs": new_version_info["epochs"],
        "dataset": ds,
        "metrics": metrics_dict,
        "seeds": seeds_list
    }
    benchmark_data["summaries"].append(summary_item)

    k_clusters = CLUSTER_MAP.get(ds, 10)
    for _, row in sub_df.iterrows():
        raw_item = {
            "version_id": vid,
            "version_name": new_version_info["name"],
            "dataset": ds,
            "seed": int(row["seed"]),
            "tool": new_version_info["tool"],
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
        "std": round(float(np.std(all_vals, ddof=1)), 4)
    }

benchmark_data["version_summaries"][vid] = {
    "meta": version_meta,
    "by_dataset": by_dataset_dict,
    "overall": overall_dict
}

benchmark_data["raw_count"] = len(benchmark_data["raw_rows"])
n_versions = len(benchmark_data["versions"])
n_evals = benchmark_data["raw_count"]

print(f"New total versions: {n_versions}")
print(f"New total seed evaluations: {n_evals}")
print(f"Overall ARI: {overall_dict['ARI']['mean']} +/- {overall_dict['ARI']['std']}")
print(f"Overall Silhouette: {overall_dict['Silhouette']['mean']} +/- {overall_dict['Silhouette']['std']}")

# Update results_analysis.json
results_json_path = os.path.join(ASTRA_DIR, "results_analysis.json")
json_for_file = {
    "versions": benchmark_data["versions"],
    "datasets": benchmark_data["datasets"],
    "metrics": benchmark_data["metrics"],
    "summaries": benchmark_data["summaries"],
    "version_summaries": benchmark_data["version_summaries"],
    "raw_count": benchmark_data["raw_count"]
}
with open(results_json_path, "w", encoding="utf-8") as f:
    json.dump(json_for_file, f, indent=2)
print(f"Saved {results_json_path}")

# Synchronize ARISE results_analysis.json if exists
if os.path.exists(ARISE_DIR):
    arise_json_path = os.path.join(ARISE_DIR, "results_analysis.json")
    with open(arise_json_path, "w", encoding="utf-8") as f:
        json.dump(json_for_file, f, indent=2)
    print(f"Saved {arise_json_path}")

# Rebuild new HTML
new_json_str = json.dumps(benchmark_data)
new_html = html_content[:start_idx + len(prefix)] + new_json_str + html_content[end_idx:]

# Update title & pills
new_html = re.sub(
    r'<title>.*?</title>',
    f'<title>Spatial Multi-Omics Benchmark Suite • {n_versions} Versions (ARISE & ASTRA-GF DEC Gated Fusion)</title>',
    new_html
)

new_html = re.sub(
    r'<span class="stat-pill"><strong>\d+</strong> Versions</span>',
    f'<span class="stat-pill"><strong>{n_versions}</strong> Versions</span>',
    new_html
)

new_html = re.sub(
    r'<span class="stat-pill"><strong>\d+</strong> Seed Evaluations</span>',
    f'<span class="stat-pill"><strong>{n_evals}</strong> Seed Evaluations</span>',
    new_html
)

# Write to Results/ASTRA/index.html
with open(INDEX_PATH, "w", encoding="utf-8") as f:
    f.write(new_html)
print(f"Successfully updated {INDEX_PATH}")

# Synchronize Results/ARISE/index.html & Ablation_ARISE/index.html
if os.path.exists(ARISE_DIR):
    arise_index = os.path.join(ARISE_DIR, "index.html")
    with open(arise_index, "w", encoding="utf-8") as f:
        f.write(new_html)
    print(f"Synchronized {arise_index}")

if os.path.exists(ABLATION_DIR):
    ablation_index = os.path.join(ABLATION_DIR, "index.html")
    with open(ablation_index, "w", encoding="utf-8") as f:
        f.write(new_html)
    print(f"Synchronized {ablation_index}")

print("\n--- ALL BENCHMARK DASHBOARDS SUCCESSFULLY UPDATED ---")
