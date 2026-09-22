import pandas as pd
import numpy as np

# Mock results across 3 seeds for 2 datasets
mock_results = []
datasets = ["10x_human_lymph_node_A1", "Mouse_Brain_E11_S1"]
seeds = [42, 1234, 2024]
metrics_to_report = ['ARI', 'NMI', 'AMI', 'Homogeneity', 'V-Measure', 'FMI', 'Silhouette', 'CHI', 'DBI']

for d in datasets:
    for s in seeds:
        mock_results.append({
            'dataset': d,
            'seed': s,
            'tool': 'kmeans',
            'ARI': 0.35 + np.random.randn() * 0.02,
            'NMI': 0.42 + np.random.randn() * 0.015,
            'AMI': 0.41 + np.random.randn() * 0.015,
            'Homogeneity': 0.44 + np.random.randn() * 0.01,
            'V-Measure': 0.42 + np.random.randn() * 0.015,
            'FMI': 0.38 + np.random.randn() * 0.02,
            'Silhouette': 0.28 + np.random.randn() * 0.01,
            'CHI': 450.0 + np.random.randn() * 10.0,
            'DBI': 1.45 + np.random.randn() * 0.03,
            'best_epoch': 285,
            'best_stage': 'DEC-Potts'
        })
    
    # Dataset Summary printout
    dataset_rows = [r for r in mock_results if r['dataset'] == d]
    df_d = pd.DataFrame(dataset_rows)

    print(f"\n{'='*80}")
    print(f" DATASET BENCHMARK SUMMARY (Mean ± Std over {len(seeds)} Seeds): {d}")
    print(f"{'='*80}")
    for m in metrics_to_report:
        if m in df_d.columns:
            m_mean = df_d[m].mean()
            m_std = df_d[m].std()
            print(f"  • {m:<14}: {m_mean:8.4f} ± {m_std:7.4f}")
    print(f"{'='*80}\n")

# Universal Summary Table printout
df_results = pd.DataFrame(mock_results)
summary_records = []
for d_name, group in df_results.groupby('dataset', sort=False):
    rec = {'Dataset': d_name, 'Seeds': len(group)}
    for m in metrics_to_report:
        if m in group.columns:
            rec[f"{m} (Mean ± Std)"] = f"{group[m].mean():.4f} ± {group[m].std():.4f}"
    summary_records.append(rec)

summary_df = pd.DataFrame(summary_records)
print("=== FINAL UNIVERSAL BENCHMARK SUMMARY (Mean ± Std across all Datasets) ===")
print(summary_df.to_string(index=False))
