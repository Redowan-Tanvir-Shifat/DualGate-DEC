import pandas as pd
import numpy as np

df_base = pd.read_csv('ASTRA_Almost_Final/Astra_Results/ASTRA_v1_DEC_Gated_benchmark_results.csv')
base_mean = df_base.groupby('dataset')['ARI'].mean()
base_nmi = df_base.groupby('dataset')['NMI'].mean()
base_sil = df_base.groupby('dataset')['Silhouette'].mean()

pipelines = {
    'Pipeline A': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineA_Surgical_Benchmark.csv',
    'Pipeline B': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineB_MultiOmics_Benchmark.csv',
    'Pipeline C': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineC_GrandSlam_Benchmark.csv',
    'Pipeline D': 'ASTRA_Almost_Final/Astra_Results/ASTRA_PipelineD_BioProfile_Benchmark.csv'
}

print("=== ARI DELTAS (Pipeline - Base) for KMeans ===")
for p_name, path in pipelines.items():
    df = pd.read_csv(path)
    df_km = df[df['Tool'] == 'kmeans'].set_index('Dataset')
    print(f"\n--- {p_name} ---")
    for d in base_mean.index:
        val_str = df_km.loc[d, 'ARI']
        val = float(val_str.split('±')[0].strip())
        b_val = base_mean.loc[d]
        delta = val - b_val
        pct = (delta / b_val) * 100
        sign = "+" if delta >= 0 else ""
        print(f"  {d:25s}: Base={b_val:.4f} -> {p_name}={val:.4f} ({sign}{delta:.4f}, {sign}{pct:.1f}%)")

print("\n=== NMI DELTAS (Pipeline - Base) for KMeans ===")
for p_name, path in pipelines.items():
    df = pd.read_csv(path)
    df_km = df[df['Tool'] == 'kmeans'].set_index('Dataset')
    print(f"\n--- {p_name} ---")
    for d in base_nmi.index:
        val_str = df_km.loc[d, 'NMI']
        val = float(val_str.split('±')[0].strip())
        b_val = base_nmi.loc[d]
        delta = val - b_val
        pct = (delta / b_val) * 100
        sign = "+" if delta >= 0 else ""
        print(f"  {d:25s}: Base={b_val:.4f} -> {p_name}={val:.4f} ({sign}{delta:.4f}, {sign}{pct:.1f}%)")
