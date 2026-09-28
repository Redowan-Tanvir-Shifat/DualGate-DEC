import pandas as pd
import numpy as np

csv_path = r'c:\Tanvir Shifat\Research\Research_Study\ASTRA_Almost_Final\Astra_Results\ASTRA_v1_DEC_Gated_benchmark_results.csv'
df = pd.read_csv(csv_path)

print("Rows:", len(df))
print("Datasets:", df['dataset'].unique().tolist())
print("Seeds:", df['seed'].unique().tolist())
print("Tool:", df['tool'].unique().tolist())

print("\n--- By Dataset ---")
for ds, g in df.groupby('dataset', sort=False):
    print(f"{ds:25s} | ARI: {g['ARI'].mean():.4f} +/- {g['ARI'].std():.4f} | NMI: {g['NMI'].mean():.4f} | Sil: {g['Silhouette'].mean():.4f} | Stage: {g['best_stage'].iloc[0]} @ Ep {g['best_epoch'].mean():.1f}")

print("\n--- Overall ---")
for m in ['ARI', 'NMI', 'AMI', 'Silhouette', 'CHI', 'DBI']:
    print(f"{m:12s}: {df[m].mean():.4f} +/- {df[m].std():.4f}")
