import json
import re
import pandas as pd
import numpy as np

def extract_metrics(nb_path):
    nb = json.load(open(nb_path, encoding='utf-8'))
    rows = []
    pat = re.compile(r'\[Final Result\]\s+([A-Za-z0-9_]+)\s+\|\s+Seed\s+(\d+)\s+->\s+ARI:\s+([0-9.]+)\s+\|\s+NMI:\s+([0-9.]+)\s+\|\s+AMI:\s+([0-9.]+)\s+\|\s+Sil:\s+([0-9.]+)')
    c8 = nb['cells'][8]
    for o in c8.get('outputs', []):
        if 'text' in o:
            for m in pat.findall(''.join(o['text'])):
                rows.append({
                    'dataset': m[0],
                    'seed': int(m[1]),
                    'ARI': float(m[2]),
                    'NMI': float(m[3]),
                    'AMI': float(m[4]),
                    'Silhouette': float(m[5])
                })
    return pd.DataFrame(rows)

p_all = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_e180_with_output.ipynb'
p_no1 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_e180_without_Seed_1.ipynb'

df_all = extract_metrics(p_all)
df_no1 = extract_metrics(p_no1)

print(f"Total rows: df_all={len(df_all)}, df_no1={len(df_no1)}")

out_file = 'scratch/seed1_comparison_report.txt'
with open(out_file, 'w', encoding='utf-8') as out:
    out.write("="*95 + "\n")
    out.write(" COMPARATIVE ANALYSIS: 180 EPOCHS WITH ALL 10 SEEDS vs. WITHOUT SEED 1 (9 SEEDS)\n")
    out.write("="*95 + "\n\n")

    # Seeds in each
    seeds_all = sorted(df_all['seed'].unique().tolist())
    seeds_no1 = sorted(df_no1['seed'].unique().tolist())
    out.write(f"Seeds in df_all: {seeds_all}\n")
    out.write(f"Seeds in df_no1: {seeds_no1}\n\n")

    # 1. Dataset by dataset Seed 1 values and stats
    out.write("#"*80 + "\n")
    out.write(" SEED 1 PERFORMANCE VS REST OF THE SEEDS IN THE 10-SEED RUN\n")
    out.write("#"*80 + "\n")
    datasets = df_all['dataset'].unique()
    
    for ds in datasets:
        sub_all = df_all[df_all['dataset'] == ds]
        s1_val = sub_all[sub_all['seed'] == 1]['ARI'].values[0] if len(sub_all[sub_all['seed'] == 1]) > 0 else np.nan
        other_vals = sub_all[sub_all['seed'] != 1]['ARI']
        mean_all = sub_all['ARI'].mean()
        mean_others = other_vals.mean()
        std_all = sub_all['ARI'].std()
        std_others = other_vals.std()
        min_all = sub_all['ARI'].min()
        max_all = sub_all['ARI'].max()
        spread_all = max_all - min_all
        spread_others = other_vals.max() - other_vals.min()
        
        out.write(f"Dataset: {ds}\n")
        out.write(f"  Seed 1 ARI: {s1_val:.4f}\n")
        out.write(f"  All 10 Seeds   -> Mean: {mean_all:.4f} | Std: {std_all:.4f} | Min: {min_all:.4f} | Max: {max_all:.4f} | Spread: {spread_all:.4f}\n")
        out.write(f"  Excl Seed 1    -> Mean: {mean_others:.4f} | Std: {std_others:.4f} | Min: {other_vals.min():.4f} | Max: {other_vals.max():.4f} | Spread: {spread_others:.4f}\n")
        out.write(f"  Delta on Mean: {mean_others - mean_all:+.4f} | Delta on Std: {std_others - std_all:+.4f} | Delta on Spread: {spread_others - spread_all:+.4f}\n\n")

    # 2. Side-by-side Table between the actual df_all and actual df_no1 notebook runs
    out.write("="*95 + "\n")
    out.write(" DIRECT RUN COMPARISON: WITH SEED 1 (10 seeds) vs WITHOUT SEED 1 RUN (9 seeds)\n")
    out.write("="*95 + "\n")
    
    grp_all = df_all.groupby('dataset')['ARI'].agg(['count', 'mean', 'std', 'min', 'max', lambda x: x.max() - x.min()])
    grp_all.columns = ['N_all', 'Mean_all', 'Std_all', 'Min_all', 'Max_all', 'Spread_all']
    
    grp_no1 = df_no1.groupby('dataset')['ARI'].agg(['count', 'mean', 'std', 'min', 'max', lambda x: x.max() - x.min()])
    grp_no1.columns = ['N_no1', 'Mean_no1', 'Std_no1', 'Min_no1', 'Max_no1', 'Spread_no1']
    
    merged = pd.concat([grp_all, grp_no1], axis=1)
    merged['Mean_Diff (no1 - all)'] = merged['Mean_no1'] - merged['Mean_all']
    merged['Std_Diff (no1 - all)'] = merged['Std_no1'] - merged['Std_all']
    merged['Spread_Diff (no1 - all)'] = merged['Spread_no1'] - merged['Spread_all']
    
    out.write(merged[['Mean_all', 'Mean_no1', 'Mean_Diff (no1 - all)', 'Std_all', 'Std_no1', 'Std_Diff (no1 - all)', 'Spread_all', 'Spread_no1', 'Spread_Diff (no1 - all)']].to_string() + "\n\n")

    out.write(f"Grand Mean ARI: All={df_all.groupby('dataset')['ARI'].mean().mean():.4f} vs No1={df_no1.groupby('dataset')['ARI'].mean().mean():.4f} (Diff: {df_no1.groupby('dataset')['ARI'].mean().mean() - df_all.groupby('dataset')['ARI'].mean().mean():+.4f})\n")
    out.write(f"Grand Mean Std: All={df_all.groupby('dataset')['ARI'].std().mean():.4f} vs No1={df_no1.groupby('dataset')['ARI'].std().mean():.4f} (Diff: {df_no1.groupby('dataset')['ARI'].std().mean() - df_all.groupby('dataset')['ARI'].std().mean():+.4f})\n")
    out.write(f"Grand Avg Spread: All={grp_all['Spread_all'].mean():.4f} vs No1={grp_no1['Spread_no1'].mean():.4f} (Diff: {grp_no1['Spread_no1'].mean() - grp_all['Spread_all'].mean():+.4f})\n\n")

    # 3. Check reproducibility of other seeds across both runs
    out.write("="*95 + "\n")
    out.write(" CHECKING IDENTICAL SEEDS ACROSS BOTH NOTEBOOK RUNS\n")
    out.write("="*95 + "\n")
    df_merged_seeds = pd.merge(df_all, df_no1, on=['dataset', 'seed'], suffixes=('_run1', '_run2'))
    df_merged_seeds['ARI_diff'] = df_merged_seeds['ARI_run2'] - df_merged_seeds['ARI_run1']
    max_diff = df_merged_seeds['ARI_diff'].abs().max()
    out.write(f"Max absolute ARI difference for common seeds between runs: {max_diff:.6f}\n")
    if max_diff > 1e-5:
        out.write("Differences found between common seeds:\n")
        out.write(df_merged_seeds[df_merged_seeds['ARI_diff'].abs() > 1e-4][['dataset', 'seed', 'ARI_run1', 'ARI_run2', 'ARI_diff']].to_string() + "\n")
    else:
        out.write("All common seeds produced EXACTLY identical outputs across both notebook runs!\n")

print(f"Report written to {out_file}")
