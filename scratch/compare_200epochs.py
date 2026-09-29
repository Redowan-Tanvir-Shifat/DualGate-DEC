import json
import re
import pandas as pd
import numpy as np

p_rob200 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_Robust_e200.ipynb'
p_base200 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_e200_with_output.ipynb'

p_rob400 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_Robust_With_Output.ipynb'
p_base400 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_With_Output.ipynb'

def extract_seed_results(nb_path):
    nb = json.load(open(nb_path, encoding='utf-8'))
    rows = []
    # Pattern: [Final Result] 10x_human_lymph_node_A1 | Seed 42 -> ARI: 0.3474 | NMI: 0.4251 | AMI: 0.4210 | Sil: 0.3919 | Best Ep: 400 [DEC-Potts]
    pat = re.compile(r'\[Final Result\]\s+([A-Za-z0-9_]+)\s+\|\s+Seed\s+(\d+)\s+->\s+ARI:\s+([0-9.]+)\s+\|\s+NMI:\s+([0-9.]+)\s+\|\s+AMI:\s+([0-9.]+)\s+\|\s+Sil:\s+([0-9.]+)\s+\|\s+Best Ep:\s+(\d+)\s+\[([^\]]+)\]')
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
                    'Silhouette': float(m[5]),
                    'best_epoch': int(m[6]),
                    'best_stage': m[7]
                })
    return pd.DataFrame(rows)

df_r200 = extract_seed_results(p_rob200)
df_b200 = extract_seed_results(p_base200)
df_r400 = extract_seed_results(p_rob400)
df_b400 = extract_seed_results(p_base400)

out_file = 'scratch/analysis_200epochs.txt'

with open(out_file, 'w', encoding='utf-8') as out:
    out.write("="*95 + "\n")
    out.write(" 200-EPOCH BENCHMARK ANALYSIS: BASE (200 ep) vs ROBUST (200 ep) vs 400-EPOCH BASELINE\n")
    out.write("="*95 + "\n\n")

    out.write(f"Rows extracted: Base200={len(df_b200)}, Robust200={len(df_r200)}, Base400={len(df_b400)}, Robust400={len(df_r400)}\n\n")

    # 1. Summary by Dataset for Base 200 vs Robust 200
    for label, df in [('BASE 200 EPOCHS', df_b200), ('ROBUST 200 EPOCHS', df_r200), ('BASE 400 EPOCHS', df_b400), ('ROBUST 400 EPOCHS', df_r400)]:
        out.write(f"############################################################\n {label}\n############################################################\n")
        if len(df) > 0:
            grp = df.groupby('dataset')['ARI'].agg(['count', 'mean', 'std', 'min', 'max', lambda x: x.max() - x.min()])
            grp.columns = ['Seeds', 'Mean_ARI', 'Std_ARI', 'Min_ARI', 'Max_ARI', 'Spread (Max-Min)']
            out.write(grp.to_string() + "\n")
            out.write(f"Grand Mean ARI: {grp['Mean_ARI'].mean():.4f} | Grand Avg Spread: {grp['Spread (Max-Min)'].mean():.4f}\n\n")

    # 2. Direct 4-Way Comparison Table
    if len(df_b200) > 0 and len(df_r200) > 0 and len(df_b400) > 0 and len(df_r400) > 0:
        out.write("="*95 + "\n")
        out.write(" 4-WAY DATASET MEAN ARI COMPARISON TABLE\n")
        out.write("="*95 + "\n")
        comp_mean = pd.DataFrame({
            'Base_400ep': df_b400.groupby('dataset')['ARI'].mean(),
            'Base_200ep': df_b200.groupby('dataset')['ARI'].mean(),
            'Robust_400ep': df_r400.groupby('dataset')['ARI'].mean(),
            'Robust_200ep': df_r200.groupby('dataset')['ARI'].mean()
        })
        comp_mean['Gain_Base(200-400)'] = comp_mean['Base_200ep'] - comp_mean['Base_400ep']
        comp_mean['Gain_Robust(200-400)'] = comp_mean['Robust_200ep'] - comp_mean['Robust_400ep']
        comp_mean['Robust_vs_Base_200'] = comp_mean['Robust_200ep'] - comp_mean['Base_200ep']
        out.write(comp_mean.to_string() + "\n\n")

        out.write("="*95 + "\n")
        out.write(" 4-WAY DATASET SPREAD (MAX - MIN) COMPARISON TABLE\n")
        out.write("="*95 + "\n")
        comp_spr = pd.DataFrame({
            'Spread_Base_400': df_b400.groupby('dataset')['ARI'].apply(lambda x: x.max() - x.min()),
            'Spread_Base_200': df_b200.groupby('dataset')['ARI'].apply(lambda x: x.max() - x.min()),
            'Spread_Rob_400': df_r400.groupby('dataset')['ARI'].apply(lambda x: x.max() - x.min()),
            'Spread_Rob_200': df_r200.groupby('dataset')['ARI'].apply(lambda x: x.max() - x.min())
        })
        comp_spr['Spread_Change_Base'] = comp_spr['Spread_Base_200'] - comp_spr['Spread_Base_400']
        comp_spr['Spread_Change_Rob'] = comp_spr['Spread_Rob_200'] - comp_spr['Spread_Rob_400']
        out.write(comp_spr.to_string() + "\n\n")

    # 3. Seed-by-Seed Details for Base 200 vs Robust 200
    if len(df_b200) > 0 and len(df_r200) > 0:
        merged_200 = pd.merge(df_b200, df_r200, on=['dataset', 'seed'], suffixes=('_Base200', '_Rob200'))
        merged_200['ARI_Diff(Rob-Base)'] = merged_200['ARI_Rob200'] - merged_200['ARI_Base200']
        out.write("="*95 + "\n")
        out.write(" PER-DATASET SEED-BY-SEED DETAILS: BASE 200 vs ROBUST 200\n")
        out.write("="*95 + "\n")
        for d in merged_200['dataset'].unique():
            out.write(f"\n--- {d} ---\n")
            sub = merged_200[merged_200['dataset'] == d][['seed', 'ARI_Base200', 'ARI_Rob200', 'ARI_Diff(Rob-Base)', 'Silhouette_Base200', 'Silhouette_Rob200', 'best_epoch_Base200', 'best_epoch_Rob200']]
            out.write(sub.to_string(index=False) + "\n")

    # 4. Extract Cell 11 summaries from both 200-epoch notebooks
    out.write("\n" + "="*95 + "\n")
    out.write(" CELL 11 LINEARITY DIAGNOSTICS TEXT FROM NOTEBOOKS\n")
    out.write("="*95 + "\n")
    for name, nb in [('BASE 200 NOTEBOOK CELL 11', json.load(open(p_base200, encoding='utf-8'))), ('ROBUST 200 NOTEBOOK CELL 11', json.load(open(p_rob200, encoding='utf-8')))]:
        out.write(f"\n>>> {name} <<<\n")
        c11 = nb['cells'][11]
        for o in c11.get('outputs', []):
            if 'text' in o:
                out.write(''.join(o['text']) + "\n")

print(f"Written analysis to {out_file}")
