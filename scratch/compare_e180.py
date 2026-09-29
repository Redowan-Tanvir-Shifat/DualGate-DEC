import json
import re
import pandas as pd
import numpy as np

p_e180 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_e180_with_output.ipynb'
p_e200 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_e200_with_output.ipynb'
p_e400 = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_With_Output.ipynb'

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

df_e180 = extract_metrics(p_e180)
df_e200 = extract_metrics(p_e200)
df_e400 = extract_metrics(p_e400)

out_file = 'scratch/analysis_e180.txt'

with open(out_file, 'w', encoding='utf-8') as out:
    out.write("="*95 + "\n")
    out.write(" COMPREHENSIVE BENCHMARK ANALYSIS: 180 EPOCHS (80 pretrain + 100 train)\n")
    out.write(" vs. 200 EPOCHS (125 pretrain + 75 train) vs. 400 EPOCHS (250 pretrain + 150 train)\n")
    out.write("="*95 + "\n\n")

    out.write(f"Rows extracted: e180={len(df_e180)}, e200={len(df_e200)}, e400={len(df_e400)}\n\n")

    # 1. Summary of e180
    out.write("############################################################\n ASTRA GATED FUSION (180 EPOCHS: 80 Pretrain + 100 DEC)\n############################################################\n")
    grp_180 = df_e180.groupby('dataset')['ARI'].agg(['count', 'mean', 'std', 'min', 'max', lambda x: x.max() - x.min()])
    grp_180.columns = ['Seeds', 'Mean_ARI', 'Std_ARI', 'Min_ARI', 'Max_ARI', 'Spread (Max-Min)']
    out.write(grp_180.to_string() + "\n")
    out.write(f"\nGrand Mean ARI (180 ep): {grp_180['Mean_ARI'].mean():.4f}\n")
    out.write(f"Grand Mean Std (180 ep): {grp_180['Std_ARI'].mean():.4f}\n")
    out.write(f"Grand Avg Spread (180 ep): {grp_180['Spread (Max-Min)'].mean():.4f}\n\n")

    # 2. Direct 3-Way Comparison Table (e400 vs e200 vs e180)
    out.write("="*95 + "\n")
    out.write(" 3-WAY COMPARISON TABLE: MEAN ARI ACROSS DATASETS\n")
    out.write("="*95 + "\n")
    comp_mean = pd.DataFrame({
        '400_Epochs (250+150)': df_e400.groupby('dataset')['ARI'].mean(),
        '200_Epochs (125+75)': df_e200.groupby('dataset')['ARI'].mean(),
        '180_Epochs (80+100)': df_e180.groupby('dataset')['ARI'].mean()
    })
    comp_mean['Diff(180 - 400)'] = comp_mean['180_Epochs (80+100)'] - comp_mean['400_Epochs (250+150)']
    comp_mean['Diff(180 - 200)'] = comp_mean['180_Epochs (80+100)'] - comp_mean['200_Epochs (125+75)']
    out.write(comp_mean.to_string() + "\n\n")

    # 3. Direct 3-Way Spread Comparison Table (e400 vs e200 vs e180)
    out.write("="*95 + "\n")
    out.write(" 3-WAY SPREAD (MAX - MIN) COMPARISON TABLE\n")
    out.write("="*95 + "\n")
    comp_spr = pd.DataFrame({
        'Spread_400ep': df_e400.groupby('dataset')['ARI'].apply(lambda x: x.max() - x.min()),
        'Spread_200ep': df_e200.groupby('dataset')['ARI'].apply(lambda x: x.max() - x.min()),
        'Spread_180ep': df_e180.groupby('dataset')['ARI'].apply(lambda x: x.max() - x.min())
    })
    comp_spr['Spread_Reduction(400 - 180)'] = comp_spr['Spread_400ep'] - comp_spr['Spread_180ep']
    out.write(comp_spr.to_string() + "\n\n")

    # 4. Standard Deviation Comparison
    out.write("="*95 + "\n")
    out.write(" 3-WAY STANDARD DEVIATION (STD) COMPARISON TABLE\n")
    out.write("="*95 + "\n")
    comp_std = pd.DataFrame({
        'Std_400ep': df_e400.groupby('dataset')['ARI'].std(),
        'Std_200ep': df_e200.groupby('dataset')['ARI'].std(),
        'Std_180ep': df_e180.groupby('dataset')['ARI'].std()
    })
    out.write(comp_std.to_string() + "\n\n")

    # 5. Seed-by-seed comparison for e180
    out.write("="*95 + "\n")
    out.write(" SEED-BY-SEED RESULTS FOR 180 EPOCHS\n")
    out.write("="*95 + "\n")
    piv_ari = df_e180.pivot(index='seed', columns='dataset', values='ARI')
    out.write(piv_ari.to_string() + "\n\n")

    # 6. Extract Cell 11 Linearity Text
    out.write("="*95 + "\n")
    out.write(" CELL 11 LINEARITY DIAGNOSTICS TEXT FROM 180-EPOCH NOTEBOOK\n")
    out.write("="*95 + "\n")
    nb_e180 = json.load(open(p_e180, encoding='utf-8'))
    for o in nb_e180['cells'][11].get('outputs', []):
        if 'text' in o:
            out.write(''.join(o['text']) + "\n")

print(f"Summary written to {out_file}")
