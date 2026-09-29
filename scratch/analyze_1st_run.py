import json
import pandas as pd
import numpy as np
import io
import sys

# Configure UTF-8 stdout
sys.stdout.reconfigure(encoding='utf-8')

target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

c9 = nb['cells'][9]

# Extract all per-seed results from stream output
rows = []
for out in c9.get('outputs', []):
    if out.get('output_type') == 'stream':
        text = ''.join(out.get('text', []))
        for line in text.splitlines():
            # Format: [Final Result] Dataset | Seed X -> ARI: 0.xxx | NMI: ... | AMI: ... | Sil: ...
            if '[Final Result]' in line:
                # parse line
                # e.g.: [Final Result] 10x_human_lymph_node_A1 | Seed 42 -> ARI: 0.3341 | NMI: 0.4496 | AMI: 0.4452 | Sil: 0.3697 | Best Ep: 145 [DEC-Potts]
                parts = line.split('|')
                d_name = parts[0].replace('[Final Result]', '').strip()
                seed_part = parts[1].replace('Seed', '').strip()
                seed_val = int(seed_part.split('->')[0].strip())
                metrics_part = line.split('->')[1]
                
                # Extract metrics
                m_dict = {'dataset': d_name, 'seed': seed_val}
                for item in metrics_part.split('|'):
                    item = item.strip()
                    if ':' in item:
                        k, v = item.split(':')
                        k = k.strip()
                        v = v.split('[')[0].strip()
                        try:
                            m_dict[k] = float(v)
                        except:
                            m_dict[k] = v
                rows.append(m_dict)

df = pd.DataFrame(rows)
print(f"Total per-seed results parsed: {len(df)} rows across {df['dataset'].nunique()} datasets.\n")

# Compare with/without Seed 1
print("="*90)
print(f"{'DATASET':<25} | {'10 SEEDS (ALL)':<25} | {'9 SEEDS (WITHOUT SEED 1)':<25} | {'SEED 1 VAL'}")
print(f"{'':<25} | {'ARI Mean ± Std':<25} | {'ARI Mean ± Std':<25} | {'ARI'}")
print("="*90)

datasets = df['dataset'].unique()
for d in datasets:
    sub10 = df[df['dataset'] == d]
    sub9 = df[(df['dataset'] == d) & (df['seed'] != 1)]
    s1_row = df[(df['dataset'] == d) & (df['seed'] == 1)]
    s1_ari = s1_row['ARI'].values[0] if len(s1_row) > 0 else np.nan
    
    mean10, std10 = sub10['ARI'].mean(), sub10['ARI'].std()
    mean9, std9 = sub9['ARI'].mean(), sub9['ARI'].std()
    
    print(f"{d:<25} | {mean10:.4f} ± {std10:.4f}{'':<10} | {mean9:.4f} ± {std9:.4f}{'':<10} | {s1_ari:.4f}")

print("="*90)

# Check average across all datasets
print("\nOVERALL BENCHMARK AVERAGE ACROSS ALL 6 DATASETS:")
m10_all = df.groupby('dataset')['ARI'].mean().mean()
s10_all = df.groupby('dataset')['ARI'].std().mean()
df9 = df[df['seed'] != 1]
m9_all = df9.groupby('dataset')['ARI'].mean().mean()
s9_all = df9.groupby('dataset')['ARI'].std().mean()
print(f"  • With 10 Seeds (including Seed 1) : Overall Mean ARI = {m10_all:.4f} (Avg Std = {s10_all:.4f})")
print(f"  • With 9 Seeds  (excluding Seed 1) : Overall Mean ARI = {m9_all:.4f} (Avg Std = {s9_all:.4f})")
print(f"  • Delta: Mean ARI change = {m9_all - m10_all:+.4f}, Std change = {s9_all - s10_all:+.4f}")

# Detail for each dataset across seeds
print("\n" + "="*90)
print("DETAILED PER-SEED BREAKDOWN FOR EACH DATASET:")
print("="*90)
for d in datasets:
    sub = df[df['dataset'] == d].sort_values(by='seed')
    print(f"\n--- {d} ---")
    seeds_str = " | ".join([f"S{s}: {a:.4f}" for s, a in zip(sub['seed'], sub['ARI'])])
    print("  ", seeds_str)
    min_s = sub.loc[sub['ARI'].idxmin()]
    max_s = sub.loc[sub['ARI'].idxmax()]
    print(f"   Min ARI: Seed {min_s['seed']} ({min_s['ARI']:.4f}) | Max ARI: Seed {max_s['seed']} ({max_s['ARI']:.4f}) | Spread: {max_s['ARI'] - min_s['ARI']:.4f}")
