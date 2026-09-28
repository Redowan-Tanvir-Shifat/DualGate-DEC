import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Simulate df_results with 2 datasets and 5 seeds each
data = []
for d in ['10x_human_lymph_node_A1', '10x_human_lymph_node_D1']:
    for s in [42, 0, 1, 7, 123]:
        data.append({
            'dataset': d,
            'seed': s,
            'ARI': 0.34 + np.random.uniform(-0.02, 0.02),
            'Silhouette': 0.38 + np.random.uniform(-0.015, 0.015)
        })
df_results = pd.DataFrame(data)

datasets = df_results['dataset'].unique()
n_datasets = len(datasets)

fig, axes = plt.subplots(n_datasets, 2, figsize=(18, 4.8 * n_datasets), squeeze=False)

for idx, d_name in enumerate(datasets):
    sub_df = df_results[df_results['dataset'] == d_name].copy()
    sub_df['seed_str'] = sub_df['seed'].astype(str)
    seeds_order = sub_df['seed_str'].tolist()
    x_indices = np.arange(len(seeds_order))

    # ARI
    ari_vals = sub_df['ARI'].values
    mean_ari = float(np.mean(ari_vals))
    std_ari = float(np.std(ari_vals))
    min_ari = float(np.min(ari_vals))
    max_ari = float(np.max(ari_vals))
    range_ari = max_ari - min_ari

    ax_ari = axes[idx, 0]
    ax_ari.plot(x_indices, ari_vals, marker='o', markersize=9, linewidth=2.4, color='#1f77b4', label='Seed ARI')
    ax_ari.axhline(mean_ari, color='#d62728', linestyle='--', linewidth=2.0, label=f'Mean ARI: {mean_ari:.4f}')
    ax_ari.fill_between(x_indices, mean_ari - std_ari, mean_ari + std_ari, color='#1f77b4', alpha=0.15, label=f'±1σ Band (±{std_ari:.4f})')
    for x_i, y_i in zip(x_indices, ari_vals):
        ax_ari.annotate(f"{y_i:.3f}", (x_i, y_i), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=9, fontweight='bold', color='#1f77b4')

    ax_ari.set_xticks(x_indices)
    ax_ari.set_xticklabels([f"Seed {s}" for s in seeds_order], fontsize=10, rotation=25)
    ax_ari.set_ylabel("Adjusted Rand Index (ARI)", fontsize=11, fontweight='bold')
    ax_ari.set_title(f"{d_name}\n[ARI Stability] Mean: {mean_ari:.4f} ± {std_ari:.4f} | Spread (Max-Min): {range_ari:.4f}", fontsize=12, fontweight='bold')
    ax_ari.grid(True, linestyle=':', alpha=0.6)
    ax_ari.legend(loc='lower right', fontsize=9)
    y_padding = max(0.04, range_ari * 0.4)
    ax_ari.set_ylim([max(0.0, min_ari - y_padding), min(1.0, max_ari + y_padding)])

    # Silhouette
    sil_vals = sub_df['Silhouette'].values
    mean_sil = float(np.mean(sil_vals))
    std_sil = float(np.std(sil_vals))
    min_sil = float(np.min(sil_vals))
    max_sil = float(np.max(sil_vals))
    range_sil = max_sil - min_sil

    ax_sil = axes[idx, 1]
    ax_sil.plot(x_indices, sil_vals, marker='s', markersize=9, linewidth=2.4, color='#2ca02c', label='Seed Silhouette')
    ax_sil.axhline(mean_sil, color='#9467bd', linestyle='--', linewidth=2.0, label=f'Mean Sil: {mean_sil:.4f}')
    ax_sil.fill_between(x_indices, mean_sil - std_sil, mean_sil + std_sil, color='#2ca02c', alpha=0.15, label=f'±1σ Band (±{std_sil:.4f})')
    for x_i, y_i in zip(x_indices, sil_vals):
        ax_sil.annotate(f"{y_i:.3f}", (x_i, y_i), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=9, fontweight='bold', color='#2ca02c')

    ax_sil.set_xticks(x_indices)
    ax_sil.set_xticklabels([f"Seed {s}" for s in seeds_order], fontsize=10, rotation=25)
    ax_sil.set_ylabel("Silhouette Score", fontsize=11, fontweight='bold')
    ax_sil.set_title(f"{d_name}\n[Silhouette Stability] Mean: {mean_sil:.4f} ± {std_sil:.4f} | Spread (Max-Min): {range_sil:.4f}", fontsize=12, fontweight='bold')
    ax_sil.grid(True, linestyle=':', alpha=0.6)
    ax_sil.legend(loc='lower right', fontsize=9)
    y_padding_sil = max(0.04, range_sil * 0.4)
    ax_sil.set_ylim([max(-1.0, min_sil - y_padding_sil), min(1.0, max_sil + y_padding_sil)])

plt.suptitle("ASTRA Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)", fontsize=15, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('scratch/test_side_by_side_plot.png', dpi=100)
print("Plot test saved to scratch/test_side_by_side_plot.png")
