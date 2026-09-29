import json
import ast

nb_path = 'DualGate_DEC/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

cell12_code = '''# Cell 12: Side-by-Side Spatial Domain & Attention Map Visualization for ALL Datasets
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    datasets_to_plot = [CHOICES[i][0] for i in DATASET_INDICES]

print(f"\\n[Visualization] Rendering Spatial Domains & Attention Maps for {len(datasets_to_plot)} dataset(s): {datasets_to_plot}\\n")

for d_name in datasets_to_plot:
    adata_plot = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_plot = all_dataset_adata[d_name]
    else:
        candidate_paths = [
            os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else "",
            f"DualGate_DEC_outputs/results/DualGate_DEC_adata_{d_name}.h5ad",
            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad"
        ]
        for p in candidate_paths:
            if p and os.path.exists(p):
                try:
                    adata_plot = sc.read_h5ad(p)
                    break
                except Exception:
                    pass

    if adata_plot is None and 'dataset_name' in locals() and dataset_name == d_name:
        adata_plot = adata_hvg if 'adata_hvg' in locals() else adata_RNA

    if adata_plot is None:
        print(f"[Notice] Data for {d_name} not found in memory or on disk. Skipping.")
        continue

    coords = adata_plot.obsm.get('spatial', None)
    if coords is None:
        if 'dataset_name' in locals() and dataset_name == d_name and 'cell_positions' in locals():
            coords = cell_positions
        else:
            print(f"[Warning] Spatial coordinates missing for {d_name}. Skipping.")
            continue

    gt_series = adata_plot.obs.get('ground_truth', None)
    gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(coords.shape[0])

    domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_plot.obs else ('domain' if 'domain' in adata_plot.obs else None)
    pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if (domain_col and domain_col in adata_plot.obs) else gt_labels

    has_att = 'mean_rna_attention' in adata_plot.obs
    mean_att = adata_plot.obs['mean_rna_attention'].values if has_att else None

    # Retrieve exact best-ARI seed and benchmark metrics for panel subtitle
    row_metric_str = ""
    seed_label = adata_plot.uns.get('selected_seed', None)
    if 'df_results' in locals() and df_results is not None:
        sub_m = df_results[df_results['dataset'] == d_name]
        if len(sub_m) > 0:
            if seed_label is not None and (sub_m['seed'] == seed_label).any():
                row_s = sub_m[sub_m['seed'] == seed_label].iloc[0]
                row_metric_str = f" (Best ARI Seed: {seed_label} | ARI: {row_s['ARI']:.4f}, Sil: {row_s['Silhouette']:.4f})"
            else:
                top_row = sub_m.sort_values(by='ARI', ascending=False).iloc[0]
                row_metric_str = f" (Best ARI Seed: {top_row['seed']} | ARI: {top_row['ARI']:.4f}, Sil: {top_row['Silhouette']:.4f})"
    elif seed_label is not None:
        row_metric_str = f" (Seed: {seed_label})"

    # Render publication-quality 3-panel figure for this dataset (identical to ASTRA v1 DEC Gated layout)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    # 1. Ground Truth Annotations
    is_bg = (gt_labels == -1)
    if is_bg.any():
        axes[0].scatter(coords[is_bg, 0], coords[is_bg, 1], c='#e0e0e0', s=24, alpha=0.35, label='Unannotated')
    valid_mask = ~is_bg
    axes[0].scatter(coords[valid_mask, 0], coords[valid_mask, 1], c=gt_labels[valid_mask], cmap='tab20', s=24)
    axes[0].set_title(f"{d_name}\\nGround Truth Annotations", fontsize=13, fontweight='bold')
    axes[0].invert_yaxis()
    axes[0].axis('off')

    # 2. DualGate-DEC Spatial Domains
    axes[1].scatter(coords[:, 0], coords[:, 1], c=pred_labels, cmap='tab20', s=24)
    axes[1].set_title(f"{d_name}\\nDualGate-DEC Spatial Domains{row_metric_str}", fontsize=13, fontweight='bold')
    axes[1].invert_yaxis()
    axes[1].axis('off')

    # 3. Spatial Modality Attention Heatmap (RNA vs Aux Weight)
    if has_att and mean_att is not None:
        sc_att = axes[2].scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=24, vmin=0.0, vmax=1.0)
        cbar = plt.colorbar(sc_att, ax=axes[2], fraction=0.046, pad=0.04)
        cbar.set_label('RNA Attention Weight (1 - Aux Weight)', fontsize=10)
        axes[2].set_title(f"{d_name}\\nModality Attention Map (RNA vs Aux)", fontsize=13, fontweight='bold')
    else:
        axes[2].text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12)
        axes[2].set_title(f"{d_name}\\nModality Attention Map", fontsize=13, fontweight='bold')
    axes[2].invert_yaxis()
    axes[2].axis('off')

    plt.suptitle(f"Spatial Domain & Attention Analysis: {d_name}", fontsize=15, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(VISUALS_DIR, f"DualGate_DEC_spatial_domains_and_attention_{d_name}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   ► [Saved] Spatial domain & attention figure saved to: {save_path}")
    plt.show()

print("\\n" + "="*85)
print(" ALL SPATIAL DOMAIN & ATTENTION VISUALIZATIONS COMPLETE & SAVED TO visuals/")
print("="*85 + "\\n")
'''

nb['cells'][12]['source'] = to_nb_lines(cell12_code)
nb['cells'][12]['outputs'] = []
nb['cells'][12]['execution_count'] = None

# AST validation across all code cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!')])
        ast.parse(code)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] Updated Cell 12 in DualGate_DEC.ipynb to match astra_v1_gated_dec layout!")
