import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

os.makedirs('scratch/test_plots', exist_ok=True)

# Load A1
adata_a1 = sc.read_h5ad('data/6_Datasets/10x_human_lymph_node_A1/adata_RNA.h5ad')
coords_a1 = adata_a1.obsm['spatial']
print("A1 coords min/max:", coords_a1.min(axis=0), coords_a1.max(axis=0))

# Load annotation if exists
anno_p = 'data/6_Datasets/10x_human_lymph_node_A1/annotation.csv'
if os.path.exists(anno_p):
    anno_df = pd.read_csv(anno_p)
    gt_series = anno_df['manual-anno'] if 'manual-anno' in anno_df else None
else:
    gt_series = None

gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(coords_a1.shape[0])

# Plot 1: Like ASTRA_v1_gated_dec (figsize=(21, 6), NO set_aspect('equal'), per dataset)
fig, axes = plt.subplots(1, 3, figsize=(21, 6))
axes[0].scatter(coords_a1[:, 0], coords_a1[:, 1], c=gt_labels, cmap='tab20', s=24)
axes[0].set_title("10x_human_lymph_node_A1\nGround Truth Annotations", fontsize=13, fontweight='bold')
axes[0].invert_yaxis()
axes[0].axis('off')

axes[1].scatter(coords_a1[:, 0], coords_a1[:, 1], c=gt_labels, cmap='tab20', s=24)
axes[1].set_title("10x_human_lymph_node_A1\nASTRA-Style Spatial Domains", fontsize=13, fontweight='bold')
axes[1].invert_yaxis()
axes[1].axis('off')

# Mock attention
mock_att = np.random.uniform(0.3, 0.7, size=coords_a1.shape[0])
sc_att = axes[2].scatter(coords_a1[:, 0], coords_a1[:, 1], c=mock_att, cmap='coolwarm', s=24, vmin=0.0, vmax=1.0)
cbar = plt.colorbar(sc_att, ax=axes[2], fraction=0.046, pad=0.04)
cbar.set_label('RNA Attention Weight', fontsize=10)
axes[2].set_title("10x_human_lymph_node_A1\nModality Attention Map", fontsize=13, fontweight='bold')
axes[2].invert_yaxis()
axes[2].axis('off')

plt.suptitle("Spatial Domain & Attention Analysis: 10x_human_lymph_node_A1", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('scratch/test_plots/astra_style_a1.png', dpi=200, bbox_inches='tight')
plt.close()

print("Saved scratch/test_plots/astra_style_a1.png successfully!")
