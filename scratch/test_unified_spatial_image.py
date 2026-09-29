import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

os.makedirs('scratch/test_unified_visuals', exist_ok=True)

# Test creating the 6-row unified figure without set_aspect('equal')
# Let's load the actual real datasets we have in data/6_Datasets:
dataset_names = [
    "10x_human_lymph_node_A1",
    "10x_human_lymph_node_D1",
    "Mouse_Brain_E11_S1",
    "Mouse_Brain_E13_S1",
    "Mouse_Brain_E15_S1",
    "Mouse_Brain_E18_S1"
]

loaded = {}
for d in dataset_names:
    p = f"data/6_Datasets/{d}/adata_RNA.h5ad"
    if os.path.exists(p):
        ad = sc.read_h5ad(p)
        loaded[d] = ad

print(f"Loaded {len(loaded)} real datasets.")

n_datasets = len(loaded)
fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.2 * n_datasets), squeeze=False)

for row_idx, d_name in enumerate(dataset_names):
    if d_name not in loaded:
        continue
    ad = loaded[d_name]
    coords = ad.obsm['spatial']
    
    # Fake cluster labels and attention for demonstration
    labels = np.random.choice(range(8), size=coords.shape[0])
    mean_att = np.random.uniform(0.2, 0.8, size=coords.shape[0])
    
    # Col 0: Ground truth
    axes[row_idx, 0].scatter(coords[:, 0], coords[:, 1], c=labels, cmap='tab20', s=20, alpha=0.9)
    axes[row_idx, 0].set_title(f"{d_name}\nGround Truth Annotations", fontsize=12, fontweight='bold')
    axes[row_idx, 0].invert_yaxis()
    axes[row_idx, 0].axis('off')
    
    # Col 1: Discovered domains
    axes[row_idx, 1].scatter(coords[:, 0], coords[:, 1], c=labels, cmap='tab20', s=20, alpha=0.9)
    axes[row_idx, 1].set_title(f"{d_name}\nDualGate-DEC Spatial Domains", fontsize=12, fontweight='bold')
    axes[row_idx, 1].invert_yaxis()
    axes[row_idx, 1].axis('off')
    
    # Col 2: Modality Attention
    sc_att = axes[row_idx, 2].scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=20, vmin=0.0, vmax=1.0, alpha=0.95)
    cbar = plt.colorbar(sc_att, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)
    cbar.set_label('RNA Attention Weight', fontsize=9, fontweight='bold')
    axes[row_idx, 2].set_title(f"{d_name}\nModality Attention Map (RNA vs Aux)", fontsize=12, fontweight='bold')
    axes[row_idx, 2].invert_yaxis()
    axes[row_idx, 2].axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.985])
plt.subplots_adjust(top=0.96, hspace=0.35)
plt.suptitle("DualGate-DEC: Side-by-Side Spatial Domain Partitioning & Modality Attention Heatmaps across Datasets", fontsize=16, fontweight='bold', y=0.995)

out_file = 'scratch/test_unified_visuals/DualGate_DEC_spatial_domains_and_attention_unified.png'
plt.savefig(out_file, dpi=200, bbox_inches='tight')
plt.close()

from PIL import Image
im = Image.open(out_file)
print(f"Saved ONE unified image to {out_file} | Size: {im.size} (w={im.size[0]}, h={im.size[1]})")
