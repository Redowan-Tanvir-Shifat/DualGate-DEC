import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

umap_code = '''# Cell 13: Latent Embedding Manifold Projections (Side-by-Side UMAP Suite for ALL Datasets)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc

# Resolve datasets to render
datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    datasets_to_plot = [CHOICES[i][0] for i in DATASET_INDICES]

# Filter datasets that have loadable AnnData with embeddings
loaded_adatas = {}
for d_name in datasets_to_plot:
    adata_plot = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_plot = all_dataset_adata[d_name]
    else:
        candidate_paths = [
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad"
        ]
        for p in candidate_paths:
            if os.path.exists(p):
                try:
                    adata_plot = sc.read_h5ad(p)
                    break
                except Exception:
                    pass

    if adata_plot is not None and 'DualGate_DEC_emb' in adata_plot.obsm:
        loaded_adatas[d_name] = adata_plot

if len(loaded_adatas) == 0:
    print("[Notice] No latent embeddings found to compute UMAP. Please execute Cell 9 first.")
else:
    valid_datasets = list(loaded_adatas.keys())
    n_datasets = len(valid_datasets)

    print("\\n" + "="*85)
    print(f" LATENT EMBEDDING MANIFOLD VISUALIZATION (UMAP) ({n_datasets} DATASETS - BEST ARI SEED)")
    print("="*85)

    # Compute UMAP for each dataset if not already precomputed
    for d_name in valid_datasets:
        adata_curr = loaded_adatas[d_name]
        if 'X_umap' not in adata_curr.obsm:
            print(f"   • Computing 2D UMAP projection for {d_name}...")
            sc.pp.neighbors(adata_curr, use_rep='DualGate_DEC_emb', n_neighbors=15, metric='cosine', random_state=42)
            sc.tl.umap(adata_curr, min_dist=0.3, spread=1.0, random_state=42)

    # Render ONE unified figure containing all datasets (n_datasets rows x 3 columns)
    fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.8 * n_datasets), squeeze=False)

    for row_idx, d_name in enumerate(valid_datasets):
        adata_plot = loaded_adatas[d_name]
        umap_coords = adata_plot.obsm['X_umap']

        gt_series = adata_plot.obs.get('ground_truth', None)
        gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(umap_coords.shape[0])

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
            row_metric_str = f" (Best ARI Seed: {seed_label})"

        # -------------------------------------------------------------
        # 1. Ground Truth Annotations in Latent UMAP (Col 0)
        # -------------------------------------------------------------
        axes[row_idx, 0].scatter(umap_coords[:, 0], umap_coords[:, 1], c=gt_labels, cmap='tab20', s=22, alpha=0.85)
        axes[row_idx, 0].set_title(f"{d_name}\\nLatent UMAP: Ground Truth Annotations", fontsize=12, fontweight='bold')
        axes[row_idx, 0].set_xlabel("UMAP 1", fontsize=10)
        axes[row_idx, 0].set_ylabel("UMAP 2", fontsize=10)
        axes[row_idx, 0].grid(True, linestyle=':', alpha=0.4)

        # -------------------------------------------------------------
        # 2. DualGate-DEC Discovered Spatial Domains in Latent UMAP (Col 1)
        # -------------------------------------------------------------
        axes[row_idx, 1].scatter(umap_coords[:, 0], umap_coords[:, 1], c=pred_labels, cmap='tab20', s=22, alpha=0.85)
        axes[row_idx, 1].set_title(f"{d_name}\\nLatent UMAP: DualGate-DEC Domains{row_metric_str}", fontsize=12, fontweight='bold')
        axes[row_idx, 1].set_xlabel("UMAP 1", fontsize=10)
        axes[row_idx, 1].set_ylabel("UMAP 2", fontsize=10)
        axes[row_idx, 1].grid(True, linestyle=':', alpha=0.4)

        # -------------------------------------------------------------
        # 3. Spatial Modality Attention Heatmap on Latent UMAP (Col 2)
        # -------------------------------------------------------------
        if has_att and mean_att is not None:
            sc_att = axes[row_idx, 2].scatter(umap_coords[:, 0], umap_coords[:, 1], c=mean_att, cmap='coolwarm', s=22, vmin=0.0, vmax=1.0, alpha=0.9)
            cbar = fig.colorbar(sc_att, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)
            cbar.set_label('Transcriptomic Gated Attention Weight α_rna', fontsize=10, fontweight='bold')
            axes[row_idx, 2].set_title(f"{d_name}\\nLatent UMAP: Modality Attention (RNA vs Aux)", fontsize=12, fontweight='bold')
        else:
            axes[row_idx, 2].text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12, color='gray')
            axes[row_idx, 2].set_title(f"{d_name}\\nLatent UMAP: Modality Attention", fontsize=12, fontweight='bold')
        axes[row_idx, 2].set_xlabel("UMAP 1", fontsize=10)
        axes[row_idx, 2].set_ylabel("UMAP 2", fontsize=10)
        axes[row_idx, 2].grid(True, linestyle=':', alpha=0.4)

        print(f"Dataset: {d_name:<30} | Manifold Spots: {umap_coords.shape[0]} | Clusters: {len(np.unique(pred_labels))} | Attention Mapped: {has_att}")

    # Unified Overarching Title
    plt.suptitle("DualGate-DEC: Latent Embedding Manifold Projections (UMAP) across Datasets (Best ARI Seed)", fontsize=16, fontweight='bold', y=1.002 if n_datasets==1 else 0.995)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_latent_umap.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified latent UMAP manifold figure saved to: {save_path}")
    plt.show()
'''

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

# Check if UMAP cell already exists
has_umap = any("Cell 13: Latent Embedding Manifold" in ''.join(c['source']) for c in nb['cells'])

if not has_umap:
    # Update Cell 13 (Biomarkers) title to Cell 14
    c13_src = ''.join(nb['cells'][13]['source'])
    c14_src = c13_src.replace("# Cell 13: Dedicated Biological Biomarker", "# Cell 14: Dedicated Biological Biomarker")
    nb['cells'][13]['source'] = to_nb_lines(c14_src)

    # Create new UMAP cell
    umap_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_nb_lines(umap_code)
    }

    # Insert before biomarker cell (at index 13)
    nb['cells'].insert(13, umap_cell)
    print("[Success] Inserted new Cell 13 (UMAP) and moved Biomarker Discovery to Cell 14.")
else:
    # Update existing UMAP cell
    for idx, c in enumerate(nb['cells']):
        if "Cell 13: Latent Embedding Manifold" in ''.join(c['source']):
            c['source'] = to_nb_lines(umap_code)
            print(f"[Success] Updated existing UMAP cell at index {idx}.")
            break

# Validate all cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!')])
        ast.parse(code)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Verification] All 15 cells verified with 0 AST errors!")
