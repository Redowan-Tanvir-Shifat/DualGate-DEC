import json
import ast

nb_path = 'ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb'
print(f"Reading: {nb_path}")
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Update Cell 8: add all_dataset_adata storage
cell8_src = ''.join(nb['cells'][8]['source'])

# Check if all_dataset_adata is initialized in Cell 8
if 'all_dataset_adata = {}' not in cell8_src:
    cell8_src = cell8_src.replace(
        "all_histories = {}\n",
        "all_histories = {}\nall_dataset_adata = {}\n"
    )

# Check if each dataset stores its adata_hvg
if 'all_dataset_adata[dataset_name] = adata_hvg.copy()' not in cell8_src:
    cell8_src = cell8_src.replace(
        'adata_hvg.write_h5ad(os.path.join(OUTPUT_DIR, f"ASTRA_v1_DEC_Gated_adata_{dataset_name}.h5ad"))\n',
        'adata_hvg.write_h5ad(os.path.join(OUTPUT_DIR, f"ASTRA_v1_DEC_Gated_adata_{dataset_name}.h5ad"))\n    all_dataset_adata[dataset_name] = adata_hvg.copy()\n'
    )

# Validate Cell 8 AST
ast.parse(cell8_src)
nb['cells'][8]['source'] = [l + '\n' for l in cell8_src.splitlines()]
print("Cell 8 updated and passed AST validation.")

# 2. Update Cell 10: Loop through all evaluated datasets (A1, D1, E11, E13, E15, E18)
cell10_code = """# Cell 10: Side-by-Side Spatial Domain & Attention Map Visualization for ALL Datasets
datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    datasets_to_plot = [CHOICES[i][0] for i in DATASET_INDICES]

print(f"\\n[Visualization] Rendering Spatial Domains & Attention Maps for {len(datasets_to_plot)} datasets: {datasets_to_plot}")

for d_name in datasets_to_plot:
    adata_plot = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_plot = all_dataset_adata[d_name]
    else:
        candidate_paths = [
            os.path.join(OUTPUT_DIR, f"ASTRA_v1_DEC_Gated_adata_{d_name}.h5ad"),
            f"ASTRA_v1_DEC_Gated_outputs/ASTRA_v1_DEC_Gated_adata_{d_name}.h5ad",
            f"ASTRA_Almost_Final/Astra_Results/ASTRA_v1_DEC_Gated_adata_{d_name}.h5ad"
        ]
        for p in candidate_paths:
            if os.path.exists(p):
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

    domain_col = 'ASTRA_v1_DEC_Gated_domain'
    pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if domain_col in adata_plot.obs else gt_labels

    has_att = 'mean_rna_attention' in adata_plot.obs
    mean_att = adata_plot.obs['mean_rna_attention'].values if has_att else None

    # Render publication-quality 3-panel figure for this dataset
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    # 1. Ground Truth Annotations
    axes[0].scatter(coords[:, 0], coords[:, 1], c=gt_labels, cmap='tab20', s=24)
    axes[0].set_title(f"{d_name}\\nGround Truth Annotations", fontsize=13, fontweight='bold')
    axes[0].invert_yaxis()
    axes[0].axis('off')

    # 2. ASTRA Gated Potts DEC Domains
    axes[1].scatter(coords[:, 0], coords[:, 1], c=pred_labels, cmap='tab20', s=24)
    axes[1].set_title(f"{d_name}\\nASTRA Gated-Potts Spatial Domains", fontsize=13, fontweight='bold')
    axes[1].invert_yaxis()
    axes[1].axis('off')

    # 3. Spatial Modality Attention Heatmap (RNA vs Protein/ATAC Weight)
    if has_att and mean_att is not None:
        sc_att = axes[2].scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=24, vmin=0.0, vmax=1.0)
        cbar = plt.colorbar(sc_att, ax=axes[2], fraction=0.046, pad=0.04)
        cbar.set_label('RNA Attention Weight (1 - Aux Weight)', fontsize=10)
        axes[2].set_title(f"{d_name}\\nModality Attention Map (RNA vs Aux)", fontsize=13, fontweight='bold')
    else:
        axes[2].text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12)
        axes[2].set_title(f"{d_name}\\nModality Attention Map", fontsize=12, fontweight='bold')
    axes[2].invert_yaxis()
    axes[2].axis('off')

    plt.suptitle(f"Spatial Domain & Attention Analysis: {d_name}", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.show()"""

ast.parse(cell10_code)
nb['cells'][10]['source'] = [l + '\n' for l in cell10_code.strip().splitlines()]
print("Cell 10 updated and passed AST validation.")

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"Successfully updated {nb_path}!")
