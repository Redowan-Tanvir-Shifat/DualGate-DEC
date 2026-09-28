import json
import ast
import os

def update_adaptive_vis(nb_path, domain_col, title_prefix, file_prefix):
    print(f"\nUpdating {nb_path}...")
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # 1. Update Cell 8
    cell8_src = ''.join(nb['cells'][8]['source'])
    if 'all_dataset_adata = {}' not in cell8_src:
        cell8_src = cell8_src.replace(
            "all_histories = {}\n",
            "all_histories = {}\nall_dataset_adata = {}\n"
        )
    h5ad_line = f'adata_hvg.write_h5ad(os.path.join(OUTPUT_DIR, f"{file_prefix}_adata_{{dataset_name}}.h5ad"))\n'
    if f'all_dataset_adata[dataset_name] = adata_hvg.copy()' not in cell8_src:
        cell8_src = cell8_src.replace(
            h5ad_line,
            h5ad_line + '    all_dataset_adata[dataset_name] = adata_hvg.copy()\n'
        )

    ast.parse(cell8_src)
    nb['cells'][8]['source'] = [l + '\n' for l in cell8_src.splitlines()]
    print("  Cell 8 updated and passed AST.")

    # 2. Update Cell 10 to loop through all datasets
    cell10_code = f"""# Cell 10: 4-Panel Spatial Domain & Interpretability Suite for ALL Datasets
datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    datasets_to_plot = [CHOICES[i][0] for i in DATASET_INDICES]

print(f"\\n[Visualization] Rendering Spatial Domains & Boundary/Attention Maps for {{len(datasets_to_plot)}} datasets: {{datasets_to_plot}}")

for d_name in datasets_to_plot:
    adata_plot = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_plot = all_dataset_adata[d_name]
    else:
        candidate_paths = [
            os.path.join(OUTPUT_DIR, f"{file_prefix}_adata_{{d_name}}.h5ad"),
            f"{{OUTPUT_DIR}}/{file_prefix}_adata_{{d_name}}.h5ad",
            f"ASTRA_Almost_Final/Astra_Results/{file_prefix}_adata_{{d_name}}.h5ad"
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
        print(f"[Notice] Data for {{d_name}} not found in memory or on disk. Skipping.")
        continue

    coords = adata_plot.obsm.get('spatial', None)
    if coords is None:
        if 'dataset_name' in locals() and dataset_name == d_name and 'cell_positions' in locals():
            coords = cell_positions
        else:
            print(f"[Warning] Spatial coordinates missing for {{d_name}}. Skipping.")
            continue

    gt_series = adata_plot.obs.get('ground_truth', None)
    gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(coords.shape[0])

    domain_col = '{domain_col}'
    pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if domain_col in adata_plot.obs else gt_labels

    has_ent = 'boundary_entropy' in adata_plot.obs
    ent_vals = adata_plot.obs['boundary_entropy'].values if has_ent else None

    has_att = 'mean_rna_attention' in adata_plot.obs
    mean_att = adata_plot.obs['mean_rna_attention'].values if has_att else None

    # Render publication-quality 4-panel figure for this dataset
    fig, axes = plt.subplots(1, 4, figsize=(26, 6))

    # Panel 1: Ground Truth Annotations
    axes[0].scatter(coords[:, 0], coords[:, 1], c=gt_labels, cmap='tab20', s=22)
    axes[0].set_title(f"{{d_name}}\\nGround Truth Annotations", fontsize=12, fontweight='bold')
    axes[0].invert_yaxis()
    axes[0].axis('off')

    # Panel 2: Predicted Spatial Domains
    axes[1].scatter(coords[:, 0], coords[:, 1], c=pred_labels, cmap='tab20', s=22)
    axes[1].set_title(f"{{d_name}}\\n{title_prefix} Domains", fontsize=12, fontweight='bold')
    axes[1].invert_yaxis()
    axes[1].axis('off')

    # Panel 3: Boundary Entropy Heatmap (Highlights tissue transition zones)
    if has_ent and ent_vals is not None:
        sc_ent = axes[2].scatter(coords[:, 0], coords[:, 1], c=ent_vals, cmap='magma', s=22)
        cbar_ent = plt.colorbar(sc_ent, ax=axes[2], fraction=0.046, pad=0.04)
        cbar_ent.set_label('Boundary Entropy H_i', fontsize=10)
        axes[2].set_title(f"{{d_name}}\\nTissue Boundary Entropy (Transitions)", fontsize=12, fontweight='bold')
    else:
        axes[2].text(0.5, 0.5, "Boundary entropy not available", ha='center', va='center', fontsize=12)
        axes[2].set_title(f"{{d_name}}\\nTissue Boundary Entropy", fontsize=12, fontweight='bold')
    axes[2].invert_yaxis()
    axes[2].axis('off')

    # Panel 4: Modality Attention Heatmap (RNA vs. Aux Attention Balance)
    if has_att and mean_att is not None:
        sc_att = axes[3].scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=22, vmin=0.0, vmax=1.0)
        cbar_att = plt.colorbar(sc_att, ax=axes[3], fraction=0.046, pad=0.04)
        cbar_att.set_label('RNA Attention Weight', fontsize=10)
        axes[3].set_title(f"{{d_name}}\\nModality Attention Map (RNA vs Aux)", fontsize=12, fontweight='bold')
    else:
        axes[3].text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12)
        axes[3].set_title(f"{{d_name}}\\nModality Attention Map", fontsize=12, fontweight='bold')
    axes[3].invert_yaxis()
    axes[3].axis('off')

    plt.suptitle(f"Spatial Domain & Multi-Omics Interpretability Suite: {{d_name}}", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.show()"""

    ast.parse(cell10_code)
    nb['cells'][10]['source'] = [l + '\n' for l in cell10_code.strip().splitlines()]
    print("  Cell 10 updated and passed AST.")

    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"  Successfully updated {nb_path}!")

if __name__ == "__main__":
    update_adaptive_vis(
        "ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_AdaptivePotts.ipynb",
        domain_col="ASTRA_v1_DEC_Adaptive_domain",
        title_prefix="ASTRA Adaptive-Potts",
        file_prefix="ASTRA_v1_DEC_Adaptive"
    )

    update_adaptive_vis(
        "ASTRA_Almost_Final/ASTRA_v1_DEC_Gated_Inno1_2.ipynb",
        domain_col="ASTRA_v1_DEC_Inno1_2_domain",
        title_prefix="ASTRA Inno 1 & 2",
        file_prefix="ASTRA_v1_DEC_Inno1_2"
    )
