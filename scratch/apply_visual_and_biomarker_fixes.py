import json
import ast

def update_notebook(nb_path):
    print(f"Updating notebook: {nb_path}")
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    def to_nb_lines(code_str):
        lines = code_str.split("\n")
        return [l + "\n" for l in lines[:-1]] + [lines[-1]]

    # 1. Update Cell 4: Add var_names_make_unique
    c4 = ''.join(nb['cells'][4]['source'])
    if "adata_RNA.var_names_make_unique()" not in c4:
        c4 = c4.replace(
            "adata_RNA = adata_RNA_raw.copy()",
            "adata_RNA = adata_RNA_raw.copy()\n    adata_RNA.var_names_make_unique()"
        )
        nb['cells'][4]['source'] = to_nb_lines(c4)

    # 2. Update Cell 10: Tight layout and suptitle fix
    c10 = ''.join(nb['cells'][10]['source'])
    c10 = c10.replace(
        """    plt.suptitle("DualGate-DEC: Side-by-Side Cross-Seed Linearity & Spread Diagnostics (ARI & Silhouette)", fontsize=15, fontweight='bold', y=1.002 if n_datasets==1 else 0.995)
    plt.tight_layout()""",
        """    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Side-by-Side Cross-Seed Linearity & Spread Diagnostics (ARI & Silhouette)", fontsize=16, fontweight='bold', y=0.995)"""
    )
    nb['cells'][10]['source'] = to_nb_lines(c10)

    # 3. Update Cell 11: Tight layout and suptitle fix
    c11 = ''.join(nb['cells'][11]['source'])
    c11 = c11.replace(
        """    # Unified Overarching Title
    plt.suptitle("DualGate-DEC: Per-Epoch Loss Convergence & Continuous Silhouette Trajectories across Datasets (180 Epochs)", fontsize=16, fontweight='bold', y=1.002 if n_datasets==1 else 0.995)
    plt.tight_layout()""",
        """    # Unified Overarching Title
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Per-Epoch Loss Convergence & Continuous Silhouette Trajectories across Datasets (180 Epochs)", fontsize=16, fontweight='bold', y=0.995)"""
    )
    nb['cells'][11]['source'] = to_nb_lines(c11)

    # 4. Update Cell 12: Spatial Maps with equal aspect, divider colorbar, background gray, suptitle spacing
    cell12_code = '''# Cell 12: Side-by-Side Spatial Domain & Attention Map Visualization for ALL Datasets
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc
from mpl_toolkits.axes_grid1 import make_axes_locatable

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

# Filter datasets that have loadable adata
loaded_adatas = {}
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

    if adata_plot is not None:
        loaded_adatas[d_name] = adata_plot

if len(loaded_adatas) == 0:
    print("[Notice] No spatial domain AnnData objects available to render. Please run Cell 9 first.")
else:
    valid_datasets = list(loaded_adatas.keys())
    n_datasets = len(valid_datasets)

    print("\\n" + "="*85)
    print(f" SPATIAL DOMAIN PARTITIONING & MODALITY ATTENTION VISUALIZATION ({n_datasets} DATASETS)")
    print("="*85)

    # Render ONE unified figure containing all datasets (n_datasets rows x 3 columns)
    fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.8 * n_datasets), squeeze=False)

    for row_idx, d_name in enumerate(valid_datasets):
        adata_plot = loaded_adatas[d_name]

        coords = adata_plot.obsm.get('spatial', None)
        if coords is None:
            if 'dataset_name' in locals() and dataset_name == d_name and 'cell_positions' in locals():
                coords = cell_positions
            else:
                coords = np.zeros((adata_plot.n_obs, 2))

        gt_series = adata_plot.obs.get('ground_truth', None)
        gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(coords.shape[0])

        domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_plot.obs else ('domain' if 'domain' in adata_plot.obs else None)
        pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if (domain_col and domain_col in adata_plot.obs) else gt_labels

        has_att = 'mean_rna_attention' in adata_plot.obs
        mean_att = adata_plot.obs['mean_rna_attention'].values if has_att else None

        # Retrieve exact seed and benchmark metrics for panel subtitle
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
                    row_metric_str = f" (Best ARI Seed: {top_row['seed']} | ARI: {top_row['ARI']:.4f} | Sil: {top_row['Silhouette']:.4f})"
        elif seed_label is not None:
            row_metric_str = f" (Seed: {seed_label})"

        # -------------------------------------------------------------
        # 1. Ground Truth Annotations (Col 0)
        # -------------------------------------------------------------
        ax0 = axes[row_idx, 0]
        is_bg = (gt_labels == -1)
        if is_bg.any():
            ax0.scatter(coords[is_bg, 0], coords[is_bg, 1], c='#e0e0e0', s=16, alpha=0.35, label='Unannotated')
        valid_mask = ~is_bg
        ax0.scatter(coords[valid_mask, 0], coords[valid_mask, 1], c=gt_labels[valid_mask], cmap='tab20', s=26, alpha=0.9)
        ax0.set_title(f"{d_name}\\nGround Truth Annotations", fontsize=12, fontweight='bold')
        ax0.set_aspect('equal')
        ax0.invert_yaxis()
        ax0.axis('off')

        # -------------------------------------------------------------
        # 2. DualGate-DEC Spatial Domains (Col 1)
        # -------------------------------------------------------------
        ax1 = axes[row_idx, 1]
        ax1.scatter(coords[:, 0], coords[:, 1], c=pred_labels, cmap='tab20', s=26, alpha=0.9)
        ax1.set_title(f"{d_name}\\nDualGate-DEC Discovered Domains{row_metric_str}", fontsize=12, fontweight='bold')
        ax1.set_aspect('equal')
        ax1.invert_yaxis()
        ax1.axis('off')

        # -------------------------------------------------------------
        # 3. Spatial Modality Attention Heatmap (Col 2)
        # -------------------------------------------------------------
        ax2 = axes[row_idx, 2]
        if has_att and mean_att is not None:
            sc_att = ax2.scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=26, vmin=0.0, vmax=1.0, alpha=0.95)
            divider = make_axes_locatable(ax2)
            cax = divider.append_axes("right", size="5%", pad=0.08)
            cbar = fig.colorbar(sc_att, cax=cax)
            cbar.set_label('RNA Attention Weight α_rna', fontsize=9, fontweight='bold')
            ax2.set_title(f"{d_name}\\nModality Attention Map (RNA vs Aux)", fontsize=12, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12, color='gray')
            ax2.set_title(f"{d_name}\\nModality Attention Map", fontsize=12, fontweight='bold')
        ax2.set_aspect('equal')
        ax2.invert_yaxis()
        ax2.axis('off')

        print(f"Dataset: {d_name:<30} | Cells/Spots: {coords.shape[0]} | Domains Found: {len(np.unique(pred_labels))} | Attention Mapped: {has_att}")

    # Unified Overarching Title with breathing room
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Side-by-Side Spatial Domain Partitioning & Modality Attention Heatmaps across Datasets", fontsize=16, fontweight='bold', y=0.995)
    save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_spatial_domains_and_attention.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified spatial domains & attention map figure saved to: {save_path}")
    plt.show()
'''
    nb['cells'][12]['source'] = to_nb_lines(cell12_code)

    # 5. Update Cell 13: UMAP with equal aspect, divider colorbar, suptitle spacing
    cell13_code = '''# Cell 13: Latent Embedding Manifold Projections (Side-by-Side UMAP Suite for ALL Datasets)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc
from mpl_toolkits.axes_grid1 import make_axes_locatable

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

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
                    row_metric_str = f" (Best ARI Seed: {top_row['seed']} | ARI: {top_row['ARI']:.4f} | Sil: {top_row['Silhouette']:.4f})"
        elif seed_label is not None:
            row_metric_str = f" (Best ARI Seed: {seed_label})"

        # -------------------------------------------------------------
        # 1. Ground Truth Annotations in Latent UMAP (Col 0)
        # -------------------------------------------------------------
        ax0 = axes[row_idx, 0]
        is_bg = (gt_labels == -1)
        if is_bg.any():
            ax0.scatter(umap_coords[is_bg, 0], umap_coords[is_bg, 1], c='#e0e0e0', s=16, alpha=0.35, label='Unannotated')
        valid_mask = ~is_bg
        ax0.scatter(umap_coords[valid_mask, 0], umap_coords[valid_mask, 1], c=gt_labels[valid_mask], cmap='tab20', s=22, alpha=0.85)
        ax0.set_title(f"{d_name}\\nLatent UMAP: Ground Truth Annotations", fontsize=12, fontweight='bold')
        ax0.set_xlabel("UMAP 1", fontsize=10)
        ax0.set_ylabel("UMAP 2", fontsize=10)
        ax0.grid(True, linestyle=':', alpha=0.4)

        # -------------------------------------------------------------
        # 2. DualGate-DEC Discovered Spatial Domains in Latent UMAP (Col 1)
        # -------------------------------------------------------------
        ax1 = axes[row_idx, 1]
        ax1.scatter(umap_coords[:, 0], umap_coords[:, 1], c=pred_labels, cmap='tab20', s=22, alpha=0.85)
        ax1.set_title(f"{d_name}\\nLatent UMAP: DualGate-DEC Domains{row_metric_str}", fontsize=12, fontweight='bold')
        ax1.set_xlabel("UMAP 1", fontsize=10)
        ax1.set_ylabel("UMAP 2", fontsize=10)
        ax1.grid(True, linestyle=':', alpha=0.4)

        # -------------------------------------------------------------
        # 3. Spatial Modality Attention Heatmap on Latent UMAP (Col 2)
        # -------------------------------------------------------------
        ax2 = axes[row_idx, 2]
        if has_att and mean_att is not None:
            sc_att = ax2.scatter(umap_coords[:, 0], umap_coords[:, 1], c=mean_att, cmap='coolwarm', s=22, vmin=0.0, vmax=1.0, alpha=0.9)
            divider = make_axes_locatable(ax2)
            cax = divider.append_axes("right", size="5%", pad=0.08)
            cbar = fig.colorbar(sc_att, cax=cax)
            cbar.set_label('RNA Attention Weight α_rna', fontsize=9, fontweight='bold')
            ax2.set_title(f"{d_name}\\nLatent UMAP: Modality Attention (RNA vs Aux)", fontsize=12, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12, color='gray')
            ax2.set_title(f"{d_name}\\nLatent UMAP: Modality Attention", fontsize=12, fontweight='bold')
        ax2.set_xlabel("UMAP 1", fontsize=10)
        ax2.set_ylabel("UMAP 2", fontsize=10)
        ax2.grid(True, linestyle=':', alpha=0.4)

        print(f"Dataset: {d_name:<30} | Manifold Spots: {umap_coords.shape[0]} | Clusters: {len(np.unique(pred_labels))} | Attention Mapped: {has_att}")

    # Unified Overarching Title with breathing room
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Latent Embedding Manifold Projections (UMAP) across Datasets (Best ARI Seed)", fontsize=16, fontweight='bold', y=0.995)
    save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_latent_umap.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified latent UMAP manifold figure saved to: {save_path}")
    plt.show()
'''
    nb['cells'][13]['source'] = to_nb_lines(cell13_code)

    # 6. Update Cell 14: Biomarkers with var_names_make_unique, singleton filtering for D1, rich DataFrame display, independent visuals
    cell14_code = '''# Cell 14: Dedicated Biological Biomarker Discovery & Spatial Domain Marker Gene Analysis
import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/biomarkers"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(BIOMARKERS_DIR, exist_ok=True)
os.makedirs(VISUALS_DIR, exist_ok=True)

print("="*85)
print(" BIOLOGICAL BIOMARKER DISCOVERY & ANATOMICAL LAYER CONCORDANCE")
print("="*85)

# 1. Resolve datasets to analyze (from memory or saved files on disk)
datasets_to_analyze = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_analyze = list(all_dataset_adata.keys())
elif os.path.exists(RESULTS_DIR) or ('OUTPUT_DIR' in locals() and os.path.exists(OUTPUT_DIR)):
    h5ad_files = glob.glob(os.path.join(RESULTS_DIR, "DualGate_DEC_adata_*.h5ad")) or glob.glob(os.path.join(OUTPUT_DIR, "DualGate_DEC_adata_*.h5ad"))
    for f in h5ad_files:
        d_name = os.path.basename(f).replace("DualGate_DEC_adata_", "").replace(".h5ad", "")
        datasets_to_analyze.append(d_name)

if len(datasets_to_analyze) == 0 and 'CHOICES' in locals() and 'DATASET_INDICES' in locals():
    datasets_to_analyze = [CHOICES[i][0] for i in DATASET_INDICES]

print(f"[Biomarker Engine] Analyzing {len(datasets_to_analyze)} dataset(s): {datasets_to_analyze}\\n")

all_markers_dict = {}

# 2. Compute Wilcoxon differential expression for each dataset
for d_name in datasets_to_analyze:
    print(f"\\n{'#'*85}\\n DATASET: {d_name} — Discovered Spatial Domain Biomarkers\\n{'#'*85}")

    adata_curr = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_curr = all_dataset_adata[d_name].copy()
    else:
        candidate_h5ad = [
            os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else ""
        ]
        h5ad_path = next((p for p in candidate_h5ad if p and os.path.exists(p)), None)
        if h5ad_path is not None and os.path.exists(h5ad_path):
            adata_curr = sc.read_h5ad(h5ad_path)

    if adata_curr is None:
        print(f"[Notice] Data for {d_name} not found. Skipping.")
        continue

    domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_curr.obs else ('domain' if 'domain' in adata_curr.obs else None)
    if domain_col is None or domain_col not in adata_curr.obs:
        print(f"[Warning] Domain column not found in adata.obs for {d_name}. Skipping.")
        continue

    # Ensure variable names are strictly unique to avoid scanpy dotplot errors
    adata_curr.var_names_make_unique()

    # Ensure domain labels are categorical
    adata_curr.obs[domain_col] = pd.Categorical(adata_curr.obs[domain_col].astype(str))
    
    # Filter out tiny singleton clusters (< 3 spots) to avoid Wilcoxon variance errors (cures D1)
    domain_counts = adata_curr.obs[domain_col].value_counts()
    min_spots = 3
    valid_domains = [str(g) for g, count in domain_counts.items() if count >= min_spots]
    tiny_domains = [str(g) for g, count in domain_counts.items() if count < min_spots]
    
    if len(tiny_domains) > 0:
        print(f"[Filter] Excluded {len(tiny_domains)} tiny cluster(s) with < {min_spots} spots from Wilcoxon testing: {tiny_domains}")

    # Select layer (use denoised imputed layer if available, else normalized .X)
    use_layer = 'imputed' if 'imputed' in adata_curr.layers else None
    layer_name = 'Denoised Imputed Expression' if use_layer == 'imputed' else 'Normalized Expression (.X)'
    print(f"[Analysis] Computing Wilcoxon Rank-Sum Tests across {len(valid_domains)} domains using [{layer_name}]...")

    try:
        sc.tl.rank_genes_groups(
            adata_curr,
            groupby=domain_col,
            groups=valid_domains,
            layer=use_layer,
            method='wilcoxon',
            pts=True
        )

        marker_df = sc.get.rank_genes_groups_df(adata_curr, group=None)

        # Save full biomarker table to CSV
        save_path = os.path.join(BIOMARKERS_DIR, f"DualGate_DEC_markers_{d_name}.csv")
        marker_df.to_csv(save_path, index=False)
        print(f"[Saved] Full marker table ({len(marker_df):,} rows) exported to: {save_path}\\n")

        all_markers_dict[d_name] = marker_df

        # -------------------------------------------------------------
        # Clean Formatted DataFrame Display (Colab / Jupyter Interactive Table)
        # -------------------------------------------------------------
        unique_groups = sorted(marker_df['group'].unique(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        summary_rows = []
        top_markers_dict = {}

        for grp in unique_groups:
            sub = marker_df[marker_df['group'] == grp].head(5)
            n_spots = int((adata_curr.obs[domain_col] == grp).sum())
            pct_spots = (n_spots / adata_curr.n_obs) * 100.0

            row_dict = {
                'Spatial Domain': f"Domain {grp}",
                'Spots (Count / %)': f"{n_spots:,} ({pct_spots:.1f}%)"
            }
            for rank, (_, row) in enumerate(sub.iterrows(), 1):
                gene = row['names']
                score = row['scores']
                logfc = row.get('logfoldchanges', None)
                if logfc is not None and not np.isnan(logfc):
                    row_dict[f"Top {rank} Marker"] = f"{gene} (Z={score:.1f}, FC={logfc:.2f})"
                else:
                    row_dict[f"Top {rank} Marker"] = f"{gene} (Z={score:.1f})"

            summary_rows.append(row_dict)
            
            # Select top 3 valid genes for DotPlot
            valid_genes = [g for g in sub['names'] if g in adata_curr.var_names][:3]
            if len(valid_genes) > 0:
                top_markers_dict[f"Domain {grp}"] = valid_genes

        df_summary = pd.DataFrame(summary_rows)
        print(f"--- Top 5 Distinguishing Biomarkers per Domain: {d_name} ---")
        try:
            from IPython.display import display
            display(df_summary)
        except Exception:
            print(df_summary.to_string(index=False))

    except Exception as e:
        print(f"[Error] Biomarker Wilcoxon test failed for {d_name}: {e}")

    # -------------------------------------------------------------
    # Visual 1: Publication-Quality Biomarker DotPlot (Independent Try-Except)
    # -------------------------------------------------------------
    try:
        if 'top_markers_dict' in locals() and len(top_markers_dict) > 0:
            print(f"\\n[Visualization] Rendering Marker Gene DotPlot for {d_name}...")
            dp = sc.pl.dotplot(
                adata_curr,
                var_names=top_markers_dict,
                groupby=domain_col,
                categories_order=valid_domains,
                standard_scale='var',
                cmap='Blues',
                title=f"DualGate-DEC: Distinguishing Biomarkers across Spatial Domains ({d_name})",
                show=False,
                return_fig=True
            )

            fig_dot = dp.get_axes()['mainplot_ax'].get_figure()
            save_dot_path = os.path.join(VISUALS_DIR, f"DualGate_DEC_biomarker_dotplot_{d_name}.png")
            fig_dot.savefig(save_dot_path, dpi=300, bbox_inches='tight')
            print(f"   [Figure Saved] Biomarker dotplot saved to: {save_dot_path}")
            plt.show()
    except Exception as e:
        print(f"   [Notice] DotPlot rendering notice for {d_name}: {e}")

    # -------------------------------------------------------------
    # Visual 2: Anatomical Layer Concordance Heatmap (Independent Try-Except)
    # -------------------------------------------------------------
    try:
        gt_series = adata_curr.obs.get('ground_truth', None)
        if gt_series is not None and gt_series.dropna().nunique() > 1:
            print(f"[Visualization] Rendering Anatomical Layer Concordance Heatmap for {d_name}...")
            # Filter unannotated
            annotated_mask = gt_series.notna() & (gt_series != 'nan') & (gt_series != '-1')
            if annotated_mask.sum() > 0:
                ct = pd.crosstab(gt_series[annotated_mask], adata_curr.obs.loc[annotated_mask, domain_col], normalize='index') * 100.0

                fig_ct, ax_ct = plt.subplots(figsize=(max(8, n_domains * 1.1), max(5, len(ct.index) * 0.7)))
                im = ax_ct.imshow(ct.values, cmap='YlGnBu', aspect='auto', vmin=0, vmax=100)

                ax_ct.set_xticks(range(len(ct.columns)))
                ax_ct.set_xticklabels([f"Domain {c}" for c in ct.columns], rotation=30, fontsize=10)
                ax_ct.set_yticks(range(len(ct.index)))
                ax_ct.set_yticklabels(ct.index, fontsize=10)
                ax_ct.set_xlabel("DualGate-DEC Discovered Domains", fontweight='bold', fontsize=11)
                ax_ct.set_ylabel("Ground Truth Manual Annotations", fontweight='bold', fontsize=11)
                ax_ct.set_title(f"{d_name}\\nAnatomical Layer Concordance Heatmap (%)", fontweight='bold', fontsize=12)

                divider = make_axes_locatable(ax_ct)
                cax = divider.append_axes("right", size="4%", pad=0.08)
                cbar = fig_ct.colorbar(im, cax=cax)
                cbar.set_label("Layer Overlap Concordance (%)", fontsize=10)

                # Annotate numerical percentages in each cell
                for r in range(ct.shape[0]):
                    for c in range(ct.shape[1]):
                        val = ct.values[r, c]
                        if val >= 5.0:
                            ax_ct.text(
                                c, r, f"{val:.1f}%",
                                ha='center', va='center',
                                color='white' if val > 55 else 'black',
                                fontsize=9, fontweight='bold'
                            )

                plt.tight_layout()
                save_ct_path = os.path.join(VISUALS_DIR, f"DualGate_DEC_domain_concordance_{d_name}.png")
                plt.savefig(save_ct_path, dpi=300, bbox_inches='tight')
                print(f"   [Figure Saved] Layer concordance heatmap saved to: {save_ct_path}")
                plt.show()
    except Exception as e:
        print(f"   [Notice] Layer concordance rendering notice for {d_name}: {e}")

print("\\n" + "="*85)
print(" BIOMARKER DISCOVERY & VISUALIZATION COMPLETE FOR ALL DATASETS")
print("="*85 + "\\n")
'''
    nb['cells'][14]['source'] = to_nb_lines(cell14_code)

    # Validate AST across all code cells
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!')])
            ast.parse(code)

    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)

    print(f"[Success] All fixes applied and AST validated for {nb_path}!")

update_notebook("DualGate_DEC/DualGate_DEC.ipynb")
update_notebook("Final_Model/DualGate_DEC.ipynb")
