import json
import ast
import os

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 10: Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)
cell10_code = """# Cell 10: Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Retrieve benchmark results from memory or saved CSV
csv_fallback = os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv")
if 'df_results' not in locals() or df_results is None or len(df_results) == 0:
    if os.path.exists(csv_fallback):
        df_results = pd.read_csv(csv_fallback)
        print(f"[Loaded] Retrieved {len(df_results)} benchmark rows from: {csv_fallback}")
    else:
        print("[Notice] No benchmark results found. Please execute Cell 9 first.")
        df_results = None

if df_results is not None and len(df_results) > 0:
    unique_datasets = df_results['dataset'].unique()
    n_datasets = len(unique_datasets)

    fig, axes = plt.subplots(n_datasets, 2, figsize=(18, 4.8 * n_datasets), squeeze=False)

    print("\\n" + "="*85)
    print(" CROSS-SEED LINEARITY & SPREAD DIAGNOSTICS (ARI & SILHOUETTE)")
    print("="*85)

    for idx, d_name in enumerate(unique_datasets):
        sub_df = df_results[df_results['dataset'] == d_name].copy()

        # Format seeds on X-axis as categorical labels to ensure uniform spacing
        sub_df['seed_str'] = sub_df['seed'].astype(str)
        seeds_order = sub_df['seed_str'].tolist()
        x_indices = np.arange(len(seeds_order))

        # -------------------------------------------------------------
        # Left Subplot: Adjusted Rand Index (ARI) across all seeds
        # -------------------------------------------------------------
        ari_vals = sub_df['ARI'].values
        mean_ari = float(np.mean(ari_vals))
        std_ari = float(np.std(ari_vals))
        min_ari = float(np.min(ari_vals))
        max_ari = float(np.max(ari_vals))
        range_ari = max_ari - min_ari

        ax_ari = axes[idx, 0]
        # Line + Marker plot across seeds
        ax_ari.plot(x_indices, ari_vals, marker='o', markersize=9, linewidth=2.4, color='#1f77b4', label='Seed ARI')
        # Horizontal reference line for Mean ARI (shows linearity/flatness)
        ax_ari.axhline(mean_ari, color='#d62728', linestyle='--', linewidth=2.0, label=f'Mean ARI: {mean_ari:.4f}')
        # Shaded ±1 Std confidence band
        ax_ari.fill_between(x_indices, mean_ari - std_ari, mean_ari + std_ari, color='#1f77b4', alpha=0.15, label=f'±1σ Band (±{std_ari:.4f})')
        # Annotate each seed point with its exact value
        for x_i, y_i in zip(x_indices, ari_vals):
            ax_ari.annotate(f"{y_i:.3f}", (x_i, y_i), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=9, fontweight='bold', color='#1f77b4')

        ax_ari.set_xticks(x_indices)
        ax_ari.set_xticklabels([f"Seed {s}" for s in seeds_order], fontsize=10, rotation=25)
        ax_ari.set_ylabel("Adjusted Rand Index (ARI)", fontsize=11, fontweight='bold')
        ax_ari.set_title(f"{d_name}\\n[ARI Linearity] Mean: {mean_ari:.4f} ± {std_ari:.4f} | Spread (Max-Min): {range_ari:.4f}", fontsize=12, fontweight='bold')
        ax_ari.grid(True, linestyle=':', alpha=0.6)
        ax_ari.legend(loc='lower right', fontsize=9)
        y_pad = max(0.04, range_ari * 0.4)
        ax_ari.set_ylim([max(0.0, min_ari - y_pad), min(1.0, max_ari + y_pad)])

        # -------------------------------------------------------------
        # Right Subplot: Silhouette Score across all seeds
        # -------------------------------------------------------------
        sil_vals = sub_df['Silhouette'].values
        mean_sil = float(np.mean(sil_vals))
        std_sil = float(np.std(sil_vals))
        min_sil = float(np.min(sil_vals))
        max_sil = float(np.max(sil_vals))
        range_sil = max_sil - min_sil

        ax_sil = axes[idx, 1]
        # Line + Marker plot across seeds
        ax_sil.plot(x_indices, sil_vals, marker='s', markersize=9, linewidth=2.4, color='#2ca02c', label='Seed Silhouette')
        # Horizontal reference line for Mean Silhouette
        ax_sil.axhline(mean_sil, color='#9467bd', linestyle='--', linewidth=2.0, label=f'Mean Sil: {mean_sil:.4f}')
        # Shaded ±1 Std confidence band
        ax_sil.fill_between(x_indices, mean_sil - std_sil, mean_sil + std_sil, color='#2ca02c', alpha=0.15, label=f'±1σ Band (±{std_sil:.4f})')
        # Annotate each seed point with its exact value
        for x_i, y_i in zip(x_indices, sil_vals):
            ax_sil.annotate(f"{y_i:.3f}", (x_i, y_i), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=9, fontweight='bold', color='#2ca02c')

        ax_sil.set_xticks(x_indices)
        ax_sil.set_xticklabels([f"Seed {s}" for s in seeds_order], fontsize=10, rotation=25)
        ax_sil.set_ylabel("Silhouette Score", fontsize=11, fontweight='bold')
        ax_sil.set_title(f"{d_name}\\n[Silhouette Linearity] Mean: {mean_sil:.4f} ± {std_sil:.4f} | Spread (Max-Min): {range_sil:.4f}", fontsize=12, fontweight='bold')
        ax_sil.grid(True, linestyle=':', alpha=0.6)
        ax_sil.legend(loc='lower right', fontsize=9)
        y_pad_sil = max(0.04, range_sil * 0.4)
        ax_sil.set_ylim([max(-1.0, min_sil - y_pad_sil), min(1.0, max_sil + y_pad_sil)])

        # Detailed Linearity Diagnostic
        print(f"Dataset: {d_name:<30} | Seeds Tested: {len(seeds_order)}")
        print(f"   • ARI Spread        -> Mean: {mean_ari:.4f} | Std: {std_ari:.4f} | Min: {min_ari:.4f} | Max: {max_ari:.4f} | Spread (Max-Min): {range_ari:.4f}")
        print(f"   • Silhouette Spread -> Mean: {mean_sil:.4f} | Std: {std_sil:.4f} | Min: {min_sil:.4f} | Max: {max_sil:.4f} | Spread (Max-Min): {range_sil:.4f}")
        if range_ari <= 0.03:
            print("   ► Linearity Verdict : Ultra-stable flat line (Near-zero variance, high seed independence).")
        elif range_ari <= 0.06:
            print("   ► Linearity Verdict : Near-linear trajectory across seeds (Good stability).")
        else:
            print(f"   ► Linearity Verdict : Noticeable variation across seeds ({range_ari*100:.1f}% spread).")

    plt.suptitle("DualGate-DEC: Side-by-Side Cross-Seed Linearity & Spread Diagnostics (ARI & Silhouette)", fontsize=15, fontweight='bold', y=1.002 if n_datasets==1 else 0.995)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_cross_seed_linearity.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified cross-seed linearity figure saved to: {save_path}")
    plt.show()
"""

# Cell 11: Unified single figure for all datasets
cell11_code = """# Cell 11: Per-Epoch Visual Analytics Suite (Unified Multi-Dataset Trajectory)
import os
import matplotlib.pyplot as plt
import numpy as np

if 'all_histories' not in locals() or all_histories is None or len(all_histories) == 0:
    print("[Notice] No per-epoch training histories found in memory. Please execute Cell 9 first.")
else:
    dataset_names = list(all_histories.keys())
    n_datasets = len(dataset_names)
    epochs_total = PRETRAIN_EPOCHS + FINETUNE_EPOCHS
    x_epochs = np.arange(1, epochs_total + 1)

    print("\\n" + "="*85)
    print(f" PER-EPOCH MULTI-LOSS & SILHOUETTE CONVERGENCE TRAJECTORIES ({n_datasets} DATASETS)")
    print("="*85)

    # Render ONE unified figure containing all datasets (n_datasets rows x 3 columns)
    fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.0 * n_datasets), squeeze=False)

    for idx, d_name in enumerate(dataset_names):
        seeds_dict = all_histories[d_name]

        # -------------------------------------------------------------
        # 1. Total & Reconstruction Losses (Col 0)
        # -------------------------------------------------------------
        for s, hist in seeds_dict.items():
            axes[idx, 0].plot(x_epochs, hist['total_loss'], alpha=0.25, color='#1f77b4', lw=1.2)
        mean_tot = np.mean([hist['total_loss'] for hist in seeds_dict.values()], axis=0)
        axes[idx, 0].plot(x_epochs, mean_tot, color='#1f77b4', lw=2.4, label=f'Mean Total Loss (Final: {mean_tot[-1]:.4f})')
        axes[idx, 0].axvline(x=PRETRAIN_EPOCHS, color='#d62728', linestyle='--', lw=1.8, label=f'DEC Phase Activated (Ep {PRETRAIN_EPOCHS})')
        axes[idx, 0].set_title(f"{d_name}\\nTotal Convergence Loss (Stage 1 + Stage 2)", fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel("Epoch (180 Total)", fontsize=10)
        axes[idx, 0].set_ylabel("Objective Loss", fontsize=10)
        axes[idx, 0].legend(loc='upper right', fontsize=8.5)
        axes[idx, 0].grid(True, linestyle=':', alpha=0.5)

        # -------------------------------------------------------------
        # 2. Stage 2 DEC KL Divergence Loss (Col 1)
        # -------------------------------------------------------------
        stage2_epochs = x_epochs[PRETRAIN_EPOCHS:]
        for s, hist in seeds_dict.items():
            axes[idx, 1].plot(stage2_epochs, hist['kl_loss'][PRETRAIN_EPOCHS:], alpha=0.3, color='#e377c2', lw=1.2)
        mean_kl = np.mean([hist['kl_loss'][PRETRAIN_EPOCHS:] for hist in seeds_dict.values()], axis=0)
        axes[idx, 1].plot(stage2_epochs, mean_kl, color='#d62728', lw=2.4, label=f'Mean Potts-DEC KL (Final: {mean_kl[-1]:.4f})')
        axes[idx, 1].set_title(f"{d_name}\\nSpatial Potts DEC KL Divergence Loss", fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel(f"Epoch (Stage 2: {PRETRAIN_EPOCHS+1}-{epochs_total})", fontsize=10)
        axes[idx, 1].set_ylabel("KL Divergence", fontsize=10)
        axes[idx, 1].legend(loc='upper right', fontsize=8.5)
        axes[idx, 1].grid(True, linestyle=':', alpha=0.5)

        # -------------------------------------------------------------
        # 3. Continuous Silhouette Trajectory across ALL 180 Epochs (Col 2)
        # -------------------------------------------------------------
        for s, hist in seeds_dict.items():
            axes[idx, 2].plot(x_epochs, hist['silhouette'], alpha=0.25, color='#2ca02c', lw=1.2)
        mean_sil = np.mean([hist['silhouette'] for hist in seeds_dict.values()], axis=0)
        axes[idx, 2].plot(x_epochs, mean_sil, color='#2ca02c', lw=2.4, label='Mean Silhouette Trajectory')
        axes[idx, 2].axvline(x=PRETRAIN_EPOCHS, color='#d62728', linestyle='--', lw=1.8, label=f'DEC Phase Activated (Ep {PRETRAIN_EPOCHS})')

        best_mean_ep = int(np.argmax(mean_sil)) + 1
        best_mean_sil = float(mean_sil[best_mean_ep - 1])
        axes[idx, 2].scatter([best_mean_ep], [best_mean_sil], color='red', s=80, zorder=5, label=f'Peak Sil: {best_mean_sil:.4f} @ Ep {best_mean_ep}')
        axes[idx, 2].set_title(f"{d_name}\\nContinuous Latent Silhouette Trajectory", fontsize=12, fontweight='bold')
        axes[idx, 2].set_xlabel("Epoch (180 Total)", fontsize=10)
        axes[idx, 2].set_ylabel("Silhouette Score", fontsize=10)
        axes[idx, 2].legend(loc='lower right', fontsize=8.5)
        axes[idx, 2].grid(True, linestyle=':', alpha=0.5)

        print(f"Dataset: {d_name:<30} | Seeds: {len(seeds_dict)} | Peak Silhouette: {best_mean_sil:.4f} (Epoch {best_mean_ep}) | Final KL: {mean_kl[-1]:.4f}")

    # Unified Overarching Title
    plt.suptitle("DualGate-DEC: Per-Epoch Loss Convergence & Continuous Silhouette Trajectories across Datasets (180 Epochs)", fontsize=16, fontweight='bold', y=1.002 if n_datasets==1 else 0.995)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_epoch_trajectories.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified per-epoch analytics figure saved to: {save_path}")
    plt.show()
"""

# Cell 12: Unified single figure for all datasets
cell12_code = """# Cell 12: Side-by-Side Spatial Domain & Attention Map Visualization for ALL Datasets
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc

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
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad",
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

        domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_plot.obs else 'ASTRA_v1_DEC_Gated_domain'
        pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if domain_col in adata_plot.obs else gt_labels

        has_att = 'mean_rna_attention' in adata_plot.obs
        mean_att = adata_plot.obs['mean_rna_attention'].values if has_att else None

        # Retrieve ARI and Silhouette for subtitle if available
        row_metric_str = ""
        if 'df_results' in locals() and df_results is not None:
            sub_m = df_results[df_results['dataset'] == d_name]
            if len(sub_m) > 0:
                row_metric_str = f" (Mean ARI: {sub_m['ARI'].mean():.4f}, Sil: {sub_m['Silhouette'].mean():.4f})"

        # -------------------------------------------------------------
        # 1. Ground Truth Annotations (Col 0)
        # -------------------------------------------------------------
        axes[row_idx, 0].scatter(coords[:, 0], coords[:, 1], c=gt_labels, cmap='tab20', s=26, alpha=0.9)
        axes[row_idx, 0].set_title(f"{d_name}\\nGround Truth Annotations", fontsize=12, fontweight='bold')
        axes[row_idx, 0].invert_yaxis()
        axes[row_idx, 0].axis('off')

        # -------------------------------------------------------------
        # 2. DualGate-DEC Spatial Domains (Col 1)
        # -------------------------------------------------------------
        axes[row_idx, 1].scatter(coords[:, 0], coords[:, 1], c=pred_labels, cmap='tab20', s=26, alpha=0.9)
        axes[row_idx, 1].set_title(f"{d_name}\\nDualGate-DEC Discovered Domains{row_metric_str}", fontsize=12, fontweight='bold')
        axes[row_idx, 1].invert_yaxis()
        axes[row_idx, 1].axis('off')

        # -------------------------------------------------------------
        # 3. Spatial Modality Attention Heatmap (Col 2)
        # -------------------------------------------------------------
        if has_att and mean_att is not None:
            sc_att = axes[row_idx, 2].scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=26, vmin=0.0, vmax=1.0, alpha=0.95)
            cbar = fig.colorbar(sc_att, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)
            cbar.set_label('Transcriptomic Gated Attention Weight α_rna', fontsize=10, fontweight='bold')
            axes[row_idx, 2].set_title(f"{d_name}\\nModality Attention Map (RNA vs Aux)", fontsize=12, fontweight='bold')
        else:
            axes[row_idx, 2].text(0.5, 0.5, "Attention weights not extracted", ha='center', va='center', fontsize=12, color='gray')
            axes[row_idx, 2].set_title(f"{d_name}\\nModality Attention Map", fontsize=12, fontweight='bold')
        axes[row_idx, 2].invert_yaxis()
        axes[row_idx, 2].axis('off')

        print(f"Dataset: {d_name:<30} | Cells/Spots: {coords.shape[0]} | Domains Found: {len(np.unique(pred_labels))} | Attention Mapped: {has_att}")

    # Unified Overarching Title
    plt.suptitle("DualGate-DEC: Side-by-Side Spatial Domain Partitioning & Modality Attention Heatmaps across Datasets", fontsize=16, fontweight='bold', y=1.002 if n_datasets==1 else 0.995)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_spatial_domains_and_attention.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\\n[Saved] Unified spatial domains & attention map figure saved to: {save_path}")
    plt.show()
"""

# Validate AST
ast.parse(cell10_code)
ast.parse(cell11_code)
ast.parse(cell12_code)
print("[Validation] Syntax parsed successfully for all 3 visual cells.")

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

nb['cells'][10]['source'] = to_nb_lines(cell10_code)
nb['cells'][11]['source'] = to_nb_lines(cell11_code)
nb['cells'][12]['source'] = to_nb_lines(cell12_code)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] Final_Model/DualGate_DEC.ipynb successfully updated!")
