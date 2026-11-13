import json

notebook_path = r'DualGate_DEC\DualGate_DEC_Final_Output_PDF.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cell_10_code = """# Cell 10: Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Auto-locate output directories across local, workspace, and Colab environments
def find_output_dir():
    candidates = [
        locals().get('OUTPUT_DIR', None),
        globals().get('OUTPUT_DIR', None),
        "DualGate_DEC_outputs",
        os.path.join("Outputs", "DualGate_DEC_outputs_30-Sep-2026_04-05-54AM"),
        os.path.join("DualGate_DEC", "Outputs", "DualGate_DEC_outputs_30-Sep-2026_04-05-54AM"),
        os.path.join("..", "DualGate_DEC", "Outputs", "DualGate_DEC_outputs_30-Sep-2026_04-05-54AM"),
    ]
    for pattern in ["Outputs/DualGate_DEC_outputs*", "DualGate_DEC/Outputs/DualGate_DEC_outputs*", "../Outputs/DualGate_DEC_outputs*"]:
        candidates.extend(glob.glob(pattern))
    for c in candidates:
        if c and os.path.exists(c) and (
            os.path.exists(os.path.join(c, "results")) or 
            os.path.exists(os.path.join(c, "DualGate_DEC_benchmark_results.csv"))
        ):
            return os.path.abspath(c)
    return "DualGate_DEC_outputs"

OUTPUT_DIR = find_output_dir()
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers")
for d in [OUTPUT_DIR, RESULTS_DIR, VISUALS_DIR, BIOMARKERS_DIR]:
    os.makedirs(d, exist_ok=True)

# Helper function to export both PNG and vector PDF (300 DPI publication quality)
def save_figure_multiformat(fig_or_plt, base_path_no_ext, dpi=300):
    png_path = f"{base_path_no_ext}.png"
    pdf_path = f"{base_path_no_ext}.pdf"
    fig_or_plt.savefig(png_path, dpi=dpi, bbox_inches='tight')
    fig_or_plt.savefig(pdf_path, dpi=dpi, bbox_inches='tight')
    print(f"   ► [Saved PNG]: {png_path}")
    print(f"   ► [Saved PDF]: {pdf_path}")

# Retrieve benchmark results from memory or saved CSV
csv_candidates = [
    os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_results.csv"),
    os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv"),
    os.path.join("DualGate_DEC_outputs", "results", "DualGate_DEC_benchmark_results.csv"),
    os.path.join("DualGate_DEC_outputs", "DualGate_DEC_benchmark_results.csv")
]
for pattern in ["**/DualGate_DEC_benchmark_results.csv"]:
    csv_candidates.extend(glob.glob(pattern, recursive=True))

csv_fallback = next((p for p in csv_candidates if p and os.path.exists(p)), None)
if 'df_results' not in locals() or df_results is None or len(df_results) == 0:
    if csv_fallback is not None and os.path.exists(csv_fallback):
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
        ax_sil.set_ylabel("Silhouette Score (Latent Separation)", fontsize=11, fontweight='bold')
        ax_sil.set_title(f"{d_name}\\n[Silhouette Linearity] Mean: {mean_sil:.4f} ± {std_sil:.4f} | Spread (Max-Min): {range_sil:.4f}", fontsize=12, fontweight='bold')
        ax_sil.grid(True, linestyle=':', alpha=0.6)
        ax_sil.legend(loc='lower right', fontsize=9)
        y_pad = max(0.04, range_sil * 0.4)
        ax_sil.set_ylim([max(-1.0, min_sil - y_pad), min(1.0, max_sil + y_pad)])

        # Print concise numeric summary for this dataset
        print(f"Dataset: {d_name:<30} | Seeds: {len(seeds_order)} | ARI: {mean_ari:.4f} ± {std_ari:.4f} (Spread: {range_ari:.4f}) | Sil: {mean_sil:.4f} ± {std_sil:.4f}")
        if range_ari < 0.05:
            print(f"   ► Linearity Verdict : HIGHLY ROBUST & FLAT (spread < 5% across random seeds).")
        elif range_ari < 0.10:
            print(f"   ► Linearity Verdict : MODERATELY FLAT (spread < 10% across random seeds).")
        else:
            print(f"   ► Linearity Verdict : Noticeable variation across seeds ({range_ari*100:.1f}% spread).")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Side-by-Side Cross-Seed Linearity & Spread Diagnostics (ARI & Silhouette)", fontsize=16, fontweight='bold', y=0.995)
    
    # Export in BOTH formats (PNG & PDF)
    base_save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_cross_seed_linearity")
    save_figure_multiformat(plt, base_save_path, dpi=300)
    plt.show()
"""

cell_11_code = """# Cell 11: Per-Epoch Visual Analytics Suite (Unified Multi-Dataset Trajectory)
import os
import glob
import pickle
import matplotlib.pyplot as plt
import numpy as np

# Ensure directory resolution & multiformat save function
OUTPUT_DIR = find_output_dir() if 'find_output_dir' in locals() else (OUTPUT_DIR if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'save_figure_multiformat' not in locals():
    def save_figure_multiformat(fig_or_plt, base_path_no_ext, dpi=300):
        png_path = f"{base_path_no_ext}.png"
        pdf_path = f"{base_path_no_ext}.pdf"
        fig_or_plt.savefig(png_path, dpi=dpi, bbox_inches='tight')
        fig_or_plt.savefig(pdf_path, dpi=dpi, bbox_inches='tight')
        print(f"   ► [Saved PNG]: {png_path}")
        print(f"   ► [Saved PDF]: {pdf_path}")

# Check if histories are already in memory, or if a saved history pickle exists
if 'all_histories' not in locals() or all_histories is None or len(all_histories) == 0:
    hist_candidates = [
        os.path.join(RESULTS_DIR, "all_histories.pkl"),
        os.path.join(OUTPUT_DIR, "all_histories.pkl")
    ]
    for p in glob.glob("**/all_histories.pkl", recursive=True):
        hist_candidates.append(p)
    pkl_found = next((p for p in hist_candidates if os.path.exists(p)), None)
    if pkl_found:
        try:
            with open(pkl_found, 'rb') as f:
                all_histories = pickle.load(f)
            print(f"[Loaded] Retrieved per-epoch histories from: {pkl_found}")
        except Exception:
            all_histories = None

# If per-epoch histories are available, render full trajectory plots
if 'all_histories' in locals() and all_histories is not None and len(all_histories) > 0:
    dataset_names = list(all_histories.keys())
    n_datasets = len(dataset_names)
    pretrain_ep = PRETRAIN_EPOCHS if 'PRETRAIN_EPOCHS' in locals() else 80
    finetune_ep = FINETUNE_EPOCHS if 'FINETUNE_EPOCHS' in locals() else 100
    epochs_total = pretrain_ep + finetune_ep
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
        axes[idx, 0].axvline(x=pretrain_ep, color='#d62728', linestyle='--', lw=1.8, label=f'DEC Phase Activated (Ep {pretrain_ep})')
        axes[idx, 0].set_title(f"{d_name}\\nTotal Convergence Loss (Stage 1 + Stage 2)", fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel("Epoch (180 Total)", fontsize=10)
        axes[idx, 0].set_ylabel("Objective Loss", fontsize=10)
        axes[idx, 0].legend(loc='upper right', fontsize=8.5)
        axes[idx, 0].grid(True, linestyle=':', alpha=0.5)

        # -------------------------------------------------------------
        # 2. Stage 2 DEC KL Divergence Loss (Col 1)
        # -------------------------------------------------------------
        stage2_epochs = x_epochs[pretrain_ep:]
        for s, hist in seeds_dict.items():
            axes[idx, 1].plot(stage2_epochs, hist['kl_loss'][pretrain_ep:], alpha=0.3, color='#e377c2', lw=1.2)
        mean_kl = np.mean([hist['kl_loss'][pretrain_ep:] for hist in seeds_dict.values()], axis=0)
        axes[idx, 1].plot(stage2_epochs, mean_kl, color='#d62728', lw=2.4, label=f'Mean Potts-DEC KL (Final: {mean_kl[-1]:.4f})')
        axes[idx, 1].set_title(f"{d_name}\\nSpatial Potts DEC KL Divergence Loss", fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel(f"Epoch (Stage 2: {pretrain_ep+1}-{epochs_total})", fontsize=10)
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
        axes[idx, 2].axvline(x=pretrain_ep, color='#d62728', linestyle='--', lw=1.8, label=f'DEC Phase Activated (Ep {pretrain_ep})')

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
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Per-Epoch Loss Convergence & Continuous Silhouette Trajectories across Datasets (180 Epochs)", fontsize=16, fontweight='bold', y=0.995)
    
    # Save in BOTH formats (PNG & PDF)
    base_save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_epoch_trajectories")
    save_figure_multiformat(plt, base_save_path, dpi=300)
    plt.show()

    # Persist histories to disk for fast reload in future notebook sessions
    save_hist_path = os.path.join(RESULTS_DIR, "all_histories.pkl")
    try:
        with open(save_hist_path, 'wb') as f:
            pickle.dump(all_histories, f)
        print(f"[Saved] Persisted all_histories to: {save_hist_path}")
    except Exception:
        pass

else:
    # Model was not re-run in current session; locate previously generated trajectory image and export PDF
    png_candidates = [
        os.path.join(VISUALS_DIR, "DualGate_DEC_epoch_trajectories.png"),
        os.path.join(OUTPUT_DIR, "DualGate_DEC_epoch_trajectories.png")
    ]
    for p in glob.glob("**/DualGate_DEC_epoch_trajectories.png", recursive=True):
        png_candidates.append(p)

    existing_png = next((p for p in png_candidates if os.path.exists(p)), None)
    if existing_png:
        print(f"[Loaded Existing Visual] Found previously computed trajectory figure at:\\n  '{existing_png}'")
        from PIL import Image
        img = Image.open(existing_png)
        pdf_path = os.path.join(VISUALS_DIR, "DualGate_DEC_epoch_trajectories.pdf")
        if img.mode != 'RGB':
            img_rgb = img.convert('RGB')
        else:
            img_rgb = img
        img_rgb.save(pdf_path, "PDF", resolution=300.0)
        print(f"   ► [Saved PNG]: {existing_png}")
        print(f"   ► [Saved PDF]: {pdf_path}")

        # Display image inside notebook
        fig, ax = plt.subplots(figsize=(18, 9))
        ax.imshow(img)
        ax.axis('off')
        plt.title("DualGate-DEC: Per-Epoch Loss Convergence & Continuous Silhouette Trajectories across Datasets (180 Epochs)", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    else:
        print("[Notice] No per-epoch training histories found in memory or on disk. Please execute Cell 9 first if you wish to generate trajectories from scratch.")
"""

cell_12_code = """# Cell 12: Side-by-Side Spatial Domain & Attention Map Visualization for ALL Datasets (Unified Figure)
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc

OUTPUT_DIR = find_output_dir() if 'find_output_dir' in locals() else (OUTPUT_DIR if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'save_figure_multiformat' not in locals():
    def save_figure_multiformat(fig_or_plt, base_path_no_ext, dpi=300):
        png_path = f"{base_path_no_ext}.png"
        pdf_path = f"{base_path_no_ext}.pdf"
        fig_or_plt.savefig(png_path, dpi=dpi, bbox_inches='tight')
        fig_or_plt.savefig(pdf_path, dpi=dpi, bbox_inches='tight')
        print(f"   ► [Saved PNG]: {png_path}")
        print(f"   ► [Saved PDF]: {pdf_path}")

# Retrieve benchmark metrics if not in memory (for panel subtitles)
if 'df_results' not in locals() or df_results is None:
    csv_candidates = [
        os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_results.csv"),
        os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv")
    ]
    for p in glob.glob("**/DualGate_DEC_benchmark_results.csv", recursive=True):
        csv_candidates.append(p)
    csv_fallback = next((p for p in csv_candidates if os.path.exists(p)), None)
    if csv_fallback:
        df_results = pd.read_csv(csv_fallback)

# Resolve dataset list to visualize
datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'df_results' in locals() and df_results is not None and len(df_results) > 0:
    datasets_to_plot = list(df_results['dataset'].unique())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    # Scan RESULTS_DIR for h5ad files
    h5ad_matches = glob.glob(os.path.join(RESULTS_DIR, "DualGate_DEC_adata_*.h5ad"))
    for f in h5ad_matches:
        d = os.path.basename(f).replace("DualGate_DEC_adata_", "").replace(".h5ad", "")
        datasets_to_plot.append(d)
    if len(datasets_to_plot) == 0 and 'CHOICES' in locals() and 'DATASET_INDICES' in locals():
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
        for p in glob.glob(f"**/DualGate_DEC_adata_{d_name}.h5ad", recursive=True):
            candidate_paths.append(p)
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
    print("[Notice] No spatial domain AnnData objects available to render. Please check RESULTS_DIR or run Cell 9 first.")
else:
    valid_datasets = list(loaded_adatas.keys())
    n_datasets = len(valid_datasets)

    print("\\n" + "="*85)
    print(f" SPATIAL DOMAIN PARTITIONING & MODALITY ATTENTION VISUALIZATION ({n_datasets} DATASETS)")
    print("="*85)

    # Render ONE unified figure containing all datasets (n_datasets rows x 3 columns)
    # Uses natural auto-aspect (without set_aspect('equal')) to prevent A1/D1 from shrinking
    fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.2 * n_datasets), squeeze=False)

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
                    row_metric_str = f" (Best ARI Seed: {top_row['seed']} | ARI: {top_row['ARI']:.4f}, Sil: {top_row['Silhouette']:.4f})"
        elif seed_label is not None:
            row_metric_str = f" (Seed: {seed_label})"

        # -------------------------------------------------------------
        # 1. Ground Truth Annotations (Col 0)
        # -------------------------------------------------------------
        ax0 = axes[row_idx, 0]
        if gt_series is not None and gt_series.nunique() > 1:
            valid_mask = (gt_series != 'nan') & (gt_series != '-1') & (gt_series.notna())
            is_bg = ~valid_mask
            if is_bg.sum() > 0:
                ax0.scatter(coords[is_bg, 0], coords[is_bg, 1], c='#e0e0e0', s=16, alpha=0.35, label='Unannotated')
            ax0.scatter(coords[valid_mask, 0], coords[valid_mask, 1], c=gt_labels[valid_mask], cmap='tab20', s=20, alpha=0.9)
            ax0.set_title(f"{d_name}\\nGround Truth Annotations", fontsize=12, fontweight='bold')
        else:
            ax0.scatter(coords[:, 0], coords[:, 1], c='#999999', s=16, alpha=0.5)
            ax0.set_title(f"{d_name}\\nGround Truth (Unannotated)", fontsize=12, fontweight='bold')
        ax0.invert_yaxis()
        ax0.set_xticks([])
        ax0.set_yticks([])

        # -------------------------------------------------------------
        # 2. DualGate-DEC Discovered Spatial Domains (Col 1)
        # -------------------------------------------------------------
        ax1 = axes[row_idx, 1]
        ax1.scatter(coords[:, 0], coords[:, 1], c=pred_labels, cmap='tab20', s=20, alpha=0.9)
        ax1.invert_yaxis()
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title(f"{d_name}\\nDualGate-DEC Domains{row_metric_str}", fontsize=12, fontweight='bold')

        # -------------------------------------------------------------
        # 3. Continuous RNA Modality Attention Gate Intensity (Col 2)
        # -------------------------------------------------------------
        ax2 = axes[row_idx, 2]
        if mean_att is not None:
            sc_att = ax2.scatter(coords[:, 0], coords[:, 1], c=mean_att, cmap='coolwarm', s=20, vmin=0.0, vmax=1.0, alpha=0.95)
            ax2.invert_yaxis()
            ax2.set_xticks([])
            ax2.set_yticks([])
            ax2.set_title(f"{d_name}\\nModality Gate: RNA (Red) vs Aux (Blue)", fontsize=12, fontweight='bold')
            cb = fig.colorbar(sc_att, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)
            cb.set_label("RNA Gating Weight", fontsize=9.5)
        else:
            ax2.scatter(coords[:, 0], coords[:, 1], c='#cccccc', s=16, alpha=0.4)
            ax2.invert_yaxis()
            ax2.set_xticks([])
            ax2.set_yticks([])
            ax2.set_title(f"{d_name}\\nModality Gate (Not Available)", fontsize=12, fontweight='bold')

        print(f"Dataset: {d_name:<30} | Spots: {coords.shape[0]} | Domains Discovered: {len(np.unique(pred_labels))} | Attention Mapped: {has_att}")

    # Unified Overarching Title with breathing room
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Side-by-Side Spatial Domain Partitioning & Modality Attention Maps across Datasets (Best ARI Seed)", fontsize=16, fontweight='bold', y=0.995)

    # Save ONE unified figure containing all datasets in BOTH PNG and PDF formats
    base_save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_spatial_domains_and_attention")
    save_figure_multiformat(plt, base_save_path, dpi=300)
    plt.show()

print("\\n" + "="*85)
print(" SPATIAL DOMAIN & ATTENTION VISUALIZATION COMPLETE")
print("="*85 + "\\n")
"""

cell_13_code = """# Cell 13: Latent Embedding Manifold Projections (Side-by-Side UMAP Suite for ALL Datasets)
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc
from mpl_toolkits.axes_grid1 import make_axes_locatable

OUTPUT_DIR = find_output_dir() if 'find_output_dir' in locals() else (OUTPUT_DIR if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'save_figure_multiformat' not in locals():
    def save_figure_multiformat(fig_or_plt, base_path_no_ext, dpi=300):
        png_path = f"{base_path_no_ext}.png"
        pdf_path = f"{base_path_no_ext}.pdf"
        fig_or_plt.savefig(png_path, dpi=dpi, bbox_inches='tight')
        fig_or_plt.savefig(pdf_path, dpi=dpi, bbox_inches='tight')
        print(f"   ► [Saved PNG]: {png_path}")
        print(f"   ► [Saved PDF]: {pdf_path}")

# Retrieve benchmark metrics if not in memory
if 'df_results' not in locals() or df_results is None:
    csv_candidates = [
        os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_results.csv"),
        os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv")
    ]
    for p in glob.glob("**/DualGate_DEC_benchmark_results.csv", recursive=True):
        csv_candidates.append(p)
    csv_fallback = next((p for p in csv_candidates if os.path.exists(p)), None)
    if csv_fallback:
        df_results = pd.read_csv(csv_fallback)

# Resolve dataset list
datasets_to_plot = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_plot = list(all_dataset_adata.keys())
elif 'df_results' in locals() and df_results is not None and len(df_results) > 0:
    datasets_to_plot = list(df_results['dataset'].unique())
elif 'all_results' in locals() and len(all_results) > 0:
    datasets_to_plot = list(pd.DataFrame(all_results)['dataset'].unique())
elif 'all_histories' in locals() and len(all_histories) > 0:
    datasets_to_plot = list(all_histories.keys())
else:
    h5ad_matches = glob.glob(os.path.join(RESULTS_DIR, "DualGate_DEC_adata_*.h5ad"))
    for f in h5ad_matches:
        d = os.path.basename(f).replace("DualGate_DEC_adata_", "").replace(".h5ad", "")
        datasets_to_plot.append(d)
    if len(datasets_to_plot) == 0 and 'CHOICES' in locals() and 'DATASET_INDICES' in locals():
        datasets_to_plot = [CHOICES[i][0] for i in DATASET_INDICES]

# Filter datasets that have loadable adata containing latent embeddings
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
        for p in glob.glob(f"**/DualGate_DEC_adata_{d_name}.h5ad", recursive=True):
            candidate_paths.append(p)
        for p in candidate_paths:
            if p and os.path.exists(p):
                try:
                    adata_plot = sc.read_h5ad(p)
                    break
                except Exception:
                    pass

    emb_key = None
    if adata_plot is not None:
        if 'DualGate_DEC_emb' in adata_plot.obsm:
            emb_key = 'DualGate_DEC_emb'
        elif 'DualGate_DEC_latent' in adata_plot.obsm:
            emb_key = 'DualGate_DEC_latent'
            adata_plot.obsm['DualGate_DEC_emb'] = adata_plot.obsm['DualGate_DEC_latent']

    if adata_plot is not None and emb_key is not None:
        loaded_adatas[d_name] = adata_plot

if len(loaded_adatas) == 0:
    print("[Notice] No latent embeddings found to compute UMAP. Please execute Cell 9 first or ensure .h5ad files are present.")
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
    fig, axes = plt.subplots(n_datasets, 3, figsize=(21, 5.2 * n_datasets), squeeze=False)

    for row_idx, d_name in enumerate(valid_datasets):
        adata_plot = loaded_adatas[d_name]
        umap_coords = adata_plot.obsm['X_umap']

        gt_series = adata_plot.obs.get('ground_truth', None)
        gt_labels = pd.factorize(gt_series)[0] if gt_series is not None else np.zeros(umap_coords.shape[0])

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
                    row_metric_str = f" (Best ARI Seed: {top_row['seed']} | ARI: {top_row['ARI']:.4f}, Sil: {top_row['Silhouette']:.4f})"
        elif seed_label is not None:
            row_metric_str = f" (Seed: {seed_label})"

        # -------------------------------------------------------------
        # 1. Ground Truth Annotations in Latent UMAP (Col 0)
        # -------------------------------------------------------------
        ax0 = axes[row_idx, 0]
        if gt_series is not None and gt_series.nunique() > 1:
            valid_mask = (gt_series != 'nan') & (gt_series != '-1') & (gt_series.notna())
            is_bg = ~valid_mask
            if is_bg.sum() > 0:
                ax0.scatter(umap_coords[is_bg, 0], umap_coords[is_bg, 1], c='#e0e0e0', s=16, alpha=0.35, label='Unannotated')
            ax0.scatter(umap_coords[valid_mask, 0], umap_coords[valid_mask, 1], c=gt_labels[valid_mask], cmap='tab20', s=22, alpha=0.85)
            ax0.set_title(f"{d_name}\\nLatent UMAP: Ground Truth Annotations", fontsize=12, fontweight='bold')
        else:
            ax0.scatter(umap_coords[:, 0], umap_coords[:, 1], c='#999999', s=18, alpha=0.5)
            ax0.set_title(f"{d_name}\\nLatent UMAP: Unannotated", fontsize=12, fontweight='bold')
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
        if mean_att is not None:
            sc_att = ax2.scatter(umap_coords[:, 0], umap_coords[:, 1], c=mean_att, cmap='coolwarm', s=22, vmin=0.0, vmax=1.0, alpha=0.9)
            ax2.set_title(f"{d_name}\\nLatent UMAP: Modality Attention (RNA vs Aux)", fontsize=12, fontweight='bold')
            cb = fig.colorbar(sc_att, ax=ax2, orientation='vertical', fraction=0.046, pad=0.04)
            cb.set_label("RNA Gating Weight", fontsize=9.5)
        else:
            ax2.scatter(umap_coords[:, 0], umap_coords[:, 1], c='#cccccc', s=18, alpha=0.4)
            ax2.set_title(f"{d_name}\\nLatent UMAP: Modality Attention", fontsize=12, fontweight='bold')
        ax2.set_xlabel("UMAP 1", fontsize=10)
        ax2.set_ylabel("UMAP 2", fontsize=10)
        ax2.grid(True, linestyle=':', alpha=0.4)

        print(f"Dataset: {d_name:<30} | Manifold Spots: {umap_coords.shape[0]} | Clusters: {len(np.unique(pred_labels))} | Attention Mapped: {has_att}")

    # Unified Overarching Title with breathing room
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Latent Embedding Manifold Projections (UMAP) across Datasets (Best ARI Seed)", fontsize=16, fontweight='bold', y=0.995)
    
    # Save in BOTH formats (PNG & PDF)
    base_save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_latent_umap")
    save_figure_multiformat(plt, base_save_path, dpi=300)
    plt.show()

print("\\n" + "="*85)
print(" LATENT UMAP MANIFOLD VISUALIZATION COMPLETE")
print("="*85 + "\\n")
"""

cell_14_code = """# Cell 14: Dedicated Biological Biomarker Discovery & Statistical Differential Expression
import os
import glob
import scanpy as sc
import pandas as pd
import numpy as np
from IPython.display import display

OUTPUT_DIR = find_output_dir() if 'find_output_dir' in locals() else (OUTPUT_DIR if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers")
os.makedirs(BIOMARKERS_DIR, exist_ok=True)

print("="*85)
print(" BIOLOGICAL BIOMARKER DISCOVERY & STATISTICAL DIFFERENTIAL EXPRESSION")
print("="*85)

# 1. Resolve datasets to analyze (from memory or saved files on disk)
datasets_to_analyze = []
if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_analyze = list(all_dataset_adata.keys())
else:
    h5ad_files = glob.glob(os.path.join(RESULTS_DIR, "DualGate_DEC_adata_*.h5ad"))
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

    # Check if marker table is already precomputed on disk
    marker_csv_path = os.path.join(BIOMARKERS_DIR, f"DualGate_DEC_markers_{d_name}.csv")
    adata_curr = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_curr = all_dataset_adata[d_name].copy()
    else:
        candidate_h5ad = [
            os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else ""
        ]
        for p in glob.glob(f"**/DualGate_DEC_adata_{d_name}.h5ad", recursive=True):
            candidate_h5ad.append(p)
        h5ad_path = next((p for p in candidate_h5ad if p and os.path.exists(p)), None)
        if h5ad_path is not None and os.path.exists(h5ad_path):
            adata_curr = sc.read_h5ad(h5ad_path)

    if adata_curr is None:
        if os.path.exists(marker_csv_path):
            print(f"[Loaded] Retrieved existing marker CSV for {d_name} from: {marker_csv_path}")
            all_markers_dict[d_name] = pd.read_csv(marker_csv_path)
        else:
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

        df_summary = pd.DataFrame(summary_rows)
        print(f"--- Top 5 Distinguishing Biomarkers Table: {d_name} ---")
        try:
            display(df_summary)
        except Exception:
            print(df_summary.to_string(index=False))

    except Exception as e:
        print(f"[Error] Biomarker Wilcoxon test failed for {d_name}: {e}")

print("\\n" + "="*85)
print(" BIOMARKER DISCOVERY & CSV EXPORTS COMPLETE FOR ALL DATASETS")
print("="*85 + "\\n")
"""

cell_15_code = """# Cell 15: Biomarker Visual Analytics (Marker Gene DotPlots & Layer Concordance Heatmaps)
import os
import glob
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

OUTPUT_DIR = find_output_dir() if 'find_output_dir' in locals() else (OUTPUT_DIR if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers")
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'save_figure_multiformat' not in locals():
    def save_figure_multiformat(fig_or_plt, base_path_no_ext, dpi=300):
        png_path = f"{base_path_no_ext}.png"
        pdf_path = f"{base_path_no_ext}.pdf"
        fig_or_plt.savefig(png_path, dpi=dpi, bbox_inches='tight')
        fig_or_plt.savefig(pdf_path, dpi=dpi, bbox_inches='tight')
        print(f"   ► [Saved PNG]: {png_path}")
        print(f"   ► [Saved PDF]: {pdf_path}")

print("="*85)
print(" BIOMARKER VISUAL ANALYTICS: STANDARDIZED DOTPLOTS & CONCORDANCE HEATMAPS (PNG & PDF)")
print("="*85)

datasets_to_visualize = []
if 'all_markers_dict' in locals() and len(all_markers_dict) > 0:
    datasets_to_visualize = list(all_markers_dict.keys())
elif 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:
    datasets_to_visualize = list(all_dataset_adata.keys())
else:
    csv_files = glob.glob(os.path.join(BIOMARKERS_DIR, "DualGate_DEC_markers_*.csv"))
    for f in csv_files:
        d_name = os.path.basename(f).replace("DualGate_DEC_markers_", "").replace(".csv", "")
        datasets_to_visualize.append(d_name)

print(f"[Visualization Engine] Rendering biomarker figures for {len(datasets_to_visualize)} dataset(s): {datasets_to_visualize}\\n")

for d_name in datasets_to_visualize:
    print(f"\\n{'#'*85}\\n RENDERING BIOMARKER FIGURES: {d_name}\\n{'#'*85}")

    # Retrieve marker table
    marker_df = None
    if 'all_markers_dict' in locals() and d_name in all_markers_dict:
        marker_df = all_markers_dict[d_name]
    else:
        csv_candidates = [
            os.path.join(BIOMARKERS_DIR, f"DualGate_DEC_markers_{d_name}.csv"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_markers_{d_name}.csv")
        ]
        for p in glob.glob(f"**/DualGate_DEC_markers_{d_name}.csv", recursive=True):
            csv_candidates.append(p)
        csv_p = next((p for p in csv_candidates if os.path.exists(p)), None)
        if csv_p:
            marker_df = pd.read_csv(csv_p)

    # Retrieve AnnData
    adata_curr = None
    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:
        adata_curr = all_dataset_adata[d_name].copy()
    else:
        candidate_h5ad = [
            os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else ""
        ]
        for p in glob.glob(f"**/DualGate_DEC_adata_{d_name}.h5ad", recursive=True):
            candidate_h5ad.append(p)
        h5ad_path = next((p for p in candidate_h5ad if p and os.path.exists(p)), None)
        if h5ad_path is not None and os.path.exists(h5ad_path):
            adata_curr = sc.read_h5ad(h5ad_path)

    if adata_curr is None or marker_df is None:
        print(f"[Notice] Data or markers for {d_name} not available. Skipping.")
        continue

    adata_curr.var_names_make_unique()
    domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_curr.obs else ('domain' if 'domain' in adata_curr.obs else None)

    # Extract top 3 distinguishing marker genes per domain for the DotPlot (numerically sorted)
    unique_groups = sorted(marker_df['group'].unique(), key=lambda x: int(x) if str(x).isdigit() else str(x))
    top_markers_dict = {}
    for grp in unique_groups:
        sub = marker_df[marker_df['group'] == grp]
        valid_genes = [g for g in sub['names'] if g in adata_curr.var_names][:3]
        if len(valid_genes) > 0:
            top_markers_dict[f"Domain {grp}"] = valid_genes

    # -------------------------------------------------------------
    # 1. Standardized Publication DotPlot (Exported as PNG & PDF)
    # -------------------------------------------------------------
    try:
        if len(top_markers_dict) > 0:
            print(f"[1/2] Generating Standardized Marker DotPlot for {d_name}...")
            dp = sc.pl.dotplot(
                adata_curr,
                var_names=top_markers_dict,
                groupby=domain_col,
                figsize=(14, 5.5),
                standard_scale='var',
                cmap='Blues',
                title=f"DualGate-DEC: Distinguishing Biomarkers across Spatial Domains ({d_name})",
                show=False,
                return_fig=True
            )

            fig_dot = dp.get_axes()['mainplot_ax'].get_figure()
            base_dot_path = os.path.join(VISUALS_DIR, f"DualGate_DEC_biomarker_dotplot_{d_name}")
            save_figure_multiformat(fig_dot, base_dot_path, dpi=300)
            plt.show()
    except Exception as e:
        print(f"   [Notice] DotPlot rendering notice for {d_name}: {e}")

    # -------------------------------------------------------------
    # 2. Standardized Anatomical Layer Concordance Heatmap (Exported as PNG & PDF)
    # -------------------------------------------------------------
    try:
        gt_series = adata_curr.obs.get('ground_truth', None)
        if gt_series is not None and gt_series.dropna().nunique() > 1:
            print(f"[2/2] Generating Standardized Layer Concordance Heatmap for {d_name}...")
            annotated_mask = gt_series.notna() & (gt_series != 'nan') & (gt_series != '-1')
            if annotated_mask.sum() > 0:
                ct = pd.crosstab(gt_series[annotated_mask], adata_curr.obs.loc[annotated_mask, domain_col], normalize='index') * 100.0

                # Strictly sort domain columns numerically (Domain 0, 1, 2... instead of alphabetical 0, 1, 10...)
                sorted_cols = sorted(ct.columns, key=lambda x: int(x) if str(x).isdigit() else str(x))
                ct = ct[sorted_cols]
                n_domains = len(sorted_cols)

                # Standardized publication canvas (uniform size across all datasets)
                fig_ct, ax_ct = plt.subplots(figsize=(13, 7))
                im = ax_ct.imshow(ct.values, cmap='YlGnBu', aspect='auto', vmin=0, vmax=100)

                ax_ct.set_xticks(range(len(ct.columns)))
                ax_ct.set_xticklabels([f"Domain {c}" for c in ct.columns], rotation=35, ha='right', fontsize=10)
                ax_ct.set_yticks(range(len(ct.index)))
                ax_ct.set_yticklabels(ct.index, fontsize=10)
                ax_ct.set_xlabel("DualGate-DEC Discovered Domains", fontweight='bold', fontsize=11)
                ax_ct.set_ylabel("Ground Truth Manual Annotations", fontweight='bold', fontsize=11)
                ax_ct.set_title(f"{d_name}\\nAnatomical Layer Concordance Heatmap (%)", fontweight='bold', fontsize=12)

                divider = make_axes_locatable(ax_ct)
                cax = divider.append_axes("right", size="3%", pad=0.08)
                cbar = fig_ct.colorbar(im, cax=cax)
                cbar.set_label("Layer Overlap Concordance (%)", fontsize=10)

                for r in range(ct.shape[0]):
                    for c in range(ct.shape[1]):
                        val = ct.values[r, c]
                        if val >= 5.0:
                            ax_ct.text(
                                c, r, f"{val:.1f}%",
                                ha='center', va='center',
                                color='white' if val > 55 else 'black',
                                fontsize=8.5 if n_domains > 10 else 9.5, fontweight='bold'
                            )

                plt.tight_layout()
                base_ct_path = os.path.join(VISUALS_DIR, f"DualGate_DEC_domain_concordance_{d_name}")
                save_figure_multiformat(fig_ct, base_ct_path, dpi=300)
                plt.show()
    except Exception as e:
        print(f"   [Notice] Layer concordance rendering notice for {d_name}: {e}")

print("\\n" + "="*85)
print(" ALL STANDARDIZED BIOMARKER VISUALIZATIONS COMPLETE & SAVED (PNG & PDF)")
print("="*85 + "\\n")
"""

cell_16_code = """# Cell 16: Upload & Synchronize All Outputs to Google Drive
import os
import shutil
import datetime

# 1. Mount Google Drive if in Google Colab environment
try:
    from google.colab import drive
    print("[Drive Sync] Mounting Google Drive...")
    drive.mount('/content/drive')
    in_colab = True
except Exception as e:
    in_colab = False
    print(f"[Notice] Google Drive mount not available ({e}). Running in local environment.")

# 2. Upload output folder to Google Drive
OUTPUT_DIR = find_output_dir() if 'find_output_dir' in locals() else ("DualGate_DEC_outputs" if 'OUTPUT_DIR' not in locals() else OUTPUT_DIR)

# Set local timezone offset (UTC+6 for Bangladesh Standard Time, or customize as needed)
TIMEZONE_OFFSET_HOURS = 6
local_tz = datetime.timezone(datetime.timedelta(hours=TIMEZONE_OFFSET_HOURS))
now_local = datetime.datetime.now(datetime.timezone.utc).astimezone(local_tz)

# Crystal-clear human-readable date and time (e.g., "30-Sep-2026_04-05-12AM")
timestamp_readable = now_local.strftime("%d-%b-%Y_%I-%M-%S%p")

if in_colab:
    drive_dest_dir = "/content/drive/MyDrive/DualGate_DEC_outputs"
    os.makedirs(drive_dest_dir, exist_ok=True)

    print(f"\\n[Drive Sync] Uploading full output folder '{OUTPUT_DIR}' to: '{drive_dest_dir}'...")
    # Copy results, visuals, biomarkers recursively
    shutil.copytree(OUTPUT_DIR, drive_dest_dir, dirs_exist_ok=True)

    # Create a compressed human-readable ZIP archive in MyDrive
    zip_path_no_ext = f"/content/drive/MyDrive/DualGate_DEC_outputs_{timestamp_readable}"
    print(f"[Drive Sync] Creating backup ZIP archive: '{zip_path_no_ext}.zip'...")
    shutil.make_archive(zip_path_no_ext, 'zip', OUTPUT_DIR)

    print("\\n" + "="*85)
    print(" [SUCCESS] DUALGATE-DEC OUTPUT FOLDER FULLY SYNCHRONIZED TO GOOGLE DRIVE!")
    print(f" * Synced Folder : {drive_dest_dir}/")
    print(f"   |-- results/   : Benchmark CSVs & processed AnnData .h5ad files")
    print(f"   |-- visuals/   : 300 DPI publication charts & vector PDFs (.png & .pdf)")
    print(f"   +-- biomarkers/: Full Wilcoxon marker gene CSV tables")
    print(f" * Backup ZIP    : {zip_path_no_ext}.zip")
    print(f" * Timestamp     : {now_local.strftime('%A, %B %d, %Y at %I:%M:%S %p')} (UTC+{TIMEZONE_OFFSET_HOURS})")
    print("="*85 + "\\n")
else:
    print(f"\\n[Local Environment] All outputs safely stored locally at: '{os.path.abspath(OUTPUT_DIR)}'")
"""

def split_lines(s):
    # Jupyter format: each line ends with \n except possibly the last
    lines = s.split('\n')
    return [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])

codes = [
    (10, cell_10_code),
    (11, cell_11_code),
    (12, cell_12_code),
    (13, cell_13_code),
    (14, cell_14_code),
    (15, cell_15_code),
    (16, cell_16_code)
]

for idx, code_str in codes:
    nb['cells'][idx]['source'] = split_lines(code_str)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Successfully updated cells 10 to 16 in:", notebook_path)

