# Cell 11: Per-Epoch Visual Analytics Suite (Unified Multi-Dataset Trajectory)
import os
import matplotlib.pyplot as plt
import numpy as np

VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'all_histories' not in locals() or all_histories is None or len(all_histories) == 0:
    print("[Notice] No per-epoch training histories found in memory. Please execute Cell 9 first.")
else:
    dataset_names = list(all_histories.keys())
    n_datasets = len(dataset_names)
    epochs_total = PRETRAIN_EPOCHS + FINETUNE_EPOCHS
    x_epochs = np.arange(1, epochs_total + 1)

    print("\n" + "="*85)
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
        axes[idx, 0].set_title(f"{d_name}\nTotal Convergence Loss (Stage 1 + Stage 2)", fontsize=12, fontweight='bold')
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
        axes[idx, 1].set_title(f"{d_name}\nSpatial Potts DEC KL Divergence Loss", fontsize=12, fontweight='bold')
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
        axes[idx, 2].set_title(f"{d_name}\nContinuous Latent Silhouette Trajectory", fontsize=12, fontweight='bold')
        axes[idx, 2].set_xlabel("Epoch (180 Total)", fontsize=10)
        axes[idx, 2].set_ylabel("Silhouette Score", fontsize=10)
        axes[idx, 2].legend(loc='lower right', fontsize=8.5)
        axes[idx, 2].grid(True, linestyle=':', alpha=0.5)

        print(f"Dataset: {d_name:<30} | Seeds: {len(seeds_dict)} | Peak Silhouette: {best_mean_sil:.4f} (Epoch {best_mean_ep}) | Final KL: {mean_kl[-1]:.4f}")

    # Unified Overarching Title
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Per-Epoch Loss Convergence & Continuous Silhouette Trajectories across Datasets (180 Epochs)", fontsize=16, fontweight='bold', y=0.995)
    save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_epoch_trajectories.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Saved] Unified per-epoch analytics figure saved to: {save_path}")
    plt.show()
