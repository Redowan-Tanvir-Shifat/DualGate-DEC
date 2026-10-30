# Cell 10: Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Retrieve benchmark results from memory or saved CSV
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

csv_candidates = [
    os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_results.csv"),
    os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/DualGate_DEC_benchmark_results.csv"
]
csv_fallback = next((p for p in csv_candidates if os.path.exists(p)), None)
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

    print("\n" + "="*85)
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
        ax_ari.set_title(f"{d_name}\n[ARI Linearity] Mean: {mean_ari:.4f} ± {std_ari:.4f} | Spread (Max-Min): {range_ari:.4f}", fontsize=12, fontweight='bold')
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
        ax_sil.set_title(f"{d_name}\n[Silhouette Linearity] Mean: {mean_sil:.4f} ± {std_sil:.4f} | Spread (Max-Min): {range_sil:.4f}", fontsize=12, fontweight='bold')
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

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.subplots_adjust(top=0.96, hspace=0.35)
    plt.suptitle("DualGate-DEC: Side-by-Side Cross-Seed Linearity & Spread Diagnostics (ARI & Silhouette)", fontsize=16, fontweight='bold', y=0.995)
    save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_cross_seed_linearity.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Saved] Unified cross-seed linearity figure saved to: {save_path}")
    plt.show()
