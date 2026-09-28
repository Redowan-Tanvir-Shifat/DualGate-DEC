import json
import os
import ast

def add_seed_visual_cell(notebook_path, csv_name, title_prefix):
    print(f"\nProcessing: {notebook_path}")
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # Check if Cell 11 or a similar cell already exists
    cell_sources = [''.join(c.get('source', [])) for c in nb['cells']]
    existing_idx = None
    for i, src in enumerate(cell_sources):
        if 'Cross-Seed Linearity & Metric Spread Suite' in src or 'CROSS-SEED LINEARITY & SPREAD DIAGNOSTICS' in src:
            existing_idx = i
            break

    code_content = f"""# Cell 11: Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Retrieve benchmark results from memory or saved CSV
csv_fallback = os.path.join(OUTPUT_DIR, "{csv_name}")
if 'df_results' not in locals() or df_results is None or len(df_results) == 0:
    if os.path.exists(csv_fallback):
        df_results = pd.read_csv(csv_fallback)
        print(f"[Loaded] Retrieved {{len(df_results)}} benchmark rows from: {{csv_fallback}}")
    else:
        print("[Notice] No benchmark results found. Please execute Cell 8 first.")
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
        ax_ari.axhline(mean_ari, color='#d62728', linestyle='--', linewidth=2.0, label=f'Mean ARI: {{mean_ari:.4f}}')
        # Shaded ±1 Std confidence band
        ax_ari.fill_between(x_indices, mean_ari - std_ari, mean_ari + std_ari, color='#1f77b4', alpha=0.15, label=f'±1σ Band (±{{std_ari:.4f}})')
        # Annotate each seed point with its exact value
        for x_i, y_i in zip(x_indices, ari_vals):
            ax_ari.annotate(f"{{y_i:.3f}}", (x_i, y_i), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=9, fontweight='bold', color='#1f77b4')

        ax_ari.set_xticks(x_indices)
        ax_ari.set_xticklabels([f"Seed {{s}}" for s in seeds_order], fontsize=10, rotation=25)
        ax_ari.set_ylabel("Adjusted Rand Index (ARI)", fontsize=11, fontweight='bold')
        ax_ari.set_title(f"{{d_name}}\\n[ARI Linearity] Mean: {{mean_ari:.4f}} ± {{std_ari:.4f}} | Spread (Max-Min): {{range_ari:.4f}}", fontsize=12, fontweight='bold')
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
        ax_sil.axhline(mean_sil, color='#9467bd', linestyle='--', linewidth=2.0, label=f'Mean Sil: {{mean_sil:.4f}}')
        # Shaded ±1 Std confidence band
        ax_sil.fill_between(x_indices, mean_sil - std_sil, mean_sil + std_sil, color='#2ca02c', alpha=0.15, label=f'±1σ Band (±{{std_sil:.4f}})')
        # Annotate each seed point with its exact value
        for x_i, y_i in zip(x_indices, sil_vals):
            ax_sil.annotate(f"{{y_i:.3f}}", (x_i, y_i), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=9, fontweight='bold', color='#2ca02c')

        ax_sil.set_xticks(x_indices)
        ax_sil.set_xticklabels([f"Seed {{s}}" for s in seeds_order], fontsize=10, rotation=25)
        ax_sil.set_ylabel("Silhouette Score", fontsize=11, fontweight='bold')
        ax_sil.set_title(f"{{d_name}}\\n[Silhouette Linearity] Mean: {{mean_sil:.4f}} ± {{std_sil:.4f}} | Spread (Max-Min): {{range_sil:.4f}}", fontsize=12, fontweight='bold')
        ax_sil.grid(True, linestyle=':', alpha=0.6)
        ax_sil.legend(loc='lower right', fontsize=9)
        y_pad_sil = max(0.04, range_sil * 0.4)
        ax_sil.set_ylim([max(-1.0, min_sil - y_pad_sil), min(1.0, max_sil + y_pad_sil)])

        # Detailed Linearity Diagnostic
        print(f"Dataset: {{d_name:<30}} | Seeds Tested: {{len(seeds_order)}}")
        print(f"   • ARI Spread        -> Mean: {{mean_ari:.4f}} | Std: {{std_ari:.4f}} | Min: {{min_ari:.4f}} | Max: {{max_ari:.4f}} | Spread (Max-Min): {{range_ari:.4f}}")
        print(f"   • Silhouette Spread -> Mean: {{mean_sil:.4f}} | Std: {{std_sil:.4f}} | Min: {{min_sil:.4f}} | Max: {{max_sil:.4f}} | Spread (Max-Min): {{range_sil:.4f}}")
        if range_ari <= 0.03:
            print("   ► Linearity Verdict : Ultra-stable flat line (Near-zero variance, high seed independence).")
        elif range_ari <= 0.06:
            print("   ► Linearity Verdict : Near-linear trajectory across seeds (Good stability).")
        else:
            print(f"   ► Linearity Verdict : Noticeable variation across seeds ({{range_ari*100:.1f}}% spread).")

    plt.suptitle("{title_prefix}: Side-by-Side Cross-Seed Linearity (ARI & Silhouette)", fontsize=15, fontweight='bold', y=1.002 if n_datasets==1 else 0.995)
    plt.tight_layout()
    plt.show()"""

    # Validate AST of the code content
    ast.parse(code_content)
    print("AST verification passed for Cell 11.")

    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code_content.strip().split("\n")]
    }

    if existing_idx is not None:
        nb['cells'][existing_idx] = new_cell
        print(f"Updated existing Cell {existing_idx} with new visualization.")
    else:
        nb['cells'].append(new_cell)
        print(f"Appended new Cell {len(nb['cells'])-1} with new visualization.")

    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully saved {notebook_path} (Total cells: {len(nb['cells'])})")

if __name__ == "__main__":
    p1 = "ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_AdaptivePotts.ipynb"
    add_seed_visual_cell(p1, "ASTRA_v1_DEC_Adaptive_benchmark_results.csv", "ASTRA-GF Adaptive Potts")

    p2 = "ASTRA_Almost_Final/ASTRA_v1_DEC_Gated_Inno1_2.ipynb"
    add_seed_visual_cell(p2, "ASTRA_v1_DEC_Inno1_2_benchmark_results.csv", "ASTRA-GF Innovations 1 & 2")

    p3 = "ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb"
    add_seed_visual_cell(p3, "ASTRA_v1_DEC_Gated_benchmark_results.csv", "ASTRA-GF Gated Fusion")

