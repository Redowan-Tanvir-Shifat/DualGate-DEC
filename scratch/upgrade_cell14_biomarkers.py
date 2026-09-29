import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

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
    print(f"\\n{'#'*80}\\n DATASET: {d_name} — Discovered Spatial Domain Biomarkers\\n{'#'*80}")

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

    # Ensure domain labels are categorical
    adata_curr.obs[domain_col] = pd.Categorical(adata_curr.obs[domain_col].astype(str))
    n_domains = adata_curr.obs[domain_col].nunique()

    # Select layer (use denoised imputed layer if available, else normalized .X)
    use_layer = 'imputed' if 'imputed' in adata_curr.layers else None
    layer_name = 'Denoised Imputed Expression' if use_layer == 'imputed' else 'Normalized Expression (.X)'
    print(f"[Analysis] Computing Wilcoxon Rank-Sum Tests across {n_domains} domains using [{layer_name}]...")

    try:
        sc.tl.rank_genes_groups(
            adata_curr,
            groupby=domain_col,
            layer=use_layer,
            method='wilcoxon',
            pts=True
        )

        marker_df = sc.get.rank_genes_groups_df(adata_curr, group=None)

        # Save full biomarker table to CSV
        save_path = os.path.join(BIOMARKERS_DIR, f"DualGate_DEC_markers_{d_name}.csv")
        marker_df.to_csv(save_path, index=False)
        print(f"[Saved] Full marker table ({len(marker_df)} rows) exported to: {save_path}\\n")

        all_markers_dict[d_name] = marker_df

        # Print top 5 distinguishing marker genes per spatial domain in a clean table
        print(f"--- Top 5 Distinguishing Biomarkers per Spatial Domain ({d_name}) ---")
        unique_groups = sorted(marker_df['group'].unique(), key=lambda x: int(x) if str(x).isdigit() else str(x))
        summary_rows = []
        top_markers_dict = {}

        for grp in unique_groups:
            sub = marker_df[marker_df['group'] == grp].head(5)
            top_genes = ", ".join(sub['names'].tolist())
            top_scores = ", ".join([f"{s:.2f}" for s in sub['scores'].tolist()])
            summary_rows.append({
                'Spatial Domain': f"Domain {grp}",
                'Top 5 Marker Genes': top_genes,
                'Z-Scores': top_scores
            })
            # Select top 3 genes per domain for the DotPlot
            top_markers_dict[f"Domain {grp}"] = sub['names'].head(3).tolist()

        print(pd.DataFrame(summary_rows).to_string(index=False))
        print("-" * 80)

        # -------------------------------------------------------------
        # 1. Publication-Quality Biomarker DotPlot (Expression & Fraction)
        # -------------------------------------------------------------
        print(f"\\n[Visualization] Rendering Marker Gene DotPlot for {d_name}...")
        dp = sc.pl.dotplot(
            adata_curr,
            var_names=top_markers_dict,
            groupby=domain_col,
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

        # -------------------------------------------------------------
        # 2. Anatomical Layer Concordance Heatmap (Contingency Matrix)
        # -------------------------------------------------------------
        gt_series = adata_curr.obs.get('ground_truth', None)
        if gt_series is not None and gt_series.dropna().nunique() > 1:
            print(f"[Visualization] Rendering Anatomical Layer Concordance Heatmap for {d_name}...")
            ct = pd.crosstab(gt_series, adata_curr.obs[domain_col], normalize='index') * 100.0

            fig_ct, ax_ct = plt.subplots(figsize=(max(8, n_domains * 1.1), max(5, len(ct.index) * 0.7)))
            im = ax_ct.imshow(ct.values, cmap='YlGnBu', aspect='auto', vmin=0, vmax=100)

            ax_ct.set_xticks(range(len(ct.columns)))
            ax_ct.set_xticklabels([f"Domain {c}" for c in ct.columns], rotation=30, fontsize=10)
            ax_ct.set_yticks(range(len(ct.index)))
            ax_ct.set_yticklabels(ct.index, fontsize=10)
            ax_ct.set_xlabel("DualGate-DEC Discovered Domains", fontweight='bold', fontsize=11)
            ax_ct.set_ylabel("Ground Truth Manual Annotations", fontweight='bold', fontsize=11)
            ax_ct.set_title(f"{d_name}\\nAnatomical Layer Concordance Heatmap (%)", fontweight='bold', fontsize=12)

            cbar = plt.colorbar(im, ax=ax_ct, fraction=0.046, pad=0.04)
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
        print(f"[Error] Biomarker discovery failed for {d_name}: {e}")

print("\\n" + "="*85)
print(" BIOMARKER DISCOVERY & VISUALIZATION COMPLETE FOR ALL DATASETS")
print("="*85 + "\\n")
'''

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

# Validate AST
ast.parse(cell14_code)
print("[Validation] Cell 14 syntax parsed successfully with AST!")

nb['cells'][14]['source'] = to_nb_lines(cell14_code)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] Cell 14 successfully upgraded with Biomarker DotPlot and Concordance Heatmap in Final_Model/DualGate_DEC.ipynb!")
