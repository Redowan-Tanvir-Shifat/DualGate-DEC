import json
import ast

nb_path = 'DualGate_DEC/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

cell15_code = '''# Cell 15: Biomarker Visual Analytics (Marker Gene DotPlots & Layer Concordance Heatmaps)
import os
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
from mpl_toolkits.axes_grid1 import make_axes_locatable

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/biomarkers"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

print("="*85)
print(" BIOMARKER VISUAL ANALYTICS: STANDARDIZED DOTPLOTS & CONCORDANCE HEATMAPS")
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
        csv_p = os.path.join(BIOMARKERS_DIR, f"DualGate_DEC_markers_{d_name}.csv")
        if os.path.exists(csv_p):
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
    # 1. Standardized Publication DotPlot (Uniform figsize=(14, 5.5))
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
            save_dot_path = os.path.join(VISUALS_DIR, f"DualGate_DEC_biomarker_dotplot_{d_name}.png")
            fig_dot.savefig(save_dot_path, dpi=300, bbox_inches='tight')
            print(f"   ► [Saved] Standardized dotplot saved to: {save_dot_path}")
            plt.show()
    except Exception as e:
        print(f"   [Notice] DotPlot rendering notice for {d_name}: {e}")

    # -------------------------------------------------------------
    # 2. Standardized Anatomical Layer Concordance Heatmap (Uniform figsize=(13, 7))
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
                save_ct_path = os.path.join(VISUALS_DIR, f"DualGate_DEC_domain_concordance_{d_name}.png")
                plt.savefig(save_ct_path, dpi=300, bbox_inches='tight')
                print(f"   ► [Saved] Standardized layer concordance heatmap saved to: {save_ct_path}")
                plt.show()
    except Exception as e:
        print(f"   [Notice] Layer concordance rendering notice for {d_name}: {e}")

print("\\n" + "="*85)
print(" ALL STANDARDIZED BIOMARKER VISUALIZATIONS COMPLETE & SAVED TO visuals/")
print("="*85 + "\\n")
'''

nb['cells'][15]['source'] = to_nb_lines(cell15_code)
nb['cells'][15]['outputs'] = []
nb['cells'][15]['execution_count'] = None

# AST validation across all code cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!')])
        ast.parse(code)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] Updated Cell 15 in DualGate_DEC.ipynb with standardized figure sizes and numerical sorting!")
