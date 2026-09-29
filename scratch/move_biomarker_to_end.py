import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Loaded notebook with {len(nb['cells'])} cells.")

# 1. In Cell 9 (Main Execution Loop): Remove biomarker code
c9_src = ''.join(nb['cells'][9]['source'])

biomarker_snippet = """    # Biological biomarker discovery on the HVG subset
    try:
        sc.tl.rank_genes_groups(adata_hvg, groupby='DualGate_DEC_domain', layer='imputed', method='wilcoxon')
        marker_df = sc.get.rank_genes_groups_df(adata_hvg, group=None)
        marker_df.to_csv(os.path.join(OUTPUT_DIR, f"DualGate_DEC_markers_{dataset_name}.csv"), index=False)
    except Exception as e:
        print(f"[Notice] Biomarker discovery: {e}")"""

# Handle potential variations in newline or spacing
if biomarker_snippet in c9_src:
    c9_src = c9_src.replace(biomarker_snippet, "")
    print("Found exact biomarker snippet and removed from Cell 9.")
else:
    # Remove lines matching rank_genes_groups block
    lines = c9_src.splitlines()
    new_lines = []
    skip = False
    for line in lines:
        if 'Biological biomarker discovery' in line:
            skip = True
            continue
        if skip:
            if 'df_results = pd.DataFrame(all_results)' in line:
                skip = False
            else:
                continue
        new_lines.append(line)
    c9_src = '\n'.join(new_lines)
    print("Removed biomarker block via line matching from Cell 9.")

nb['cells'][9]['source'] = [l + '\n' for l in c9_src.splitlines()]

# 2. Build the new Cell 13: Dedicated Biological Biomarker Discovery Cell
new_cell_13_source = [
    "# Cell 13: Dedicated Biological Biomarker Discovery & Spatial Domain Marker Gene Analysis\n",
    "import os\n",
    "import scanpy as sc\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import glob\n",
    "\n",
    "print(\"=\"*85)\n",
    "print(\" BIOLOGICAL BIOMARKER DISCOVERY ACROSS IDENTIFIED SPATIAL DOMAINS\")\n",
    "print(\"=\"*85)\n",
    "\n",
    "# 1. Resolve datasets to analyze (from memory or saved files on disk)\n",
    "datasets_to_analyze = []\n",
    "if 'all_dataset_adata' in locals() and len(all_dataset_adata) > 0:\n",
    "    datasets_to_analyze = list(all_dataset_adata.keys())\n",
    "elif 'OUTPUT_DIR' in locals() and os.path.exists(OUTPUT_DIR):\n",
    "    h5ad_files = glob.glob(os.path.join(OUTPUT_DIR, \"DualGate_DEC_adata_*.h5ad\"))\n",
    "    for f in h5ad_files:\n",
    "        d_name = os.path.basename(f).replace(\"DualGate_DEC_adata_\", \"\").replace(\".h5ad\", \"\")\n",
    "        datasets_to_analyze.append(d_name)\n",
    "\n",
    "if len(datasets_to_analyze) == 0 and 'CHOICES' in locals() and 'DATASET_INDICES' in locals():\n",
    "    datasets_to_analyze = [CHOICES[i][0] for i in DATASET_INDICES]\n",
    "\n",
    "print(f\"[Biomarker Engine] Analyzing {len(datasets_to_analyze)} dataset(s): {datasets_to_analyze}\\n\")\n",
    "\n",
    "all_markers_dict = {}\n",
    "\n",
    "# 2. Compute Wilcoxon differential expression for each dataset\n",
    "for d_name in datasets_to_analyze:\n",
    "    print(f\"\\n{'#'*80}\\n DATASET: {d_name} — Discovered Spatial Domain Biomarkers\\n{'#'*80}\")\n",
    "\n",
    "    adata_curr = None\n",
    "    if 'all_dataset_adata' in locals() and d_name in all_dataset_adata:\n",
    "        adata_curr = all_dataset_adata[d_name].copy()\n",
    "    else:\n",
    "        h5ad_path = os.path.join(OUTPUT_DIR, f\"DualGate_DEC_adata_{d_name}.h5ad\")\n",
    "        if os.path.exists(h5ad_path):\n",
    "            adata_curr = sc.read_h5ad(h5ad_path)\n",
    "\n",
    "    if adata_curr is None:\n",
    "        print(f\"[Notice] Data for {d_name} not found. Skipping.\")\n",
    "        continue\n",
    "\n",
    "    domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_curr.obs else 'ASTRA_v1_DEC_Gated_domain'\n",
    "    if domain_col not in adata_curr.obs:\n",
    "        print(f\"[Warning] Domain column not found in adata.obs for {d_name}. Skipping.\")\n",
    "        continue\n",
    "\n",
    "    # Ensure domain labels are categorical\n",
    "    adata_curr.obs[domain_col] = pd.Categorical(adata_curr.obs[domain_col].astype(str))\n",
    "    n_domains = adata_curr.obs[domain_col].nunique()\n",
    "\n",
    "    # Select layer (use denoised imputed layer if available, else normalized .X)\n",
    "    use_layer = 'imputed' if 'imputed' in adata_curr.layers else None\n",
    "    layer_name = 'Denoised Imputed Expression' if use_layer == 'imputed' else 'Normalized Expression (.X)'\n",
    "    print(f\"[Analysis] Computing Wilcoxon Rank-Sum Tests across {n_domains} domains using [{layer_name}]...\")\n",
    "\n",
    "    try:\n",
    "        sc.tl.rank_genes_groups(\n",
    "            adata_curr,\n",
    "            groupby=domain_col,\n",
    "            layer=use_layer,\n",
    "            method='wilcoxon',\n",
    "            pts=True\n",
    "        )\n",
    "\n",
    "        marker_df = sc.get.rank_genes_groups_df(adata_curr, group=None)\n",
    "\n",
    "        # Save full biomarker table to CSV\n",
    "        save_path = os.path.join(OUTPUT_DIR, f\"DualGate_DEC_markers_{d_name}.csv\")\n",
    "        marker_df.to_csv(save_path, index=False)\n",
    "        print(f\"[Saved] Full marker table ({len(marker_df)} rows) exported to: {save_path}\\n\")\n",
    "\n",
    "        all_markers_dict[d_name] = marker_df\n",
    "\n",
    "        # Print top 5 distinguishing marker genes per spatial domain in a clean table\n",
    "        print(f\"--- Top 5 Distinguishing Biomarkers per Spatial Domain ({d_name}) ---\")\n",
    "        unique_groups = marker_df['group'].unique()\n",
    "        summary_rows = []\n",
    "        for grp in sorted(unique_groups, key=lambda x: int(x) if str(x).isdigit() else str(x)):\n",
    "            sub = marker_df[marker_df['group'] == grp].head(5)\n",
    "            top_genes = \", \".join(sub['names'].tolist())\n",
    "            top_scores = \", \".join([f\"{s:.2f}\" for s in sub['scores'].tolist()])\n",
    "            summary_rows.append({\n",
    "                'Spatial Domain': f\"Domain {grp}\",\n",
    "                'Top 5 Marker Genes': top_genes,\n",
    "                'Z-Scores': top_scores\n",
    "            })\n",
    "        print(pd.DataFrame(summary_rows).to_string(index=False))\n",
    "        print(\"-\" * 80)\n",
    "\n",
    "    except Exception as e:\n",
    "        print(f\"[Error] Biomarker discovery failed for {d_name}: {e}\")\n",
    "\n",
    "print(\"\\n\" + \"=\"*85)\n",
    "print(\" BIOMARKER DISCOVERY COMPLETE FOR ALL DATASETS\")\n",
    "print(\"=\"*85 + \"\\n\")\n"
]

new_cell_13 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": new_cell_13_source
}

# Add Cell 13 to the end of the notebook if not already present
if len(nb['cells']) == 13:
    nb['cells'].append(new_cell_13)
elif len(nb['cells']) >= 14:
    nb['cells'][-1] = new_cell_13
else:
    nb['cells'].append(new_cell_13)

print(f"Total cells now: {len(nb['cells'])}")

# Validate AST syntax for all cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!') and not l.strip().startswith('%')])
        try:
            ast.parse(code)
            print(f"Cell {i:2d} syntax: VALID")
        except SyntaxError as e:
            print(f"Cell {i:2d} syntax ERROR: {e}")
            raise e

# Save notebook
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"Successfully saved updated {nb_path} with dedicated Cell 13!")
