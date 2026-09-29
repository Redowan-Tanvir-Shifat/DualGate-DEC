import json
import os
import ast

src_path = 'Final_Model/ASTRA_v1_DEC_GatedFusion.ipynb'
dst_path = 'Final_Model/DualGate_DEC.ipynb'

with open(src_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 0: Markdown
cell0_lines = [
    "# DualGate-DEC: Dual-Graph Gated Representation with Calibrated Potts-Regularized Deep Embedding Clustering for Spatial Multi-Omics\n",
    "### State-of-the-Art Dual-Graph Gated Representation & Calibrated Potts-Regularized DEC for Spatial Multi-Omics\n",
    "\n",
    "This notebook implements **DualGate-DEC**, an end-to-end framework for resolving spatial domains in spatial multi-omics:\n",
    "- **Multi-View Consensus Graph Construction**: Derives a cosine feature similarity graph, Euclidean spatial distance graph, and bilateral set-intersection consensus graph with row-stochastic Markov normalization.\n",
    "- **Within-Modality Dynamic Gating (RNA Sim vs. Dist)**: Replaces static linear concatenation with a per-spot feature gate $\\mathbf{g}_{\\text{spatial}} \\in (0, 1)^{64}$. Spots at tissue boundaries rely on intrinsic expression, while spots inside uniform tissue layers rely on spatial neighbor smoothing.\n",
    "- **Between-Modality Dynamic Gating (RNA vs. ADT/ATAC)**: Learns a cross-modal gate $\\mathbf{g}_{\\text{modality}} \\in (0, 1)^{64}$ dynamically balancing protein antibody sensitivity or chromatin accessibility against transcriptomic identity.\n",
    "- **Calibrated Two-Stage Training Protocol (180 Total Epochs)**: Stage 1 representation pre-training (80 ep) + Peak Silhouette Bridge Handover + Stage 2 Spatial Potts Consensus DEC (100 ep).\n",
    "- **Spatial Attention Interpretability**: Extracts and exports $\\mathbf{g}_{\\text{modality}}$ to AnnData for publication-quality spatial attention heatmaps.\n",
    "\n",
    "```\n",
    "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐\n",
    "│                         DUALGATE-DEC NEURAL ARCHITECTURE & PIPELINE FLOW                         │\n",
    "│                                                                                                  │\n",
    "│   [Multi-View Graph Construction]                                                                │\n",
    "│   G_sim (Cosine Sim) || G_dist (Spatial Euclidean) || G_comm (Pure Edge Intersection)            │\n",
    "│                                                                                                  │\n",
    "│   [Within-Modality Gated Fusion]                                                                 │\n",
    "│   g_spatial = Sigmoid(Linear([Z_sim || Z_dist]))                                                 │\n",
    "│   Z_fused   = g_spatial ⊙ Z_sim + (1 - g_spatial) ⊙ Z_dist                                       │\n",
    "│                                                                                                  │\n",
    "│   [Between-Modality Gated Fusion]                                                                │\n",
    "│   g_modality = Sigmoid(Linear([Z_fused || Z_aux]))                                               │\n",
    "│   Z_final    = g_modality ⊙ Z_fused + (1 - g_modality) ⊙ Z_aux                                    │\n",
    "│                                                                                                  │\n",
    "│   [Calibrated Two-Stage Potts DEC Engine]                                                        │\n",
    "│   Stage 1 (80 ep) -> Peak Silhouette Rewind -> Prototype Init -> Stage 2 Potts DEC (100 ep)     │\n",
    "└──────────────────────────────────────────────────────────────────────────────────────────────────┘\n",
    "```\n",
    "\n",
    "> **Hardware Acceleration**: In Google Colab, select **Runtime > Change runtime type > T4 GPU** before executing.\n"
]
nb['cells'][0]['source'] = cell0_lines

# Transform code cells
for i in range(1, len(nb['cells'])):
    c = nb['cells'][i]
    if c['cell_type'] != 'code':
        continue
    
    src = ''.join(c.get('source', []))
    
    # 1. Class name & super call
    src = src.replace('class ASTRA_v1_DEC_Gated(nn.Module):', 'class DualGate_DEC(nn.Module):')
    src = src.replace('super(ASTRA_v1_DEC_Gated, self).__init__()', 'super().__init__()')
    src = src.replace('ASTRA_v1_DEC_Gated(', 'DualGate_DEC(')
    src = src.replace('model: ASTRA_v1_DEC_Gated,', 'model: DualGate_DEC,')
    
    # 2. Function name
    src = src.replace('def train_model_dec(', 'def train_DualGate_DEC(')
    src = src.replace('train_model_dec(', 'train_DualGate_DEC(')
    
    # 3. Output directory
    src = src.replace('OUTPUT_DIR = "ASTRA_v1_DEC_Gated_outputs"', 'OUTPUT_DIR = "DualGate_DEC_outputs"')
    src = src.replace('"ASTRA_v1_DEC_Gated_outputs"', '"DualGate_DEC_outputs"')
    src = src.replace('ASTRA_v1_DEC_Gated_outputs/', 'DualGate_DEC_outputs/')
    
    # 4. Filenames & AnnData keys
    src = src.replace('ASTRA_v1_DEC_Gated_emb', 'DualGate_DEC_emb')
    src = src.replace('ASTRA_v1_DEC_Gated_domain', 'DualGate_DEC_domain')
    src = src.replace('ASTRA_v1_DEC_Gated_adata_', 'DualGate_DEC_adata_')
    src = src.replace('ASTRA_v1_DEC_Gated_markers_', 'DualGate_DEC_markers_')
    src = src.replace('ASTRA_v1_DEC_Gated_benchmark_results.csv', 'DualGate_DEC_benchmark_results.csv')
    src = src.replace('ASTRA_v1_DEC_Gated_benchmark_summary_mean_std.csv', 'DualGate_DEC_benchmark_summary_mean_std.csv')
    
    # 5. Header comments & log prints
    src = src.replace('(Gated Fusion 400 Epochs)', '(DualGate-DEC 180 Epochs)')
    src = src.replace('Clustering & Two-Stage Training Engine (400 Epochs)', 'Clustering & Two-Stage Training Engine: DualGate-DEC (180 Epochs)')
    src = src.replace('Gated Attention Fusion (400 Total Epochs):', 'Gated Attention Fusion: DualGate-DEC (180 Total Epochs: 80 Pre-train + 100 Potts DEC):')
    src = src.replace('Gated Potts DEC (400 Ep)', 'DualGate-DEC (180 Ep)')
    src = src.replace('(Gated Attention Fusion)', '(DualGate-DEC)')
    src = src.replace('(Gated Fusion)', '(DualGate-DEC)')
    src = src.replace('# 2. ASTRA Gated Potts DEC Domains', '# 2. DualGate-DEC Spatial Domains')
    src = src.replace('ASTRA Gated-Potts Spatial Domains', 'DualGate-DEC Spatial Domains')
    src = src.replace('ASTRA-GF Gated Fusion: Side-by-Side Cross-Seed Linearity', 'DualGate-DEC: Side-by-Side Cross-Seed Linearity')
    src = src.replace('=== FINAL UNIVERSAL BENCHMARK SUMMARY: Gated Fusion', '=== FINAL UNIVERSAL BENCHMARK SUMMARY: DualGate-DEC')
    
    # Cell 10 fallback for domain col
    if i == 10:
        src = src.replace("domain_col = 'DualGate_DEC_domain'", "domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_plot.obs else 'ASTRA_v1_DEC_Gated_domain'")
        src = src.replace('f"ASTRA_Almost_Final/Astra_Results/DualGate_DEC_adata_{d_name}.h5ad"', 'f"ASTRA_Almost_Final/Astra_Results/ASTRA_v1_DEC_Gated_adata_{d_name}.h5ad"')
    
    # Reset execution count and outputs for clean state
    c['execution_count'] = None
    c['outputs'] = []
    
    # Re-split lines for notebook format
    c['source'] = [line + '\n' for line in src.splitlines()]
    if c['source'] and c['source'][-1].endswith('\n\n'):
        c['source'][-1] = c['source'][-1][:-1]

# Validate python syntax for each code cell
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code_str = ''.join(c['source'])
        clean_code = '\n'.join([line for line in code_str.splitlines() if not line.strip().startswith('!') and not line.strip().startswith('%')])
        try:
            ast.parse(clean_code)
            print(f"Cell {i:2d} syntax: VALID")
        except SyntaxError as e:
            print(f"Cell {i:2d} syntax ERROR: {e}")
            raise e

# Save new notebook
with open(dst_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"\nSuccessfully generated: {dst_path}")
print(f"File size: {os.path.getsize(dst_path)} bytes")
