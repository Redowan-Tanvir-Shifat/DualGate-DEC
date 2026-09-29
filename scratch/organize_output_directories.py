import json
import ast
import re

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

# -------------------------------------------------------------
# 1. Update Cell 1: Global Configuration
# -------------------------------------------------------------
c1_src = ''.join(nb['cells'][1]['source'])
old_c1_output = """# 5. Output Directory Setup
OUTPUT_DIR = "DualGate_DEC_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*75)
print(" DualGate-DEC: Global Configuration Initialized Successfully")
print("="*75)
print(f" • Datasets Selected : {DATASET_INDICES}")
print(f" • Seeds ({len(SEEDS)} Total)    : {SEEDS}")
print(f" • Epoch Schedule    : {PRETRAIN_EPOCHS} Pre-training + {FINETUNE_EPOCHS} DEC = {PRETRAIN_EPOCHS + FINETUNE_EPOCHS} Total Epochs")
print(f" • Calibrated Losses : lambda_DEC = {LAMBDA_DEC}, lambda_Spatial = {LAMBDA_SPATIAL}, Base LR = {LR}")
print(f" • Output Directory  : '{OUTPUT_DIR}/'")
print("="*75 + "\\n")"""

new_c1_output = """# 5. Output Directory & Structured Subdirectories
OUTPUT_DIR = "DualGate_DEC_outputs"
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers")

for d in [OUTPUT_DIR, RESULTS_DIR, VISUALS_DIR, BIOMARKERS_DIR]:
    os.makedirs(d, exist_ok=True)

print("="*75)
print(" DualGate-DEC: Global Configuration Initialized Successfully")
print("="*75)
print(f" • Datasets Selected : {DATASET_INDICES}")
print(f" • Seeds ({len(SEEDS)} Total)    : {SEEDS}")
print(f" • Epoch Schedule    : {PRETRAIN_EPOCHS} Pre-training + {FINETUNE_EPOCHS} DEC = {PRETRAIN_EPOCHS + FINETUNE_EPOCHS} Total Epochs")
print(f" • Calibrated Losses : lambda_DEC = {LAMBDA_DEC}, lambda_Spatial = {LAMBDA_SPATIAL}, Base LR = {LR}")
print(f" • Root Output Dir   : '{OUTPUT_DIR}/'")
print(f"   ├── Results Dir   : '{RESULTS_DIR}/' (CSVs & AnnData objects)")
print(f"   ├── Visuals Dir   : '{VISUALS_DIR}/' (Publication 300 DPI figures)")
print(f"   └── Biomarkers Dir: '{BIOMARKERS_DIR}/' (Marker genes & pathways)")
print("="*75 + "\\n")"""

c1_src = c1_src.replace(old_c1_output, new_c1_output)
nb['cells'][1]['source'] = to_nb_lines(c1_src)

# -------------------------------------------------------------
# 2. Update Cell 9: Main Execution Loop (Save to results/)
# -------------------------------------------------------------
c9_src = ''.join(nb['cells'][9]['source'])
# Ensure RESULTS_DIR is available in Cell 9
if "RESULTS_DIR =" not in c9_src:
    c9_src = c9_src.replace(
        "all_results = []\nall_histories = {}\nall_dataset_adata = {}",
        "RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results') if 'OUTPUT_DIR' in locals() else 'DualGate_DEC_outputs/results'\nos.makedirs(RESULTS_DIR, exist_ok=True)\n\nall_results = []\nall_histories = {}\nall_dataset_adata = {}"
    )

c9_src = c9_src.replace(
    'adata_hvg.write_h5ad(os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{dataset_name}.h5ad"))',
    'adata_hvg.write_h5ad(os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{dataset_name}.h5ad"))'
)
c9_src = c9_src.replace(
    'df_results.to_csv(os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv"), index=False)',
    'df_results.to_csv(os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_results.csv"), index=False)'
)
c9_src = c9_src.replace(
    'summary_csv_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_summary_mean_std.csv")',
    'summary_csv_path = os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_summary_mean_std.csv")'
)
c9_src = c9_src.replace(
    'print(f"\\nAll per-seed results saved to {OUTPUT_DIR}/DualGate_DEC_benchmark_results.csv")',
    'print(f"\\nAll per-seed results saved to {RESULTS_DIR}/DualGate_DEC_benchmark_results.csv")'
)
nb['cells'][9]['source'] = to_nb_lines(c9_src)

# -------------------------------------------------------------
# 3. Update Cell 10: Cross-Seed Linearity (Save to visuals/)
# -------------------------------------------------------------
c10_src = ''.join(nb['cells'][10]['source'])
c10_src = c10_src.replace(
    'csv_fallback = os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv")',
    '''RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

csv_candidates = [
    os.path.join(RESULTS_DIR, "DualGate_DEC_benchmark_results.csv"),
    os.path.join(OUTPUT_DIR, "DualGate_DEC_benchmark_results.csv") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/DualGate_DEC_benchmark_results.csv"
]
csv_fallback = next((p for p in csv_candidates if os.path.exists(p)), None)'''
)
c10_src = c10_src.replace(
    'if os.path.exists(csv_fallback):',
    'if csv_fallback is not None and os.path.exists(csv_fallback):'
)
c10_src = c10_src.replace(
    'save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_cross_seed_linearity.png")',
    'save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_cross_seed_linearity.png")'
)
nb['cells'][10]['source'] = to_nb_lines(c10_src)

# -------------------------------------------------------------
# 4. Update Cell 11: Epoch Trajectories (Save to visuals/)
# -------------------------------------------------------------
c11_src = ''.join(nb['cells'][11]['source'])
c11_src = c11_src.replace(
    "import numpy as np\n\nif 'all_histories'",
    """import numpy as np

VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

if 'all_histories'"""
)
c11_src = c11_src.replace(
    'save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_epoch_trajectories.png")',
    'save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_epoch_trajectories.png")'
)
nb['cells'][11]['source'] = to_nb_lines(c11_src)

# -------------------------------------------------------------
# 5. Update Cell 12: Spatial Domains & Attention (Save to visuals/, load from results/)
# -------------------------------------------------------------
c12_src = ''.join(nb['cells'][12]['source'])
c12_src = c12_src.replace(
    "import scanpy as sc\n\ndatasets_to_plot",
    """import scanpy as sc

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

datasets_to_plot"""
)
c12_src = c12_src.replace(
    '''        candidate_paths = [
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad"
        ]''',
    '''        candidate_paths = [
            os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else "",
            f"DualGate_DEC_outputs/results/DualGate_DEC_adata_{d_name}.h5ad",
            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad"
        ]'''
)
c12_src = c12_src.replace(
    'save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_spatial_domains_and_attention.png")',
    'save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_spatial_domains_and_attention.png")'
)
nb['cells'][12]['source'] = to_nb_lines(c12_src)

# -------------------------------------------------------------
# 6. Update Cell 13: UMAP Suite (Save to visuals/, load from results/)
# -------------------------------------------------------------
c13_src = ''.join(nb['cells'][13]['source'])
c13_src = c13_src.replace(
    "import scanpy as sc\n\n# Resolve datasets to render",
    """import scanpy as sc

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/visuals"
os.makedirs(VISUALS_DIR, exist_ok=True)

# Resolve datasets to render"""
)
c13_src = c13_src.replace(
    '''        candidate_paths = [
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad"
        ]''',
    '''        candidate_paths = [
            os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else "",
            f"DualGate_DEC_outputs/results/DualGate_DEC_adata_{d_name}.h5ad",
            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad"
        ]'''
)
c13_src = c13_src.replace(
    'save_path = os.path.join(OUTPUT_DIR, "DualGate_DEC_latent_umap.png")',
    'save_path = os.path.join(VISUALS_DIR, "DualGate_DEC_latent_umap.png")'
)
nb['cells'][13]['source'] = to_nb_lines(c13_src)

# -------------------------------------------------------------
# 7. Update Cell 14: Biomarker Discovery (Save to biomarkers/, load from results/)
# -------------------------------------------------------------
c14_src = ''.join(nb['cells'][14]['source'])
c14_src = c14_src.replace(
    "import glob\n\nprint(\"=\"*85)",
    """import glob

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/results"
BIOMARKERS_DIR = os.path.join(OUTPUT_DIR, "biomarkers") if 'OUTPUT_DIR' in locals() else "DualGate_DEC_outputs/biomarkers"
os.makedirs(BIOMARKERS_DIR, exist_ok=True)

print("="*85)"""
)
c14_src = c14_src.replace(
    '''elif 'OUTPUT_DIR' in locals() and os.path.exists(OUTPUT_DIR):
    h5ad_files = glob.glob(os.path.join(OUTPUT_DIR, "DualGate_DEC_adata_*.h5ad"))''',
    '''elif os.path.exists(RESULTS_DIR) or ('OUTPUT_DIR' in locals() and os.path.exists(OUTPUT_DIR)):
    h5ad_files = glob.glob(os.path.join(RESULTS_DIR, "DualGate_DEC_adata_*.h5ad")) or glob.glob(os.path.join(OUTPUT_DIR, "DualGate_DEC_adata_*.h5ad"))'''
)
c14_src = c14_src.replace(
    'h5ad_path = os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad")',
    '''candidate_h5ad = [
            os.path.join(RESULTS_DIR, f"DualGate_DEC_adata_{d_name}.h5ad"),
            os.path.join(OUTPUT_DIR, f"DualGate_DEC_adata_{d_name}.h5ad") if 'OUTPUT_DIR' in locals() else ""
        ]
        h5ad_path = next((p for p in candidate_h5ad if p and os.path.exists(p)), None)'''
)
c14_src = c14_src.replace(
    'if os.path.exists(h5ad_path):',
    'if h5ad_path is not None and os.path.exists(h5ad_path):'
)
c14_src = c14_src.replace(
    'save_path = os.path.join(OUTPUT_DIR, f"DualGate_DEC_markers_{d_name}.csv")',
    'save_path = os.path.join(BIOMARKERS_DIR, f"DualGate_DEC_markers_{d_name}.csv")'
)
nb['cells'][14]['source'] = to_nb_lines(c14_src)

# Validate all code cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!')])
        ast.parse(code)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] All cells updated with structured subdirectories (results/, visuals/, biomarkers/) and validated with AST!")
