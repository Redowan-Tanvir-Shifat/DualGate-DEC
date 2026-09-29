import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Current cell count: {len(nb['cells'])}")

# Cell 0: Intro markdown
c0 = nb['cells'][0]

# Old code cells:
# c1: Package Installation
# c2: Imports & Environment Configuration
# c3: Preprocessing
# c4: Graph Construction
# c5: Neural Architecture
# c6: Two-Stage Training Engine (train_DualGate_DEC)
# c7: Dataset Resolver (CHOICES)
# c8: Config & Execution Loop
# c9: Per-Epoch Visual Analytics
# c10: Spatial Domain & Attention Map
# c11: Cross-Seed Linearity

# We want:
# New Cell 1: Global Configuration Cell
new_c1_source = [
    "# Cell 1: Global Configuration & Hyperparameter Initialization (DualGate-DEC)\n",
    "import os\n",
    "\n",
    "# 1. Dataset Selection: Choose indices to benchmark\n",
    "# 0: Lymph_Node_A1, 1: Lymph_Node_D1, 2: Mouse_Brain_E11, 3: Mouse_Brain_E13, 4: Mouse_Brain_E15, 5: Mouse_Brain_E18\n",
    "DATASET_INDICES = [0, 1, 2, 3, 4, 5]       # Choose datasets: [0], [0, 1], or all [0, 1, 2, 3, 4, 5]\n",
    "\n",
    "# 2. Benchmark Seeds (Standard 10-seed protocol)\n",
    "SEEDS = [42, 0, 1, 7, 123, 1234, 2022, 2023, 2024, 1337]                  # Benchmark seeds\n",
    "\n",
    "# 3. Two-Stage Training Protocol (Calibrated 180-Epoch Protocol)\n",
    "PRETRAIN_EPOCHS = 80                      # Stage 1: Representation pre-training (optimal knee of curve)\n",
    "FINETUNE_EPOCHS = 100                     # Stage 2: Spatial Potts Consensus DEC fine-tuning\n",
    "\n",
    "# 4. Clustering & Loss Hyperparameters\n",
    "TOOL = 'kmeans'                            # Pretrain evaluation tool ('kmeans' or 'mclust')\n",
    "LAMBDA_DEC = 1.0                           # Calibrated weight of DEC KL divergence loss\n",
    "LAMBDA_SPATIAL = 0.15                      # Tempered spatial Potts consensus strength\n",
    "LR = 1e-3                                  # Stage 1 learning rate (Stage 2 uses 1e-4)\n",
    "P_UPDATE_INTERVAL = 5                      # Periodic target distribution freezing interval (T=5 epochs)\n",
    "\n",
    "# 5. Output Directory Setup\n",
    "OUTPUT_DIR = \"DualGate_DEC_outputs\"\n",
    "os.makedirs(OUTPUT_DIR, exist_ok=True)\n",
    "\n",
    "print(\"=\"*75)\n",
    "print(\" DualGate-DEC: Global Configuration Initialized Successfully\")\n",
    "print(\"=\"*75)\n",
    "print(f\" • Datasets Selected : {DATASET_INDICES}\")\n",
    "print(f\" • Seeds ({len(SEEDS)} Total)    : {SEEDS}\")\n",
    "print(f\" • Epoch Schedule    : {PRETRAIN_EPOCHS} Pre-training + {FINETUNE_EPOCHS} DEC = {PRETRAIN_EPOCHS + FINETUNE_EPOCHS} Total Epochs\")\n",
    "print(f\" • Calibrated Losses : lambda_DEC = {LAMBDA_DEC}, lambda_Spatial = {LAMBDA_SPATIAL}, Base LR = {LR}\")\n",
    "print(f\" • Output Directory  : '{OUTPUT_DIR}/'\")\n",
    "print(\"=\"*75 + \"\\n\")\n"
]

new_c1 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": new_c1_source
}

# Now in old Cell 8 (Execution loop): remove the configuration variables since they are now at Cell 1
old_c8_src = ''.join(nb['cells'][8]['source'])
c8_lines = []
for line in old_c8_src.splitlines():
    # Skip the lines that were moved to Cell 1
    if any(line.strip().startswith(prefix) for prefix in [
        'DATASET_INDICES =', 'SEEDS =', 'TOOL =', 'PRETRAIN_EPOCHS =',
        'FINETUNE_EPOCHS =', 'LAMBDA_DEC =', 'LAMBDA_SPATIAL =', 'LR =',
        'OUTPUT_DIR =', 'os.makedirs(OUTPUT_DIR'
    ]):
        continue
    c8_lines.append(line)

# Update cell 8 header comment
cleaned_c8_src = '\n'.join(c8_lines)
cleaned_c8_src = cleaned_c8_src.replace(
    "# Cell 8: Global Configuration & Execution Loop (DualGate-DEC 180 Epochs)",
    "# Cell 9: Main Execution Loop across Datasets & Seeds (DualGate-DEC)"
)

new_exec_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [l + '\n' for l in cleaned_c8_src.splitlines()]
}

# Update headers of other cells:
# Old c1 -> New c2 (Cell 2: Environment & Package Installation)
# Old c2 -> New c3 (Cell 3: Imports & Environment Configuration)
# Old c3 -> New c4 (Cell 4: Universal Preprocessing Engine)
# Old c4 -> New c5 (Cell 5: Multi-View Consensus Graph Construction)
# Old c5 -> New c6 (Cell 6: Neural Architecture & Gated Attention Fusion)
# Old c6 -> New c7 (Cell 7: Clustering & Two-Stage Training Engine)
# Old c7 -> New c8 (Cell 8: Dataset Directory & Automatic Download Resolver)
# New exec -> New c9 (Cell 9: Main Execution Loop)
# Old c9 -> New c10 (Cell 10: Per-Epoch Visual Analytics)
# Old c10 -> New c11 (Cell 11: Side-by-Side Spatial Domain & Attention Map)
# Old c11 -> New c12 (Cell 12: Cross-Seed Linearity & Metric Spread Suite)

def update_cell_header(c, old_prefix, new_prefix):
    src = ''.join(c['source'])
    src = src.replace(old_prefix, new_prefix)
    c['source'] = [l + '\n' for l in src.splitlines()]
    c['execution_count'] = None
    c['outputs'] = []
    return c

c_install = update_cell_header(nb['cells'][1], "# Cell 1: Environment & Package Installation in Colab", "# Cell 2: Environment & Package Installation in Colab")
c_imports = update_cell_header(nb['cells'][2], "# Cell 2: Imports & Environment Configuration", "# Cell 3: Imports & Environment Configuration")
c_preproc = update_cell_header(nb['cells'][3], "# Cell 3: Universal Preprocessing Engine", "# Cell 4: Universal Preprocessing Engine")
c_graph   = update_cell_header(nb['cells'][4], "# Cell 4: Dual-Graph Topology & Spatial Adjacency Construction", "# Cell 5: Multi-View Consensus Graph & Spatial Adjacency Construction")
c_model   = update_cell_header(nb['cells'][5], "# Cell 5: Neural Architecture & Gated Attention Fusion", "# Cell 6: Neural Architecture & Gated Attention Fusion (DualGate-DEC)")
c_train   = update_cell_header(nb['cells'][6], "# Cell 6: Clustering & Two-Stage Training Engine", "# Cell 7: Clustering & Two-Stage Training Engine (DualGate-DEC)")
c_resolve = update_cell_header(nb['cells'][7], "# Cell 7: Dataset Directory & Automatic Download Resolver", "# Cell 8: Dataset Directory & Automatic Download Resolver")
c_plots1  = update_cell_header(nb['cells'][9], "# Cell 9: Per-Epoch Visual Analytics Suite", "# Cell 10: Per-Epoch Visual Analytics Suite")
c_plots2  = update_cell_header(nb['cells'][10], "# Cell 10: Side-by-Side Spatial Domain & Attention Map", "# Cell 11: Side-by-Side Spatial Domain & Attention Map")
c_plots3  = update_cell_header(nb['cells'][11], "# Cell 11: Cross-Seed Linearity & Metric Spread Suite", "# Cell 12: Cross-Seed Linearity & Metric Spread Suite")

new_cells = [
    c0,             # Cell 0: Intro Markdown
    new_c1,         # Cell 1: Global Configuration & Hyperparameters (Right after Intro!)
    c_install,      # Cell 2: Environment Installation
    c_imports,      # Cell 3: Imports
    c_preproc,      # Cell 4: Preprocessing
    c_graph,        # Cell 5: Multi-View Graph Construction
    c_model,        # Cell 6: Neural Architecture
    c_train,        # Cell 7: Training Engine
    c_resolve,      # Cell 8: Dataset Download Resolver
    new_exec_cell,  # Cell 9: Main Execution Loop
    c_plots1,       # Cell 10: Epoch Analytics
    c_plots2,       # Cell 11: Spatial Domain Visualizations
    c_plots3        # Cell 12: Cross-Seed Linearity Suite
]

nb['cells'] = new_cells

# Validate python syntax of all code cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code_str = ''.join(c['source'])
        clean_code = '\n'.join([l for l in code_str.splitlines() if not l.strip().startswith('!') and not l.strip().startswith('%')])
        try:
            ast.parse(clean_code)
            print(f"Cell {i:2d} syntax: VALID")
        except SyntaxError as e:
            print(f"Cell {i:2d} syntax ERROR: {e}")
            raise e

# Save back to notebook
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"\nSuccessfully updated {nb_path} with {len(nb['cells'])} cells!")
