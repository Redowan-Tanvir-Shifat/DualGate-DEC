import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells currently: {len(nb['cells'])}")

# Current cell references:
c0 = nb['cells'][0]
c1 = nb['cells'][1]
c2 = nb['cells'][2]
c3 = nb['cells'][3]
c4 = nb['cells'][4]
c5 = nb['cells'][5]
c6 = nb['cells'][6]
c7 = nb['cells'][7]
c8 = nb['cells'][8]
c9 = nb['cells'][9]
c_epoch_analytics = nb['cells'][10]     # old Cell 10
c_spatial_domains = nb['cells'][11]     # old Cell 11
c_cross_seed = nb['cells'][12]          # old Cell 12
c_biomarkers = nb['cells'][13]          # old Cell 13

# Function to update cell header comment
def set_cell_header(c, old_header_start, new_header):
    lines = [l.rstrip('\n') for l in c['source']]
    if lines and lines[0].startswith(old_header_start):
        lines[0] = new_header
    else:
        lines.insert(0, new_header)
    c['source'] = [l + '\n' for l in lines]
    c['execution_count'] = None
    c['outputs'] = []
    return c

# 1. Cross-seed ARI vs Sil -> New Cell 10
c_cross_seed = set_cell_header(
    c_cross_seed,
    "# Cell",
    "# Cell 10: Cross-Seed Linearity & Metric Spread Suite (Side-by-Side: ARI vs Silhouette across Seeds)"
)

# 2. Per-epoch visual analytics -> New Cell 11
c_epoch_analytics = set_cell_header(
    c_epoch_analytics,
    "# Cell",
    "# Cell 11: Per-Epoch Visual Analytics Suite (DualGate-DEC Trajectory)"
)

# 3. Side-by-side spatial domain and attention map -> New Cell 12
c_spatial_domains = set_cell_header(
    c_spatial_domains,
    "# Cell",
    "# Cell 12: Side-by-Side Spatial Domain & Attention Map Visualization for ALL Datasets"
)

# 4. Biomarker discovery -> Cell 13
c_biomarkers = set_cell_header(
    c_biomarkers,
    "# Cell",
    "# Cell 13: Dedicated Biological Biomarker Discovery & Spatial Domain Marker Gene Analysis"
)

# Reassemble in the exact requested order:
new_cells = [
    c0,                 # Cell 0: Intro Markdown
    c1,                 # Cell 1: Global Configuration
    c2,                 # Cell 2: Package Installation
    c3,                 # Cell 3: Imports
    c4,                 # Cell 4: Preprocessing
    c5,                 # Cell 5: Graph Construction
    c6,                 # Cell 6: Neural Architecture
    c7,                 # Cell 7: Training Engine
    c8,                 # Cell 8: Dataset Resolver
    c9,                 # Cell 9: Main Execution Loop
    c_cross_seed,       # Cell 10: Cross-Seed ARI vs Silhouette
    c_epoch_analytics,  # Cell 11: Per-Epoch Visual Analytics
    c_spatial_domains,  # Cell 12: Side-by-Side Spatial Domain & Attention Maps
    c_biomarkers        # Cell 13: Biological Biomarker Discovery
]

nb['cells'] = new_cells

# Validate Python AST syntax for all cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!') and not l.strip().startswith('%')])
        try:
            ast.parse(code)
            header = c['source'][0].strip() if c['source'] else 'No source'
            print(f"Cell {i:2d} syntax: VALID | {header[:65]}")
        except SyntaxError as e:
            print(f"Cell {i:2d} syntax ERROR: {e}")
            raise e

# Save back to notebook
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"\nSuccessfully reordered notebook saved to {nb_path} with {len(nb['cells'])} cells!")
