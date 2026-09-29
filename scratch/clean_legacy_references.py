import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 12
c12_source = ''.join(nb['cells'][12]['source'])
# Remove legacy candidate path
c12_source = c12_source.replace(
    '            f"ASTRA_Almost_Final/Astra_Results/ASTRA_v1_DEC_Gated_adata_{d_name}.h5ad"\n',
    ''
)
# Fix trailing comma if needed
c12_source = c12_source.replace(
    '            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad",\n        ]',
    '            f"DualGate_DEC_outputs/DualGate_DEC_adata_{d_name}.h5ad"\n        ]'
)
# Clean domain_col
c12_source = c12_source.replace(
    "domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_plot.obs else 'ASTRA_v1_DEC_Gated_domain'\n        pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if domain_col in adata_plot.obs else gt_labels",
    "domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_plot.obs else ('domain' if 'domain' in adata_plot.obs else None)\n        pred_labels = pd.factorize(adata_plot.obs[domain_col])[0] if (domain_col and domain_col in adata_plot.obs) else gt_labels"
)

# Update Cell 13
c13_source = ''.join(nb['cells'][13]['source'])
c13_source = c13_source.replace(
    "domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_curr.obs else 'ASTRA_v1_DEC_Gated_domain'\n    if domain_col not in adata_curr.obs:",
    "domain_col = 'DualGate_DEC_domain' if 'DualGate_DEC_domain' in adata_curr.obs else ('domain' if 'domain' in adata_curr.obs else None)\n    if domain_col is None or domain_col not in adata_curr.obs:"
)

# Validate AST
ast.parse(c12_source)
ast.parse(c13_source)
print("[Validation] Syntax parsed successfully for both Cell 12 and Cell 13.")

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

nb['cells'][12]['source'] = to_nb_lines(c12_source)
nb['cells'][13]['source'] = to_nb_lines(c13_source)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] Replaced all legacy 'ASTRA' references in Final_Model/DualGate_DEC.ipynb!")
