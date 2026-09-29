import json
import ast

nb_path = 'Final_Model/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

c9 = ''.join(nb['cells'][9]['source'])
c12 = ''.join(nb['cells'][12]['source'])

# Enhance Cell 9 print
old_save_intro = "    # Save AnnData outputs for top-performing seed (Peak ARI)"
new_save_intro = """    # Announce and save AnnData outputs for top-performing seed (Peak ARI)
    print(f"\\n[Best ARI Seed Selected] {dataset_name} -> Seed {top_seed} achieved peak ARI ({best_dataset_ari:.4f}) and is preserved for spatial visualization and biomarker discovery.")"""
if old_save_intro in c9:
    c9 = c9.replace(old_save_intro, new_save_intro)

# Enhance Cell 12 subtitle logic
old_c12_sub = """        # Retrieve exact seed and benchmark metrics for panel subtitle
        row_metric_str = ""
        seed_label = adata_plot.uns.get('selected_seed', None)
        if 'df_results' in locals() and df_results is not None:
            sub_m = df_results[df_results['dataset'] == d_name]
            if len(sub_m) > 0:
                if seed_label is not None and (sub_m['seed'] == seed_label).any():
                    row_s = sub_m[sub_m['seed'] == seed_label].iloc[0]
                    row_metric_str = f" (Best Seed: {seed_label} | ARI: {row_s['ARI']:.4f}, Sil: {row_s['Silhouette']:.4f})"
                else:
                    row_metric_str = f" (Mean ARI: {sub_m['ARI'].mean():.4f}, Sil: {sub_m['Silhouette'].mean():.4f})"
        elif seed_label is not None:
            row_metric_str = f" (Seed: {seed_label})" """

# Let's search flexibly in c12 for the subtitle block
for line in c12.splitlines():
    if "Best Seed:" in line:
        c12 = c12.replace("Best Seed:", "Best ARI Seed:")

if "row_metric_str = f\" (Mean ARI: {sub_m['ARI'].mean():.4f}, Sil: {sub_m['Silhouette'].mean():.4f})\"" in c12:
    replacement_fallback = """top_row = sub_m.sort_values(by='ARI', ascending=False).iloc[0]
                    row_metric_str = f" (Best ARI Seed: {top_row['seed']} | ARI: {top_row['ARI']:.4f} | Sil: {top_row['Silhouette']:.4f})" """
    c12 = c12.replace("row_metric_str = f\" (Mean ARI: {sub_m['ARI'].mean():.4f}, Sil: {sub_m['Silhouette'].mean():.4f})\"", replacement_fallback)

# Validate AST
ast.parse(c9)
ast.parse(c12)

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

nb['cells'][9]['source'] = to_nb_lines(c9)
nb['cells'][12]['source'] = to_nb_lines(c12)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] Cell 9 and Cell 12 refined for Best ARI Seed!")
