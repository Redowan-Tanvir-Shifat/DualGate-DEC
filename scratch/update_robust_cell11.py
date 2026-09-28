import json

nb_path = 'ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_Robust.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cell11 = ''.join(nb['cells'][11]['source'])
old_fb = 'csv_fallback = os.path.join(OUTPUT_DIR, "ASTRA_v1_DEC_Gated_benchmark_results.csv")'
new_fb = '''csv_candidates = [
    os.path.join(OUTPUT_DIR, "ASTRA_v1_DEC_Gated_Robust_10Seed_benchmark_results.csv"),
    os.path.join(OUTPUT_DIR, "ASTRA_v1_DEC_Gated_10Seed_benchmark_results.csv"),
    os.path.join(OUTPUT_DIR, "ASTRA_v1_DEC_Gated_benchmark_results.csv")
]
csv_fallback = next((p for p in csv_candidates if os.path.exists(p)), csv_candidates[0])'''

if old_fb in cell11:
    cell11 = cell11.replace(old_fb, new_fb)
    nb['cells'][11]['source'] = [l + '\n' for l in cell11.splitlines()]
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Updated Cell 11 CSV candidates successfully!")
else:
    print("old_fb not found or already updated.")
