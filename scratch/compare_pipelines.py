import json
import difflib

path_old = 'ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb'
path_new = 'Final_Model/DualGate_DEC.ipynb'

nb_old = json.load(open(path_old, encoding='utf-8'))
nb_new = json.load(open(path_new, encoding='utf-8'))

print(f"Old notebook total cells: {len(nb_old['cells'])}")
print(f"New notebook total cells: {len(nb_new['cells'])}\n")

print("=== OLD NOTEBOOK CELLS ===")
for i, c in enumerate(nb_old['cells']):
    first = (c['source'][0] if c['source'] else '').strip()[:70]
    print(f"[{i:2d}] {c['cell_type']:8s} | {first}")

print("\n=== NEW NOTEBOOK CELLS ===")
for i, c in enumerate(nb_new['cells']):
    first = (c['source'][0] if c['source'] else '').strip()[:70]
    print(f"[{i:2d}] {c['cell_type']:8s} | {first}")
