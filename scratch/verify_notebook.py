import json

with open('ASTRA/ASTRA_Colab_universal_v1_DEC.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("Total cells in ASTRA_Colab_universal_v1_DEC.ipynb:", len(nb['cells']))
for i, cell in enumerate(nb['cells']):
    ctype = cell['cell_type']
    first_line = cell['source'][0].strip() if cell['source'] else 'EMPTY'
    print(f"Cell {i} [{ctype}] ({len(cell['source'])} lines): {first_line}")
