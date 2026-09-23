import json

for nb_name in ['ASTRA_v1_DEC_Ultimate.ipynb', 'ASTRA_v1_DEC_Ultimate_Plus.ipynb', 'ASTRA_v1_DEC_Gated_Inno1_2.ipynb']:
    nb_path = f'ASTRA_Almost_Final/{nb_name}'
    nb = json.load(open(nb_path, encoding='utf-8'))
    print(f'=== {nb_name} ===')
    for i, cell in enumerate(nb['cells']):
        for line_idx, line in enumerate(cell['source']):
            if 'TOOL' in line or 'mclust' in line:
                print(f'  Cell {i} (line {line_idx+1}): {line.strip()[:80]}')
