import json

with open('DualGate_DEC/DualGate_DEC_Test_Version.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for idx in [9, 10, 11, 12, 13, 14]:
    cell = nb['cells'][idx]
    with open(f'scratch/test_cell_{idx}.py', 'w', encoding='utf-8') as out:
        out.write(''.join(cell.get('source', [])))
print('Dumped cells 9-14 to scratch/')
