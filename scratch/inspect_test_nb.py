import json

with open('DualGate_DEC/DualGate_DEC_Test_Version.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

with open('scratch/test_nb_summary.txt', 'w', encoding='utf-8') as out:
    for i, cell in enumerate(nb['cells']):
        c_type = cell['cell_type']
        code = ''.join(cell.get('source', []))
        lines = code.split('\n')
        out.write(f"=== CELL {i} ({c_type}) ===\n")
        out.write('\n'.join(lines[:12]))
        out.write(f"\n... ({len(lines)} lines total)\n\n")

print("Saved scratch/test_nb_summary.txt")
