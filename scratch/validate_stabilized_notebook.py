import json
import ast

nb_path = 'ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_Stabilized.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Validating: {nb_path}")
print(f"Total cells: {len(nb['cells'])}")
all_pass = True
for i, cell in enumerate(nb['cells']):
    ctype = cell['cell_type']
    source = ''.join(cell['source'])
    line_count = len(source.splitlines())
    if ctype == 'code':
        code_lines = [l for l in source.splitlines() if not l.strip().startswith(('!', '%'))]
        code_clean = '\n'.join(code_lines)
        try:
            ast.parse(code_clean)
            print(f"Cell {i:2d} ({ctype:8s}): {line_count:3d} lines -> AST: PASS")
        except Exception as e:
            all_pass = False
            print(f"Cell {i:2d} ({ctype:8s}): {line_count:3d} lines -> AST ERROR: {e}")
    else:
        print(f"Cell {i:2d} ({ctype:8s}): {line_count:3d} lines -> Markdown OK")

if all_pass:
    print("\nALL 11 CODE CELLS PASSED SYNTAX CHECK SUCCESSFULLY!")
