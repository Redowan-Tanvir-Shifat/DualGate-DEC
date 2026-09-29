import json

target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

for idx in [12, 13]:
    print(f"=== Checking Cell {idx} Code ===")
    src = ''.join(nb['cells'][idx]['source'])
    for line in src.splitlines():
        if 'set_title' in line or 'suptitle' in line or 'row_metric_str' in line or 'tight_layout' in line:
            print("  ", line.strip())
