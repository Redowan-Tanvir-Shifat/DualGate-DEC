import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

for i in [1, 9, 10, 11, 12, 13, 14]:
    c = nb['cells'][i]
    print(f"\n{'='*25} CELL {i} {'='*25}")
    print("Source first 3 lines:", ''.join(c['source'][:3]).strip())
    # check where it saves
    src = ''.join(c['source'])
    for line in src.splitlines():
        if any(k in line for k in ['save_path', 'to_csv', 'savefig', 'OUTPUT_DIR', 'VISUALS_DIR', 'RESULTS_DIR', 'BIOMARKERS_DIR', 'var_names_make_unique']):
            print("   ", line.strip())
