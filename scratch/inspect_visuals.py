import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

for idx in [10, 11, 12, 13]:
    print(f"\n{'='*30} INSPECTING CELL {idx} {'='*30}")
    c = nb['cells'][idx]
    for o_idx, out in enumerate(c.get('outputs', [])):
        otype = out.get('output_type')
        print(f"Cell {idx} - Output {o_idx}: {otype}")
        if otype == 'stream':
            text = ''.join(out.get('text', []))
            print("Stream snippet:", text[:500].replace('\n', ' -- '))
        elif otype == 'error':
            print("ERROR:", out.get('ename'), out.get('evalue'))
            print('\n'.join(out.get('traceback', [])[:10]))
        elif otype in ['display_data', 'execute_result']:
            keys = list(out.get('data', {}).keys())
            print("Display keys:", keys)
            if 'image/png' in keys:
                print(f"   --> HAS PNG IMAGE! (length={len(out['data']['image/png'])})")
