import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

for idx in [10, 11, 12, 13, 14]:
    print(f"\n{'='*40} CELL {idx} OUTPUTS {'='*40}")
    c = nb['cells'][idx]
    for o_idx, out in enumerate(c.get('outputs', [])):
        otype = out.get('output_type')
        print(f"--- Output {o_idx} ({otype}) ---")
        if otype == 'stream':
            text = ''.join(out.get('text', []))
            print(text[:2000]) # print up to 2000 chars
            if len(text) > 2000:
                print(f"... [truncated {len(text)-2000} chars] ...")
                print(text[-1000:])
        elif otype == 'error':
            ename = out.get('ename')
            evalue = out.get('evalue')
            tb = '\n'.join(out.get('traceback', []))
            print(f"ERROR: {ename} - {evalue}")
            print(tb)
        elif otype in ['display_data', 'execute_result']:
            data = out.get('data', {})
            print(f"Data keys: {list(data.keys())}")
            if 'text/plain' in data:
                print("Text:", str(data['text/plain'])[:200])
