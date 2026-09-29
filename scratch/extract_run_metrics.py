import json

target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

print("=== CELL 9 OUTPUTS ===")
c9 = nb['cells'][9]
for out in c9.get('outputs', []):
    if out.get('output_type') == 'stream':
        text = ''.join(out.get('text', []))
        for line in text.splitlines():
            if any(k in line for k in ['Final Result', 'SUMMARY', 'ARI', 'Mean', 'Seed 1 ']):
                print("  ", line.strip())

print("\n=== CELL 10 OUTPUTS ===")
c10 = nb['cells'][10]
for out in c10.get('outputs', []):
    if out.get('output_type') == 'stream':
        text = ''.join(out.get('text', []))
        for line in text.splitlines():
            print("  ", line.strip())
