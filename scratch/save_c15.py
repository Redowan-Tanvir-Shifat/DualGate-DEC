import json

with open('DualGate_DEC/DualGate_DEC.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

c15_code = ''.join(nb['cells'][15]['source'])
with open('scratch/c15_code.py', 'w', encoding='utf-8') as f:
    f.write(c15_code)

print("Saved scratch/c15_code.py, length:", len(c15_code))
