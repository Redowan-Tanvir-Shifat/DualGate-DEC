import json

with open('DualGate_DEC/DualGate_DEC_2nd run.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

c12_code = ''.join(nb['cells'][12]['source'])
with open('scratch/c12_code.py', 'w', encoding='utf-8') as f:
    f.write(c12_code)

print("Saved scratch/c12_code.py, length:", len(c12_code))
