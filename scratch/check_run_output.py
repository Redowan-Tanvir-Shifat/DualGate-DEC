import json
import os
import glob

# Search for the notebook
pattern = "DualGate_DEC*withOutput*.ipynb"
found = glob.glob("**/" + pattern, recursive=True) + glob.glob(pattern)
print("Matching files found:", found)

target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
if not os.path.exists(target):
    for f in found:
        if "withoutput" in f.lower():
            target = f
            break

print(f"Reading target: {target}")
if os.path.exists(target):
    nb = json.load(open(target, encoding='utf-8'))
    print(f"Total cells: {len(nb['cells'])}")
    for i, c in enumerate(nb['cells']):
        outs = len(c.get('outputs', []))
        first = (c['source'][0] if c['source'] else '').strip()[:65]
        print(f"Cell {i:2d}: {c['cell_type']:8s} | outputs={outs:2d} | {first}")
else:
    print(f"File not found: {target}")
