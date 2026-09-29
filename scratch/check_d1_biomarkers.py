import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

c14 = nb['cells'][14]
for o_idx, out in enumerate(c14.get('outputs', [])):
    if out.get('output_type') == 'stream':
        text = ''.join(out.get('text', []))
        if 'lymph_node_D1' in text or 'D1' in text:
            print(f"--- D1 found in output {o_idx} ---")
            for line in text.splitlines():
                if any(k in line for k in ['D1', 'lymph_node', 'Warning', 'Notice', 'Error', 'Skip', 'Wilcoxon']):
                    print("  ", line)
