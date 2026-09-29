import json
import os
import pandas as pd
import numpy as np

p_base = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_With_Output.ipynb'
p_robust = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_Robust_With_Output.ipynb'

nb_b = json.load(open(p_base, encoding='utf-8'))
nb_r = json.load(open(p_robust, encoding='utf-8'))

out_file = 'scratch/head_to_head_comparison.txt'

with open(out_file, 'w', encoding='utf-8') as out:
    out.write("="*90 + "\n")
    out.write(" HEAD-TO-HEAD COMPARISON: BASE GATED FUSION vs ROBUST GATED FUSION\n")
    out.write("="*90 + "\n\n")

    for name, nb in [('BASE PIPELINE', nb_b), ('ROBUST PIPELINE', nb_r)]:
        out.write(f"########################################\n {name}\n########################################\n")
        
        # Check Cell 8 outputs
        c8 = nb['cells'][8]
        out.write(f"--- Cell 8 (Benchmark Loop) [Exec count: {c8.get('execution_count')}] ---\n")
        for o in c8.get('outputs', []):
            if 'text' in o:
                txt = ''.join(o['text'])
                if 'FINAL UNIVERSAL BENCHMARK SUMMARY' in txt or 'Summary:' in txt or 'Saved' in txt:
                    out.write(txt + "\n")

        # Check Cell 11 outputs
        c11 = nb['cells'][11]
        out.write(f"\n--- Cell 11 (Cross-Seed Linearity) [Exec count: {c11.get('execution_count')}] ---\n")
        for o in c11.get('outputs', []):
            if 'text' in o:
                txt = ''.join(o['text'])
                out.write(txt + "\n")
        out.write("\n" + "="*80 + "\n\n")

print(f"Summary written to {out_file}")
