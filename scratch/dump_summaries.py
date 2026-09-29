import json

nb_path = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_EpochProfiling_With_Output.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

with open('scratch/cell_outputs.txt', 'w', encoding='utf-8') as out:
    out.write("=== CELL 8 SUMMARY OUTPUT ===\n")
    for o in nb['cells'][8]['outputs']:
        if 'text' in o and 'FINAL UNIVERSAL BENCHMARK SUMMARY' in ''.join(o['text']):
            out.write(''.join(o['text']) + '\n')

    out.write("\n=== CELL 11 LINEARITY OUTPUT ===\n")
    for o in nb['cells'][11]['outputs']:
        if 'text' in o:
            out.write(''.join(o['text']) + '\n')

    out.write("\n=== CELL 12 RECOMMENDATION SUMMARY ===\n")
    for o in nb['cells'][12]['outputs']:
        if 'text' in o:
            out.write(''.join(o['text']) + '\n')

print("Written to scratch/cell_outputs.txt")
