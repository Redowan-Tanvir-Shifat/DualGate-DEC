import json
import os

nb_path = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_EpochProfiling_With_Output.ipynb'
out_txt = 'scratch/colab_output_summary.txt'

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

with open(out_txt, 'w', encoding='utf-8') as out:
    out.write(f"Total cells: {len(cells)}\n\n")
    for i, c in enumerate(cells):
        c_type = c['cell_type']
        outs = c.get('outputs', [])
        exec_count = c.get('execution_count')
        out.write(f"=== Cell {i} ({c_type}) [Exec Count: {exec_count}] - {len(outs)} outputs ===\n")
        
        # Print source preview
        src_preview = ''.join(c.get('source', []))[:150].strip()
        out.write(f"Source Preview:\n{src_preview}\n---\n")

        for o_idx, o in enumerate(outs):
            o_type = o.get('output_type')
            if 'text' in o:
                txt = ''.join(o['text'])
                out.write(f"  Output {o_idx} ({o_type}): text len {len(txt)}\n")
                # write first 500 chars and last 500 chars
                if len(txt) <= 1000:
                    out.write(f"  Content:\n{txt}\n")
                else:
                    out.write(f"  Head:\n{txt[:500]}\n  ...\n  Tail:\n{txt[-500:]}\n")
            elif 'data' in o:
                keys = list(o['data'].keys())
                out.write(f"  Output {o_idx} ({o_type}): data keys {keys}\n")
                if 'text/plain' in o['data']:
                    tp = ''.join(o['data']['text/plain'])
                    out.write(f"  text/plain: {tp[:300]}\n")
                if 'image/png' in o['data']:
                    out.write(f"  image/png: length {len(o['data']['image/png'])} base64 chars\n")
        out.write("\n" + "="*80 + "\n\n")

print(f"Summary written to {out_txt}")
