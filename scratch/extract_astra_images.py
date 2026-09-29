import json
import os
import base64

nb_path = 'ASTRA_Almost_Final/Colab/ASTRA_v1_DEC_GatedFusion_e180_with_output.ipynb'
if not os.path.exists(nb_path):
    print("Not found:", nb_path)
    exit(0)

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
os.makedirs('scratch/astra_images', exist_ok=True)

for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    outs = c.get('outputs', [])
    img_outs = [o for o in outs if 'data' in o and 'image/png' in o['data']]
    if len(img_outs) > 0:
        first_line = src.splitlines()[0] if src.splitlines() else ''
        print(f"Cell {i} ({len(img_outs)} images): {first_line[:60]}")
        for j, out in enumerate(img_outs):
            img_data = base64.b64decode(out['data']['image/png'])
            img_file = f"scratch/astra_images/cell_{i}_img_{j}.png"
            with open(img_file, 'wb') as f_img:
                f_img.write(img_data)
            print(f"   Saved {img_file} ({len(img_data)} bytes)")
