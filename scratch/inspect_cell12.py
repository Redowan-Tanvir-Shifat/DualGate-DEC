import json
import base64
import os

nb_path = 'DualGate_DEC/DualGate_DEC_2nd run.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
cell12 = nb['cells'][12]
print(f"Cell 12 outputs count: {len(cell12.get('outputs', []))}")
code = ''.join(cell12.get('source', []))
print("=== Cell 12 Code ===")
print(code[:2000])

os.makedirs('scratch/cell12_images', exist_ok=True)
img_count = 0
for i, out in enumerate(cell12.get('outputs', [])):
    if 'data' in out and 'image/png' in out['data']:
        img_data = base64.b64decode(out['data']['image/png'])
        img_path = f'scratch/cell12_images/cell12_img_{img_count}.png'
        with open(img_path, 'wb') as img_f:
            img_f.write(img_data)
        print(f"Saved image {img_count} to {img_path} (size: {len(img_data)} bytes)")
        img_count += 1
    elif 'text' in out:
        print(f"Text output: {''.join(out['text'])[:300]}")
