import json
import os
import base64
from PIL import Image

nb_path = 'DualGate_DEC/DualGate_DEC_2nd run.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

c15 = nb['cells'][15]
os.makedirs('scratch/cell15_images', exist_ok=True)

img_outs = [o for o in c15.get('outputs', []) if 'data' in o and 'image/png' in o['data']]
print(f"Cell 15 has {len(img_outs)} images:")

for idx, o in enumerate(img_outs):
    img_bytes = base64.b64decode(o['data']['image/png'])
    img_path = f"scratch/cell15_images/c15_img_{idx:02d}.png"
    with open(img_path, 'wb') as f:
        f.write(img_bytes)
    im = Image.open(img_path)
    print(f"Image {idx:02d} saved to {img_path} | Size: {im.size} (w={im.size[0]}, h={im.size[1]})")
