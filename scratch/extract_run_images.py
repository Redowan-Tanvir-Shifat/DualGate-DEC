import json
import base64
import os
from PIL import Image
import io

target = "DualGate_DEC/DualGate_DEC_1st run_withOutput.ipynb"
nb = json.load(open(target, encoding='utf-8'))

os.makedirs('scratch/inspected_run_images', exist_ok=True)

for idx in [10, 11, 12, 13]:
    c = nb['cells'][idx]
    for o_idx, out in enumerate(c.get('outputs', [])):
        data = out.get('data', {})
        if 'image/png' in data:
            img_b64 = data['image/png']
            img_bytes = base64.b64decode(img_b64)
            img = Image.open(io.BytesIO(img_bytes))
            save_p = f"scratch/inspected_run_images/cell_{idx}_out_{o_idx}.png"
            with open(save_p, 'wb') as f:
                f.write(img_bytes)
            print(f"Cell {idx} Image: size={img.size}, mode={img.mode}, saved to {save_p}")
