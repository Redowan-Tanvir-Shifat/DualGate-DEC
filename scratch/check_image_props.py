import json
import matplotlib.pyplot as plt
from PIL import Image

# Let's inspect the images extracted
for c_idx in [10, 11, 12, 13]:
    img_path = f"scratch/inspected_run_images/cell_{c_idx}_out_1.png"
    im = Image.open(img_path)
    print(f"Cell {c_idx}: {im.size} (Width x Height)")
