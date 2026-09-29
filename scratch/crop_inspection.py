from PIL import Image

im = Image.open('scratch/test_unified_visuals/DualGate_DEC_spatial_domains_and_attention_unified.png')
# Crop top 2 rows (approx first 2000 pixels)
w, h = im.size
crop_top = im.crop((0, 0, w, int(h * 0.35)))
crop_top.save('scratch/test_unified_visuals/crop_a1_d1.png')
print("Saved crop_a1_d1.png!")
