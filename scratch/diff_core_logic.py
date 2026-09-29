import json
import difflib
import re

nb_old = json.load(open('ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb', encoding='utf-8'))
nb_new = json.load(open('Final_Model/DualGate_DEC.ipynb', encoding='utf-8'))

def clean_code(source_list):
    text = ''.join(source_list)
    # Normalize branding and comments for algorithmic diffing
    text = re.sub(r'#.*', '', text) # remove comments
    text = re.sub(r'ASTRA_v1_DEC_Gated', 'DualGate_DEC', text)
    text = re.sub(r'ASTRA', 'DualGate_DEC', text)
    text = re.sub(r'train_model_dec', 'train_DualGate_DEC', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

core_pairs = [
    ("Universal Preprocessing", nb_old['cells'][3], nb_new['cells'][4]),
    ("Graph Construction", nb_old['cells'][4], nb_new['cells'][5]),
    ("Neural Architecture", nb_old['cells'][5], nb_new['cells'][6]),
    ("Training Engine", nb_old['cells'][6], nb_new['cells'][7]),
    ("Dataset Resolver", nb_old['cells'][7], nb_new['cells'][8]),
]

print("=== CHECKING CORE PIPELINE EQUIVALENCE ===")
for name, c_old, c_new in core_pairs:
    src_old = clean_code(c_old['source'])
    src_new = clean_code(c_new['source'])
    
    # Check if identical after normalizing names
    if src_old == src_new:
        print(f"[EXACT MATCH] {name}: Identical algorithm & logic!")
    else:
        # Check similarity ratio
        ratio = difflib.SequenceMatcher(None, src_old, src_new).ratio()
        print(f"[DIFFERENCE] {name}: Similarity ratio = {ratio:.4f}")
        # Print first diff chunk
        s1 = ''.join(c_old['source']).splitlines()
        s2 = ''.join(c_new['source']).splitlines()
        diff = list(difflib.unified_diff(s1, s2, fromfile='Old', tofile='New', n=2))
        print("Diff sample (first 15 lines):")
        for line in diff[:15]:
            print("  ", line)
        print("-" * 60)
