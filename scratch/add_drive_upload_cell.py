import json
import ast

nb_path = 'DualGate_DEC/DualGate_DEC.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def to_nb_lines(code_str):
    lines = code_str.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

cell16_code = '''# Cell 16: Upload & Synchronize All Outputs to Google Drive
import os
import shutil
import datetime

# 1. Mount Google Drive if in Google Colab environment
try:
    from google.colab import drive
    print("[Drive Sync] Mounting Google Drive...")
    drive.mount('/content/drive')
    in_colab = True
except Exception as e:
    in_colab = False
    print(f"[Notice] Google Drive mount not available ({e}). Running in local environment.")

# 2. Upload output folder to Google Drive
OUTPUT_DIR = "DualGate_DEC_outputs" if 'OUTPUT_DIR' not in locals() else OUTPUT_DIR

if in_colab:
    drive_dest_dir = "/content/drive/MyDrive/DualGate_DEC_outputs"
    os.makedirs(drive_dest_dir, exist_ok=True)

    print(f"\\n[Drive Sync] Uploading full output folder '{OUTPUT_DIR}' to: '{drive_dest_dir}'...")
    # Copy results, visuals, biomarkers recursively
    shutil.copytree(OUTPUT_DIR, drive_dest_dir, dirs_exist_ok=True)

    # Create a compressed timestamped ZIP file in MyDrive for easy 1-click download
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path_no_ext = f"/content/drive/MyDrive/DualGate_DEC_outputs_{timestamp}"
    print(f"[Drive Sync] Creating timestamped ZIP backup: '{zip_path_no_ext}.zip'...")
    shutil.make_archive(zip_path_no_ext, 'zip', OUTPUT_DIR)

    print("\\n" + "="*85)
    print(" [SUCCESS] DUALGATE-DEC OUTPUT FOLDER FULLY SYNCHRONIZED TO GOOGLE DRIVE!")
    print(f" * Synced Folder : {drive_dest_dir}/")
    print(f"   |-- results/   : Benchmark CSVs & processed AnnData .h5ad files")
    print(f"   |-- visuals/   : 300 DPI publication charts, trajectories & UMAPs")
    print(f"   +-- biomarkers/: Full Wilcoxon marker gene CSV tables")
    print(f" * Backup ZIP    : {zip_path_no_ext}.zip")
    print("="*85 + "\\n")
else:
    print(f"\\n[Local Environment] All outputs safely stored locally at: '{os.path.abspath(OUTPUT_DIR)}'")
'''

# Check if Cell 16 already exists or needs to be appended
if len(nb['cells']) < 17:
    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_nb_lines(cell16_code)
    }
    nb['cells'].append(new_cell)
    print(f"[Success] Appended Cell 16 (Total cells: {len(nb['cells'])}).")
else:
    nb['cells'][16]['source'] = to_nb_lines(cell16_code)
    nb['cells'][16]['outputs'] = []
    nb['cells'][16]['execution_count'] = None
    print(f"[Success] Updated Cell 16 (Total cells: {len(nb['cells'])}).")

# AST validation across all code cells
for i, c in enumerate(nb['cells']):
    if c['cell_type'] == 'code':
        code = '\n'.join([l for l in ''.join(c['source']).splitlines() if not l.strip().startswith('!')])
        ast.parse(code)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("[Success] DualGate_DEC.ipynb updated and validated with 0 errors!")
