# Cell 16: Upload & Synchronize All Outputs to Google Drive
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

# Set local timezone offset (UTC+6 for Bangladesh Standard Time, or customize as needed)
TIMEZONE_OFFSET_HOURS = 6
local_tz = datetime.timezone(datetime.timedelta(hours=TIMEZONE_OFFSET_HOURS))
now_local = datetime.datetime.now(datetime.timezone.utc).astimezone(local_tz)

# Crystal-clear human-readable date and time (e.g., "30-Sep-2026_04-05-12AM")
timestamp_readable = now_local.strftime("%d-%b-%Y_%I-%M-%S%p")

if in_colab:
    drive_dest_dir = "/content/drive/MyDrive/DualGate_DEC_outputs"
    os.makedirs(drive_dest_dir, exist_ok=True)

    print(f"\n[Drive Sync] Uploading full output folder '{OUTPUT_DIR}' to: '{drive_dest_dir}'...")
    # Copy results, visuals, biomarkers recursively
    shutil.copytree(OUTPUT_DIR, drive_dest_dir, dirs_exist_ok=True)

    # Create a compressed human-readable ZIP archive in MyDrive
    zip_path_no_ext = f"/content/drive/MyDrive/DualGate_DEC_outputs_{timestamp_readable}"
    print(f"[Drive Sync] Creating backup ZIP archive: '{zip_path_no_ext}.zip'...")
    shutil.make_archive(zip_path_no_ext, 'zip', OUTPUT_DIR)

    print("\n" + "="*85)
    print(" [SUCCESS] DUALGATE-DEC OUTPUT FOLDER FULLY SYNCHRONIZED TO GOOGLE DRIVE!")
    print(f" * Synced Folder : {drive_dest_dir}/")
    print(f"   |-- results/   : Benchmark CSVs & processed AnnData .h5ad files")
    print(f"   |-- visuals/   : 300 DPI publication charts, trajectories & UMAPs")
    print(f"   +-- biomarkers/: Full Wilcoxon marker gene CSV tables")
    print(f" * Backup ZIP    : {zip_path_no_ext}.zip")
    print(f" * Timestamp     : {now_local.strftime('%A, %B %d, %Y at %I:%M:%S %p')} (UTC+{TIMEZONE_OFFSET_HOURS})")
    print("="*85 + "\n")
else:
    print(f"\n[Local Environment] All outputs safely stored locally at: '{os.path.abspath(OUTPUT_DIR)}'")
