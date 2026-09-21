import os

SAVE_DIR = "/content/drive/MyDrive/Colab/ARISE"
os.makedirs(SAVE_DIR, exist_ok=True)



csv_path = os.path.join(SAVE_DIR, "metrics_all_datasets.csv")
df_all.to_csv(csv_path, index=False)

print(f"CSV saved to: {csv_path}")