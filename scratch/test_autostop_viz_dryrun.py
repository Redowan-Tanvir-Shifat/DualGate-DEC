import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

print("=== Dry-Run Test for Path 2 & Path 3 Components ===")

import sys
sys.path.insert(0, '.')

# Import functions from ASTRA_v1_DEC_AutoStop_Viz
from ASTRA.ASTRA_v1_DEC_AutoStop_Viz import (
    ASTRA_v1_DEC,
    compute_spatial_adj_norm,
    train_model_dec_autostop,
    plot_spatial_domains,
    plot_umap_manifold_evolution,
    plot_dec_training_dynamics
)

device = torch.device('cpu')
num_spots = 100
n_genes = 50
n_aux = 20
n_clusters = 4

# Create synthetic dummy data
np.random.seed(42)
torch.manual_seed(42)

x_rna = torch.randn(num_spots, n_genes)
x_adt = torch.randn(num_spots, n_aux)
pos = np.random.uniform(0, 100, (num_spots, 2))
y_true = pd.Series(np.random.choice(['Layer_1', 'Layer_2', 'Layer_3', 'Layer_4'], size=num_spots))

# Dummy edges
rows = np.repeat(np.arange(num_spots), 5)
cols = np.random.randint(0, num_spots, size=len(rows))
edge_index = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)

data = Data(
    x_rna=x_rna,
    x_adt=x_adt,
    sim_edge_index=edge_index,
    dist_edge_index=edge_index,
    pos=torch.tensor(pos, dtype=torch.float32)
)

adj_norm = compute_spatial_adj_norm(edge_index, num_spots, device=device)

model = ASTRA_v1_DEC(
    in_channels=n_genes,
    hidden_channels=32,
    out_channels=16,
    q_dim=n_aux,
    num_clusters=n_clusters,
    beta=5.0,
    gamma=2.0,
    delta=1.0,
    lambda_dec=1.0,
    lambda_spatial=0.15
).to(device)

print("[1/4] Running train_model_dec_autostop (mini 3 pretrain + 10 DEC epochs)...")
best_emb, best_labels, stage1_emb, best_imputed_rna, best_ep, best_stg, hist = train_model_dec_autostop(
    model=model,
    data=data,
    spatial_adj_norm=adj_norm,
    pretrain_epochs=3,
    max_finetune_epochs=10,
    min_finetune_epochs=2,
    convergence_tol=0.05, # high tol for quick trigger test
    convergence_patience=2,
    p_update_interval=2,
    lr=1e-3,
    lr_stage2=1e-4,
    beta_stage2=5.0,
    num_clusters=n_clusters,
    tool='kmeans',
    seed=42
)

print(f"-> Result: Best Ep={best_ep}, Best Stage={best_stg}, Converged={hist['converged']}, Converged Ep={hist['converged_epoch']}")
assert best_emb.shape == (num_spots, 16), "Embedding shape mismatch"
assert len(best_labels) == num_spots, "Labels length mismatch"

# Test Figure 1: Spatial Domains
print("[2/4] Testing plot_spatial_domains...")
os.makedirs("scratch/test_fig/spatial", exist_ok=True)
plot_spatial_domains(
    cell_positions=pos,
    y_true=y_true,
    y_pred=best_labels,
    dataset_name="Test_Dataset",
    ari=0.45,
    sil=0.35,
    epoch=best_ep,
    stage=best_stg,
    save_dir="scratch/test_fig/spatial"
)
assert os.path.exists("scratch/test_fig/spatial/Test_Dataset_spatial_comparison.png")
print("-> Spatial plot generated successfully!")

# Test Figure 2: UMAP Manifold Evolution
print("[3/4] Testing plot_umap_manifold_evolution...")
os.makedirs("scratch/test_fig/umap", exist_ok=True)
plot_umap_manifold_evolution(
    emb_stage1=stage1_emb,
    emb_stage2=best_emb,
    y_true=y_true,
    dataset_name="Test_Dataset",
    sil_stage1=0.20,
    sil_stage2=0.35,
    save_dir="scratch/test_fig/umap"
)
assert os.path.exists("scratch/test_fig/umap/Test_Dataset_umap_evolution.png")
print("-> UMAP evolution plot generated successfully!")

# Test Figure 3: Dynamics Dashboard
print("[4/4] Testing plot_dec_training_dynamics...")
os.makedirs("scratch/test_fig/dynamics", exist_ok=True)
plot_dec_training_dynamics(
    history=hist,
    dataset_name="Test_Dataset",
    seed=42,
    best_epoch=best_ep,
    best_sil=0.35,
    convergence_tol=0.05,
    save_dir="scratch/test_fig/dynamics"
)
assert os.path.exists("scratch/test_fig/dynamics/Test_Dataset_seed_42_dynamics.png")
print("-> Dynamics dashboard generated successfully!")

print("\n=== ALL PATH 2 & PATH 3 TESTS PASSED PERFECTLY ===")
