import torch
import torch.nn as nn
import numpy as np

# Load the code from the notebook to test end-to-end execution of Cell 5 & Cell 6 logic
import json
with open('ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_Stabilized.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Extract code from Cell 2, 4, 5, 6
code_to_exec = ""
for idx in [2, 4, 5, 6]:
    lines = [l for l in nb['cells'][idx]['source'] if not l.strip().startswith(('!', '%'))]
    code_to_exec += ''.join(lines) + '\n'

exec_scope = {}
exec(code_to_exec, exec_scope)

print("Notebook classes and functions executed cleanly into namespace!")
DualGCN_Gated = exec_scope['DualGCN_Gated']
ASTRA_v1_DEC_Gated_Stabilized = exec_scope['ASTRA_v1_DEC_Gated_Stabilized']
DualGraphData = exec_scope['DualGraphData']
train_model_dec_stabilized = exec_scope['train_model_dec_stabilized']
compute_spatial_adj_norm = exec_scope['compute_spatial_adj_norm']

# Create synthetic data with 50 nodes
num_nodes = 50
in_rna = 100
in_aux = 20
num_clusters = 4

torch.manual_seed(42)
np.random.seed(42)

x_rna = torch.randn(num_nodes, in_rna)
x_aux = torch.randn(num_nodes, in_aux)
sim_edge_index = torch.randint(0, num_nodes, (2, 100))
sim_edge_weight = torch.rand(100)
dist_edge_index = torch.randint(0, num_nodes, (2, 100))
dist_edge_weight = torch.rand(100)
common_edge_index = torch.randint(0, num_nodes, (2, 50))
common_edge_weight = torch.rand(50)

graph_data = DualGraphData(
    x_rna, x_aux,
    sim_edge_index, sim_edge_weight,
    dist_edge_index, dist_edge_weight,
    common_edge_index, common_edge_weight
)

spatial_adj_norm = compute_spatial_adj_norm(dist_edge_index, num_nodes, device='cpu')

model = ASTRA_v1_DEC_Gated_Stabilized(
    in_channels=in_rna,
    hidden_channels=32,
    out_channels=16,
    q_dim=in_aux,
    num_clusters=num_clusters
)

print("Starting 3-epoch Pretrain + 2-epoch DEC test run...")
best_emb, best_labels, best_imputed_rna, best_gates, best_ep, best_stg, hist = train_model_dec_stabilized(
    model=model,
    data=graph_data,
    spatial_adj_norm=spatial_adj_norm,
    pretrain_epochs=3,
    finetune_epochs=2,
    lr=1e-3,
    num_clusters=num_clusters,
    seed=42,
    p_update_interval=1
)

print(f"Test Run Finished! Best Epoch: {best_ep} in [{best_stg}]")
print(f"best_emb shape: {best_emb.shape}, best_labels shape: {best_labels.shape}")
print("ALL TESTS PASSED WITH 100% SUCCESS!")
