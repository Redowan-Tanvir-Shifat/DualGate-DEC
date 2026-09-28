import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def test_contrastive_balance():
    num_nodes = 1000
    # Create random embeddings
    emb = torch.randn(num_nodes, 64)
    # Simulate 15 nearest neighbors per node
    indices = torch.randint(0, num_nodes, (2, 15 * num_nodes))
    weights = torch.rand(15 * num_nodes)
    
    graph_nei = torch.sparse_coo_tensor(
        indices,
        torch.ones_like(weights),
        size=(num_nodes, num_nodes)
    ).to_dense()
    # Remove diagonal
    graph_nei = graph_nei * (1.0 - torch.eye(num_nodes))
    graph_neg = (1.0 - graph_nei) * (1.0 - torch.eye(num_nodes))
    
    # Cosine similarity
    mat = torch.matmul(emb, emb.T)
    norm = torch.norm(emb, p=2, dim=1, keepdim=True)
    mat = mat / (torch.matmul(norm, norm.T) + 1e-12)
    sim_mat = torch.sigmoid(mat)
    
    # OLD (Unbalanced)
    old_pos = torch.mul(graph_nei, torch.log(sim_mat + 1e-10)).mean()
    old_neg = torch.mul(graph_neg, torch.log(1.0 - sim_mat + 1e-10)).mean()
    old_loss = -(old_pos + old_neg) / 2.0
    
    # NEW (Strictly 1:1 Balanced by actual edge count)
    n_pos = graph_nei.sum() + 1e-10
    n_neg = graph_neg.sum() + 1e-10
    new_pos = torch.sum(graph_nei * torch.log(sim_mat + 1e-10)) / n_pos
    new_neg = torch.sum(graph_neg * torch.log(1.0 - sim_mat + 1e-10)) / n_neg
    new_loss = -(new_pos + new_neg) / 2.0
    
    print(f"Num nodes: {num_nodes}")
    print(f"Positive edges: {graph_nei.sum().item():.0f}, Negative pairs: {graph_neg.sum().item():.0f}")
    print(f"Negative-to-Positive Ratio: {graph_neg.sum().item() / graph_nei.sum().item():.2f} : 1")
    print(f"OLD: pos_term={old_pos.item():.6f}, neg_term={old_neg.item():.6f} (Neg/Pos ratio in loss: {abs(old_neg.item() / (old_pos.item() + 1e-12)):.2f})")
    print(f"NEW: pos_term={new_pos.item():.6f}, neg_term={new_neg.item():.6f} (Neg/Pos ratio in loss: {abs(new_neg.item() / (new_pos.item() + 1e-12)):.2f})")
    print(f"OLD Loss: {old_loss.item():.4f} | NEW Loss: {new_loss.item():.4f}")

if __name__ == "__main__":
    test_contrastive_balance()
