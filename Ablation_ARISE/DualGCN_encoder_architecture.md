# DualGCN Encoder Architecture: Mathematical Foundations & Code Implementation

This document provides a comprehensive, rigorous mathematical derivation of the multi-stream Graph Convolutional Network (**DualGCN**) encoder utilized in [`arise-sill-last-mclust.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/Ablation_ARISE/arise-sill-last-mclust.ipynb). Every mathematical equation is directly cross-referenced with its corresponding implementation in PyTorch Geometric.

---

## 1. High-Level Architecture Overview

The encoder processes two spatial multi-omics modalities:
1. **Transcriptomics ($\mathbf{X}_{\text{RNA}}$):** Gene expression matrix.
2. **Complementary Modality ($\mathbf{X}_{\text{ADT}}$):** Cell-surface protein expression (ADT) or chromatin accessibility (ATAC).

The architecture decouples topological learning into **three parallel encoder streams** across distinct graph structures, followed by a **two-stage hierarchical fusion**:

```mermaid
graph TD
    RNA["x_RNA (Gene Expression)"] --> Stream1["Stream 1: RNA Sim GCN<br/>(Feature Similarity Graph)"]
    RNA --> Stream2["Stream 2: RNA Dist GCN<br/>(Spatial Distance Graph)"]
    ADT["x_ADT (Protein / ATAC)"] --> Stream3["Stream 3: Second Modality GCN<br/>(Common Spatial Graph)"]

    Stream1 -->|"x_sim (R^{N x 64})"| Fusion1["Fusion Layer 1: Intra-RNA Fusion<br/>Linear(128 -> 64)"]
    Stream2 -->|"x_dist (R^{N x 64})"| Fusion1

    Fusion1 -->|"fused (R^{N x 64})"| Fusion2["Fusion Layer 2: Cross-Modality Fusion<br/>Linear(128 -> 64)"]
    Stream3 -->|"pro (R^{N x 64})"| Fusion2

    Fusion2 --> Final["fused_pro (Final Joint Latent Embedding)<br/>R^{N x 64}"]
    Final --> Mclust["mclust Clustering (at Epoch 350)"]
```

---

## 2. Mathematical Notation & Tensor Dimensions

| Symbol | Description | Default Shape in Code |
| :--- | :--- | :--- |
| $N$ | Total number of spatial spots / cells | $N$ (e.g., $3,000 \sim 10,000$) |
| $d_{\text{RNA}}$ | Input dimension of RNA features (`in_channels`) | Number of input genes (e.g., $3,000$) |
| $q$ | Input dimension of ADT/ATAC features (`q`) | Number of proteins / ATAC components |
| $d_{\text{hidden}}$ | Hidden layer dimension (`hidden_channels`) | $512$ |
| $d_{\text{out}}$ | Output latent embedding dimension (`out_channels`) | $64$ |
| $\mathbf{X}_{\text{RNA}}$ | Input RNA feature matrix | $\mathbb{R}^{N \times d_{\text{RNA}}}$ |
| $\mathbf{X}_{\text{ADT}}$ | Input second modality feature matrix | $\mathbb{R}^{N \times q}$ |
| $\mathbf{A}_{\text{sim}}, \mathbf{W}_{\text{sim}}$ | Adjacency & weights for feature similarity graph | $\mathbb{R}^{N \times N}$ |
| $\mathbf{A}_{\text{dist}}, \mathbf{W}_{\text{dist}}$ | Adjacency & weights for spatial physical distance graph | $\mathbb{R}^{N \times N}$ |
| $\mathbf{A}_{\text{common}}, \mathbf{W}_{\text{common}}$ | Adjacency & weights for common spatial neighbor graph | $\mathbb{R}^{N \times N}$ |
| $\mathbf{Z}_{\text{final}}$ (`fused_pro`) | Final joint multi-omics embedding | $\mathbb{R}^{N \times 64}$ |

---

## 3. Core Mathematical Operation: Symmetric Normalized Graph Convolution

Every GCN layer implements the first-order localized spectral convolution formulation introduced by Kipf & Welling:

$$\mathbf{H}^{(l+1)} = \sigma \left( \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{H}^{(l)} \mathbf{W}^{(l)} \right)$$

### Detailed Operator Breakdown:
1. **Self-Loop Augmented Adjacency Matrix:**
   $$\mathbf{\tilde{A}} = \mathbf{A} + \mathbf{I}_N$$
   Adding the identity matrix $\mathbf{I}_N$ introduces self-loops so that each node's own features are retained during neighborhood aggregation.

2. **Degree Normalization Matrix:**
   $$\mathbf{\tilde{D}}_{ii} = \sum_{j=1}^{N} \mathbf{\tilde{A}}_{ij}$$
   $\mathbf{\tilde{D}}$ is a diagonal degree matrix. The symmetric normalization $\mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}}$ scales edge weights by the product of the degrees of connected nodes:
   $$\left( \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}} \right)_{ij} = \frac{\mathbf{\tilde{A}}_{ij}}{\sqrt{\mathbf{\tilde{D}}_{ii} \mathbf{\tilde{D}}_{jj}}}$$
   This normalization guarantees numerical stability and prevents feature explosion/vanishing over dense hub nodes.

3. **Message Passing:**
   For an individual cell $i$, the representation update is:
   $$\mathbf{h}_i^{(l+1)} = \sigma \left( \sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{w_{ij}}{\sqrt{\mathbf{\tilde{D}}_{ii} \mathbf{\tilde{D}}_{jj}}} \mathbf{h}_j^{(l)} \mathbf{W}^{(l)} \right)$$

In PyTorch Geometric, this entire operation is handled natively by `GCNConv(in_features, out_features)`.

---

## 4. Detailed Derivations for Each Encoder Stream

### Stream 1: RNA Expression-Similarity GCN Encoder
- **Purpose:** Learns global transcriptomic phenotype similarities between cells, regardless of physical coordinates.
- **Input:** $\mathbf{X}_{\text{RNA}} \in \mathbb{R}^{N \times d_{\text{RNA}}}$
- **Graph:** Similarity graph $(\mathbf{A}_{\text{sim}}, \mathbf{W}_{\text{sim}})$ constructed using cosine similarity over gene expression.

#### Equation:
1. **First Graph Convolution & Non-linear Activation:**
   $$\mathbf{H}_{\text{sim}}^{(1)} = \text{Dropout} \left( \text{ReLU} \left( \mathbf{\tilde{D}}_{\text{sim}}^{-\frac{1}{2}} \mathbf{\tilde{A}}_{\text{sim}} \mathbf{\tilde{D}}_{\text{sim}}^{-\frac{1}{2}} \mathbf{X}_{\text{RNA}} \mathbf{W}_{\text{RNA1}} + \mathbf{b}_{\text{RNA1}} \right), p \right)$$
   Where:
   - $\mathbf{W}_{\text{RNA1}} \in \mathbb{R}^{d_{\text{RNA}} \times d_{\text{hidden}}}$
   - $\mathbf{H}_{\text{sim}}^{(1)} \in \mathbb{R}^{N \times d_{\text{hidden}}}$ ($N \times 512$)

2. **Second Graph Convolution (Projection to Embedding Space):**
   $$\mathbf{Z}_{\text{sim}} = \mathbf{\tilde{D}}_{\text{sim}}^{-\frac{1}{2}} \mathbf{\tilde{A}}_{\text{sim}} \mathbf{\tilde{D}}_{\text{sim}}^{-\frac{1}{2}} \mathbf{H}_{\text{sim}}^{(1)} \mathbf{W}_{\text{sim\_conv}} + \mathbf{b}_{\text{sim\_conv}}$$
   Where:
   - $\mathbf{W}_{\text{sim\_conv}} \in \mathbb{R}^{d_{\text{hidden}} \times d_{\text{out}}}$
   - $\mathbf{Z}_{\text{sim}} \in \mathbb{R}^{N \times d_{\text{out}}}$ ($N \times 64$)

#### Code Implementation:
```python
# Layer definitions (DualGCN.__init__)
self.x_RNA1 = GCNConv(in_channels, hidden_channels)    # W_RNA1 (in_channels -> 512)
self.sim_conv = GCNConv(hidden_channels, out_channels) # W_sim_conv (512 -> 64)

# Forward execution (DualGCN.forward)
xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
xs = F.dropout(xs, self.dropout, training=self.training)
x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight) # Z_sim
```

---

### Stream 2: RNA Spatial-Distance GCN Encoder
- **Purpose:** Learns local tissue microenvironment context, aggregating gene expression strictly among physical neighbors on the tissue slice.
- **Input:** $\mathbf{X}_{\text{RNA}} \in \mathbb{R}^{N \times d_{\text{RNA}}}$
- **Graph:** Physical distance graph $(\mathbf{A}_{\text{dist}}, \mathbf{W}_{\text{dist}})$ constructed using Euclidean coordinates.

#### Equation:
1. **First Graph Convolution & Non-linear Activation:**
   $$\mathbf{H}_{\text{dist}}^{(1)} = \text{Dropout} \left( \text{ReLU} \left( \mathbf{\tilde{D}}_{\text{dist}}^{-\frac{1}{2}} \mathbf{\tilde{A}}_{\text{dist}} \mathbf{\tilde{D}}_{\text{dist}}^{-\frac{1}{2}} \mathbf{X}_{\text{RNA}} \mathbf{W}_{\text{RNA2}} + \mathbf{b}_{\text{RNA2}} \right), p \right)$$
   Where:
   - $\mathbf{W}_{\text{RNA2}} \in \mathbb{R}^{d_{\text{RNA}} \times d_{\text{hidden}}}$
   - $\mathbf{H}_{\text{dist}}^{(1)} \in \mathbb{R}^{N \times d_{\text{hidden}}}$ ($N \times 512$)

2. **Second Graph Convolution (Projection to Embedding Space):**
   $$\mathbf{Z}_{\text{dist}} = \mathbf{\tilde{D}}_{\text{dist}}^{-\frac{1}{2}} \mathbf{\tilde{A}}_{\text{dist}} \mathbf{\tilde{D}}_{\text{dist}}^{-\frac{1}{2}} \mathbf{H}_{\text{dist}}^{(1)} \mathbf{W}_{\text{dist\_conv}} + \mathbf{b}_{\text{dist\_conv}}$$
   Where:
   - $\mathbf{W}_{\text{dist\_conv}} \in \mathbb{R}^{d_{\text{hidden}} \times d_{\text{out}}}$
   - $\mathbf{Z}_{\text{dist}} \in \mathbb{R}^{N \times d_{\text{out}}}$ ($N \times 64$)

#### Code Implementation:
```python
# Layer definitions (DualGCN.__init__)
self.x_RNA2 = GCNConv(in_channels, hidden_channels)     # W_RNA2 (in_channels -> 512)
self.dist_conv = GCNConv(hidden_channels, out_channels) # W_dist_conv (512 -> 64)

# Forward execution (DualGCN.forward)
xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
xd = F.dropout(xd, self.dropout, training=self.training)
x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight) # Z_dist
```

---

### Stream 3: Second Modality (ADT / ATAC) GCN Encoder
- **Purpose:** Extracts localized representations of the complementary modality (cell-surface proteins or chromatin accessibility) over common spatial neighbors.
- **Input:** $\mathbf{X}_{\text{ADT}} \in \mathbb{R}^{N \times q}$
- **Graph:** Common spatial neighborhood graph $(\mathbf{A}_{\text{common}}, \mathbf{W}_{\text{common}})$.

#### Equation:
$$\mathbf{Z}_{\text{ADT}} = \mathbf{\tilde{D}}_{\text{common}}^{-\frac{1}{2}} \mathbf{\tilde{A}}_{\text{common}} \mathbf{\tilde{D}}_{\text{common}}^{-\frac{1}{2}} \mathbf{X}_{\text{ADT}} \mathbf{W}_{\text{protein3}} + \mathbf{b}_{\text{protein3}}$$
Where:
- $\mathbf{W}_{\text{protein3}} \in \mathbb{R}^{q \times d_{\text{out}}}$
- $\mathbf{Z}_{\text{ADT}} \in \mathbb{R}^{N \times d_{\text{out}}}$ ($N \times 64$)

#### Code Implementation:
```python
# Layer definition (DualGCN.__init__)
self.protein3 = GCNConv(q, out_channels) # W_protein3 (q -> 64)

# Forward execution (DualGCN.forward)
pro = self.protein3(x_ADT, common_edge_index, common_edge_weight) # Z_ADT
```

---

## 5. Hierarchical Multi-Omics Fusion Equations

After the 3 topological streams produce their representations ($\mathbf{Z}_{\text{sim}}, \mathbf{Z}_{\text{dist}}, \mathbf{Z}_{\text{ADT}}$), they are fused in a two-tier hierarchy.

### Stage 1: Intra-RNA Fusion (Expression Similarity + Spatial Distance)
The expression-similarity representation $\mathbf{Z}_{\text{sim}}$ and spatial-distance representation $\mathbf{Z}_{\text{dist}}$ are concatenated along the feature dimension:

$$\mathbf{C}_{\text{RNA}} = \left[ \mathbf{Z}_{\text{sim}} \,\|\, \mathbf{Z}_{\text{dist}} \right] \in \mathbb{R}^{N \times 2d_{\text{out}}}$$

Then mapped through an MLP projection layer to integrate spatial-contextual and functional RNA representations:

$$\mathbf{Z}_{\text{fused}} = \mathbf{C}_{\text{RNA}} \mathbf{W}_{f1} + \mathbf{b}_{f1}$$

Where:
- $\mathbf{W}_{f1} \in \mathbb{R}^{2d_{\text{out}} \times d_{\text{out}}}$ ($\mathbb{R}^{128 \times 64}$)
- $\mathbf{b}_{f1} \in \mathbb{R}^{d_{\text{out}}}$ ($\mathbb{R}^{64}$)
- $\mathbf{Z}_{\text{fused}} \in \mathbb{R}^{N \times d_{\text{out}}}$ ($N \times 64$)

#### Code Implementation:
```python
# Layer definition (DualGCN.__init__)
self.fusion_layer1 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))

# Forward execution (DualGCN.forward)
combined = torch.cat([x_sim, x_dist], dim=1) # C_RNA (shape: [N, 128])
fused = self.fusion_layer1(combined)         # Z_fused (shape: [N, 64])
```

---

### Stage 2: Cross-Modality Fusion (Integrated RNA + ADT/ATAC)
The integrated RNA embedding $\mathbf{Z}_{\text{fused}}$ is concatenated with the complementary modality embedding $\mathbf{Z}_{\text{ADT}}$:

$$\mathbf{C}_{\text{multi}} = \left[ \mathbf{Z}_{\text{fused}} \,\|\, \mathbf{Z}_{\text{ADT}} \right] \in \mathbb{R}^{N \times 2d_{\text{out}}}$$

Then projected through the final cross-modal fusion layer:

$$\mathbf{Z}_{\text{final}} = \mathbf{C}_{\text{multi}} \mathbf{W}_{f2} + \mathbf{b}_{f2}$$

Where:
- $\mathbf{W}_{f2} \in \mathbb{R}^{2d_{\text{out}} \times d_{\text{out}}}$ ($\mathbb{R}^{128 \times 64}$)
- $\mathbf{b}_{f2} \in \mathbb{R}^{d_{\text{out}}}$ ($\mathbb{R}^{64}$)
- $\mathbf{Z}_{\text{final}} \in \mathbb{R}^{N \times d_{\text{out}}}$ ($N \times 64$)

#### Code Implementation:
```python
# Layer definition (DualGCN.__init__)
self.fusion_layer2 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))

# Forward execution (DualGCN.forward)
combined_protein = torch.cat([fused, pro], dim=1) # C_multi (shape: [N, 128])
fused_pro = self.fusion_layer2(combined_protein)  # Z_final (shape: [N, 64])
```

---

## 6. Complete PyTorch Forward Pass Code

Below is the complete `forward` method in `DualGCN` directly tying all mathematical steps together:

```python
def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
            dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
    
    # ─── STREAM 1: RNA SIMILARITY GCN ───
    xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
    xs = F.dropout(xs, self.dropout, training=self.training)
    x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight)

    # ─── STREAM 2: RNA SPATIAL DISTANCE GCN ───
    xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
    xd = F.dropout(xd, self.dropout, training=self.training)
    x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight)

    # ─── STREAM 3: SECOND MODALITY (ADT/ATAC) GCN ───
    pro = self.protein3(x_ADT, common_edge_index, common_edge_weight)

    # ─── FUSION STAGE 1: INTRA-RNA FUSION ───
    combined = torch.cat([x_sim, x_dist], dim=1)
    fused = self.fusion_layer1(combined)

    # ─── FUSION STAGE 2: CROSS-MODALITY FUSION ───
    combined_protein = torch.cat([fused, pro], dim=1)
    fused_pro = self.fusion_layer2(combined_protein)

    return x_sim, x_dist, fused, fused_pro, pro
```

---

## 7. How the Final Latent Embedding is Used for Clustering

In [`arise-sill-last-mclust.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/Ablation_ARISE/arise-sill-last-mclust.ipynb):
1. The model trains for all **350 epochs** using gradient updates on reconstruction and spatial regularization losses.
2. At epoch 350, `evaluate_model(model, data)` extracts:
   $$\mathbf{Z}_{\text{final}} = \text{fused\_pro} \in \mathbb{R}^{N \times 64}$$
3. This final matrix $\mathbf{Z}_{\text{final}}$ is passed into `mclust_R()` (Gaussian Mixture Modeling) to compute the final spatial domain cluster labels:
   $$\mathbf{y}_{\text{pred}} = \text{Mclust}(\text{PCA}(\mathbf{Z}_{\text{final}}, n=20), G=K)$$
4. The predicted labels $\mathbf{y}_{\text{pred}}$ are evaluated against ground truth cell annotations using **ARI, NMI, AMI, Silhouette, CHI, DBI, and F1**.
