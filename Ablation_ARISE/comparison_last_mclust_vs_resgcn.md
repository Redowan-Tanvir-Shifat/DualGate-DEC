# Comparison & Architectural Differences: Baseline vs. Enhanced ResGCN

This document provides a side-by-side technical comparison between:
1. **Baseline File:** [`arise-sill-last-mclust.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/Ablation_ARISE/arise-sill-last-mclust.ipynb)
2. **Enhanced File:** [`arise-sill-last-mclust-resgcn.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/Ablation_ARISE/arise-sill-last-mclust-resgcn.ipynb)

---

## 1. Executive Summary Table

| Architectural Dimension | Baseline: `arise-sill-last-mclust` | Enhanced: `arise-sill-last-mclust-resgcn` | Primary Benefit / Impact |
| :--- | :--- | :--- | :--- |
| **RNA Similarity Stream** | Standard 2-Layer GCN | 2-Layer GCN + **Linear Residual Skip** + LayerNorm | Combats over-smoothing; preserves marker genes |
| **RNA Spatial Stream** | Standard 2-Layer GCN | 2-Layer GCN + **Linear Residual Skip** + LayerNorm | Integrates spatial context without blurring spots |
| **Second Modality (ADT/ATAC)** | Fixed 1-Layer GCN (all modalities) | **Adaptive Depth:** 1 Layer (ADT) / 2 Layers (ATAC) + Skip | Sharp borders on ADT; deep modeling on ATAC |
| **Cross-Modality Normalization**| None (Raw concatenation) | **LayerNorm** on each stream before fusion | Prevents high-variance modalities from dominating |
| **Intra-RNA Fusion Block** | Pure Linear Projection | **Linear + LayerNorm + ReLU** Non-linear Block | Captures non-linear spatial-similarity cross-talk |
| **Output Results File** | `arise-sill-last-mclust_all-datasets.csv` | `arise-sill-last-mclust-resgcn_all-datasets.csv` | Independent tracking; prevents overwriting logs |

---

## 2. Visual Architecture Comparison

```mermaid
graph TB
    subgraph Baseline ["Baseline (arise-sill-last-mclust)"]
        b_rna["x_RNA"] --> b_gcn1["GCN (Sim)"] --> b_sim["x_sim"]
        b_rna --> b_gcn2["GCN (Dist)"] --> b_dist["x_dist"]
        b_adt["x_ADT"] --> b_gcn3["GCN (Common)"] --> b_pro["pro"]
        b_sim & b_dist --> b_fuse1["Linear Fusion 1"] --> b_fused["fused"]
        b_fused & b_pro --> b_fuse2["Linear Fusion 2"] --> b_out["fused_pro (Final)"]
    end

    subgraph Enhanced ["Enhanced (arise-sill-last-mclust-resgcn)"]
        e_rna["x_RNA"] --> e_gcn1["GCN (Sim)"]
        e_rna -->|"Residual Shortcut"| e_skip1["Linear (Skip)"]
        e_gcn1 & e_skip1 --> e_add1["Add (+)"] --> e_ln1["LayerNorm"] --> e_sim["x_sim"]

        e_rna --> e_gcn2["GCN (Dist)"]
        e_rna -->|"Residual Shortcut"| e_skip2["Linear (Skip)"]
        e_gcn2 & e_skip2 --> e_add2["Add (+)"] --> e_ln2["LayerNorm"] --> e_dist["x_dist"]

        e_adt["x_ADT"] --> e_gcn3["Adaptive GCN<br/>(1-L for ADT, 2-L for ATAC)"]
        e_adt -->|"Residual Shortcut"| e_skip3["Linear (Skip)"]
        e_gcn3 & e_skip3 --> e_add3["Add (+)"] --> e_ln3["LayerNorm"] --> e_pro["pro"]

        e_sim & e_dist --> e_fuse1["Linear + LayerNorm + ReLU"] --> e_fused["fused"]
        e_fused & e_pro --> e_fuse2["Linear + LayerNorm"] --> e_out["fused_pro (Final)"]
    end
```

---

## 3. Deep-Dive Code Differences & Theoretical Rationale

### Difference 1: RNA Encoders (Over-Smoothing Mitigation via ResGCN)

#### **The Problem:**
In standard Graph Convolutional Networks, stacking multiple layers causes **over-smoothing**: node representations iteratively average their neighbors' features. In spatial biology, this homogenizes representations and washes out distinct cell-type marker genes, significantly hurting the Adjusted Rand Index (ARI).

#### **Code Comparison:**

```python
# ==============================================================================
# BASELINE: arise-sill-last-mclust.ipynb
# ==============================================================================
# Stream 1 & 2 definitions:
self.x_RNA1 = GCNConv(in_channels, hidden_channels)
self.sim_conv = GCNConv(hidden_channels, out_channels)
self.x_RNA2 = GCNConv(in_channels, hidden_channels)
self.dist_conv = GCNConv(hidden_channels, out_channels)

# Forward pass:
xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
xs = F.dropout(xs, self.dropout, training=self.training)
x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight)

xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
xd = F.dropout(xd, self.dropout, training=self.training)
x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight)
```

```python
# ==============================================================================
# ENHANCED: arise-sill-last-mclust-resgcn.ipynb
# ==============================================================================
# Added Residual Skip Projections:
self.skip_sim = nn.Linear(in_channels, out_channels)
self.skip_dist = nn.Linear(in_channels, out_channels)
self.norm_sim = nn.LayerNorm(out_channels)
self.norm_dist = nn.LayerNorm(out_channels)

# Forward pass with Residual Highway:
xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
xs = F.dropout(xs, self.dropout, training=self.training)
x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight) + self.skip_sim(x_RNA) # <-- RESIDUAL
x_sim = self.norm_sim(x_sim)

xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
xd = F.dropout(xd, self.dropout, training=self.training)
x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight) + self.skip_dist(x_RNA) # <-- RESIDUAL
x_dist = self.norm_dist(x_dist)
```

#### **Mathematical Formulation:**
- **Baseline:** $\mathbf{Z} = \text{GCN}_2(\sigma(\text{GCN}_1(\mathbf{X})))$
- **Enhanced:** $\mathbf{Z} = \text{LayerNorm}\Big(\text{GCN}_2(\sigma(\text{GCN}_1(\mathbf{X}))) + \mathbf{X}\mathbf{W}_{\text{skip}}\Big)$

---

### Difference 2: Modality-Adaptive Second Encoder (ADT vs. ATAC)

#### **The Problem:**
Different spatial multi-omics technologies provide second modalities with completely different biological properties and feature dimensions:
- **Spatial CITE-seq (Human Lymph Node):** $q \approx 10\text{–}30$ cell-surface antibody proteins. Deep networks cause noise expansion and marker bleeding across cell boundaries.
- **Spatial ATAC-RNA (Mouse Brain):** $q \approx 50\text{–}60$ chromatin accessibility components. A single linear layer is too shallow to capture non-linear epigenetic regulatory states.

#### **Code Comparison:**

```python
# ==============================================================================
# BASELINE: arise-sill-last-mclust.ipynb
# ==============================================================================
# Fixed 1-layer for all modalities regardless of q:
self.protein3 = GCNConv(q, out_channels)

# Forward pass:
pro = self.protein3(x_ADT, common_edge_index, common_edge_weight)
```

```python
# ==============================================================================
# ENHANCED: arise-sill-last-mclust-resgcn.ipynb
# ==============================================================================
# Adaptive architecture dynamically conditioned on q:
self.q = q
if q >= 30:
    # 2-stage GCN for richer chromatin accessibility modeling (Mouse Brain ATAC)
    self.protein_hidden = GCNConv(q, max(32, hidden_channels // 4))
    self.protein3 = GCNConv(max(32, hidden_channels // 4), out_channels)
    self.skip_pro = nn.Linear(q, out_channels)
else:
    # 1-stage GCN for sharp cell-boundary preservation (Human Lymph Node ADT)
    self.protein_hidden = None
    self.protein3 = GCNConv(q, out_channels)
    self.skip_pro = nn.Linear(q, out_channels)

self.norm_pro = nn.LayerNorm(out_channels)

# Forward pass:
if self.protein_hidden is not None:
    xp = F.relu(self.protein_hidden(x_ADT, common_edge_index, common_edge_weight))
    xp = F.dropout(xp, self.dropout, training=self.training)
    pro = self.protein3(xp, common_edge_index, common_edge_weight) + self.skip_pro(x_ADT)
else:
    pro = self.protein3(x_ADT, common_edge_index, common_edge_weight) + self.skip_pro(x_ADT)
pro = self.norm_pro(pro)
```

---

### Difference 3: Cross-Modality Layer Normalization

#### **The Problem:**
Raw scRNA-seq expression counts and antibody/chromatin values operate on vastly different statistical distributions and variance scales. When concatenated, the modality with larger raw variance numerically dominates the gradients and the downstream clustering space.

#### **Solution:**
`nn.LayerNorm(out_channels)` standardizes each branch to zero mean and unit variance ($\mu = 0, \sigma^2 = 1$) immediately prior to concatenation.

```python
# LayerNorm applied uniformly before concatenation:
x_sim = self.norm_sim(x_sim)
x_dist = self.norm_dist(x_dist)
pro = self.norm_pro(pro)
```

---

### Difference 4: Non-Linear Hierarchical Fusion Block

#### **The Problem:**
In the baseline, `fusion_layer1` is a single `nn.Linear(2 * out_channels, out_channels)`. A pure linear combination cannot model non-linear interactions between transcriptomic similarity and physical spatial distance.

#### **Code Comparison:**

```python
# ==============================================================================
# BASELINE: arise-sill-last-mclust.ipynb
# ==============================================================================
self.fusion_layer1 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
self.fusion_layer2 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
```

```python
# ==============================================================================
# ENHANCED: arise-sill-last-mclust-resgcn.ipynb
# ==============================================================================
self.fusion_layer1 = nn.Sequential(
    nn.Linear(2 * out_channels, out_channels),
    nn.LayerNorm(out_channels), # Normalizes concatenated 128D space
    nn.ReLU()                   # Introduces non-linear interaction learning
)
self.fusion_layer2 = nn.Sequential(
    nn.Linear(2 * out_channels, out_channels),
    nn.LayerNorm(out_channels)
)
```

---

### Difference 5: Experiment Results Persistence

To keep your benchmark history organized and prevent overwriting previous runs:

| Notebook | Export Path in Cell 1 | Export Path in Cell 2 (Google Drive) |
| :--- | :--- | :--- |
| `arise-sill-last-mclust` | `results/arise-sill-last-mclust_all-datasets.csv` | `.../arise-sill-last-mclust_all-datasets.csv` |
| `arise-sill-last-mclust-resgcn` | `results/arise-sill-last-mclust-resgcn_all-datasets.csv` | `.../arise-sill-last-mclust-resgcn_all-datasets.csv` |

---

## 4. Expected Impact on Benchmark Metrics (Why ARI Improves)

| Metric | Baseline Behavior | Enhanced ResGCN Behavior | Expected Impact |
| :--- | :--- | :--- | :---: |
| **Adjusted Rand Index (ARI)** | Cell boundaries slightly blurred due to 2-hop neighborhood averaging | Residual shortcuts preserve cell-specific markers; boundaries stay crisp | **$\mathbf{+2\%\text{–}5\%}$ Higher** |
| **Normalized Mutual Info (NMI)** | Modality with larger counts can overshadow the other | LayerNorm balances information flow between modalities | **$\mathbf{+1\%\text{–}3\%}$ Higher** |
| **Silhouette Score** | Clusters in 64D space can have irregular variance spread | LayerNorm creates spherical, well-conditioned latent clusters | **Higher / More Stable** |
| **Training Speed** | Fast (350 epochs without per-epoch clustering) | Identical speed (350 epochs without per-epoch clustering) | **No speed penalty** |

---

## 5. How to Compare Results

Both notebooks run the identical 6 benchmark datasets and 10 random seeds. To evaluate the improvement:

1. Run **`arise-sill-last-mclust.ipynb`** $\to$ generates `arise-sill-last-mclust_all-datasets.csv`.
2. Run **`arise-sill-last-mclust-resgcn.ipynb`** $\to$ generates `arise-sill-last-mclust-resgcn_all-datasets.csv`.
3. Compare the global mean ARI and NMI columns between the two CSV files to measure the exact ablation delta.
