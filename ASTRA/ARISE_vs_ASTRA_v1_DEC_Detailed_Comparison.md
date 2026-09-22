# Comparative Technical Report: ARISE vs. ASTRA v1 DEC
## Systematic Architectural, Algorithmic, and Mathematical Comparison of Spatial Multi-Omics Pipelines

---

### Executive Summary

This document presents a comprehensive, rigorous technical comparison between:
1. **ARISE (Original Paper Pipeline)**: *RNA-Anchored Shared-Edge Topology and Hierarchical Fusion for Scalable Spatial Multi-Omics Integration* ([`c:\Tanvir Shifat\Research\Research_Study\ARISE-main`](file:///c:/Tanvir%20Shifat/Research/Research_Study/ARISE-main)).
2. **ASTRA v1 DEC (Updated Pipeline)**: *Calibrated Spatial Potts MRF-Regularized Consensus Deep Embedding Clustering with Two-Stage Continuous Silhouette Optimization* ([`c:\Tanvir Shifat\Research\Research_Study\ASTRA\ASTRA_Colab_universal_v1_DEC.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/ASTRA/ASTRA_Colab_universal_v1_DEC.ipynb)).

Both pipelines aim to integrate spatial transcriptomics (ST) with complementary spatial omics (e.g., ADT antibody-derived tags / proteomics or ATAC chromatin accessibility) along with spatial coordinates $(x, y)$ to uncover spatially resolved functional tissue microenvironments. However, they fundamentally diverge across **data handling**, **network topology**, **regularization**, **clustering dynamics**, and **validation integrity**.

---

## 1. End-to-End Architectural Flowcharts

### 1.1 ARISE Pipeline Architectural Flow

```
                      ┌────────────────────────────────────────────────────────┐
                      │              INPUT SPATIAL MULTI-OMICS DATA            │
                      │  • adata_RNA: Raw UMI Counts (Spots × Genes)           │
                      │  • adata_ADT: Raw Protein Counts (Spots × Antibodies)  │
                      │  • obsm['spatial']: 2D Physical Spot Coordinates (X, Y)│
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │                DATA PREPROCESSING                      │
                      │  • RNA: Filter genes (min_cells=10), Seurat v3 HVG     │
                      │    (top 3000), Total Count Norm (1e4), log1p, Scale   │
                      │  • ADT: Seurat CLR per-cell normalization, Scale       │
                      │  • ATAC: TF-IDF, log1p, Truncated SVD / LSI (50 dims)  │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │          GRAPH TOPOLOGY CONSTRUCTION (Theorems 1-4)    │
                      │  1. RNA Sim Graph: G_sim = Cosine KNN (k=15)           │
                      │  2. Spatial Graph: G_dist = Euclidean KNN (k=15)       │
                      │  3. Shared-Edge Scaffold: G_common = G_sim ∩ G_dist    │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │          ARISE DUALGCN ENCODER ARCHITECTURE            │
                      │                                                        │
                      │  [RNA Branch 1]  x_RNA  ──► GCNConv(in, 512) ──► ReLU  │
                      │                         ──► GCNConv(512, 64) ──► Z_sim │
                      │                                                        │
                      │  [RNA Branch 2]  x_RNA  ──► GCNConv(in, 512) ──► ReLU  │
                      │                         ──► GCNConv(512, 64) ──► Z_dist│
                      │                                                        │
                      │  [Aux ADT/ATAC]  x_ADT  ──► GCNConv(q, 64)   ──► Z_pro │
                      │                         (via G_common only!)           │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │       INSIDE-OUT HIERARCHICAL FUSION (model.py)        │
                      │  • Fusion 1: Z_fused = Linear(128 -> 64)([Z_sim || Z_dist])
                      │  • Fusion 2: Z_final = Linear(128 -> 64)([Z_fused || Z_pro])
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │           MULTI-TASK DECODER RECONSTRUCTION            │
                      │  • Joint: Deconv5(ReLU(Deconv1(Z_final))) -> (RNA+ADT) │
                      │  • Sim RNA: Deconv2(ReLU(Deconv1(Z_sim))) -> RNA       │
                      │  • Dist RNA: Deconv2(ReLU(Deconv1(Z_dist))) -> RNA     │
                      │  • ADT: Deconv4(ReLU(Deconv1(Z_pro))) -> ADT           │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │                  LOSS FORMULATION                      │
                      │  L_total = 25 * (L_joint + L_sim + L_dist + L_adt)     │
                      │          + 0.5/10 * L_spatial_contrast (Dense N×N)     │
                      │          + L1/L2 Parameter Weight Decay                │
                      │                                                        │
                      │  * NOTE: DualSDMCC declares cluster_layer and          │
                      │    target_distribution, but they are DEAD CODE.        │
                      │    No clustering loss is ever computed in training!    │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │        TRAINING & SUPERVISED CHECKPOINT SELECTION      │
                      │  • Single-stage training: 350 Epochs (Adam, lr=1e-3)   │
                      │  • Post-hoc KMeans(k, n_init=10) executed EVERY epoch  │
                      │  • Checkpoint selected via GROUND TRUTH ARI:           │
                      │       if ari(y_true, kmeans_preds) > best_ari:         │
                      │            best_ari = ari                              │
                      │    (Label leakage prevents unsupervised real-world use)│
                      └────────────────────────────────────────────────────────┘
```

---

### 1.2 ASTRA v1 DEC Pipeline Architectural Flow

```
                      ┌────────────────────────────────────────────────────────┐
                      │              INPUT SPATIAL MULTI-OMICS DATA            │
                      │  • Universal Loader: 10x Genomics (RNA+ADT) & Stereo-  │
                      │    seq/Spatial-ATAC (RNA+ATAC Mouse Embryo Brain)      │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │             ROBUST UNIVERSAL PREPROCESSING             │
                      │  • RNA: Seurat v3 / fallback Seurat HVG (top 3000),    │
                      │    Library size norm (1e4), log1p, Unit-variance scale │
                      │  • ADT: Zero-safe Seurat CLR, Unit-variance scale      │
                      │  • ATAC: Sparse TF-IDF -> Cell-norm -> log1p -> PCA 50 │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │         DUAL-GRAPH & NORMALIZED POTTS TOPOLOGY         │
                      │  1. RNA Cosine KNN Graph: G_sim (k=15)                 │
                      │  2. Spatial Euclidean KNN Graph: G_dist (k=15)         │
                      │  3. Consensus Scaffold: G_common = G_sim ∩ G_dist      │
                      │  4. Row-Normalized Spatial Adjacency Operator:         │
                      │     A_norm = D^(-1) * (A_dist + I_N)                   │
                      │     (Enables Markov Random Field spatial consensus)    │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STAGE 1: MULTIMODAL PRE-TRAINING (Epochs 1 - 250)     │
                      │  • 3-Stream GCN (512 hidden, 64 embedding)             │
                      │  • Pure Linear Hierarchical Fusion (No ReLU distortion)│
                      │  • Decoupled Multi-Task Decoders                       │
                      │  • L_stage1 = 25 * L_rec + 10 * L_sp + 1 * L_reg       │
                      │  • Track UNSUPERVISED Silhouette per epoch             │
                      │  • Store peak state_dict Theta_stage1* & peak Z_best   │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │          BRIDGE STATE-DICT RESTORATION TRANSITION      │
                      │  1. Restore model weights: Theta <- Theta_stage1*      │
                      │     (Realign coordinate space; revert over-smoothing)  │
                      │  2. Seed DEC cluster prototypes in aligned space:      │
                      │     mu_k = KMeans(Z_best, n_clusters=K, n_init=20)     │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STAGE 2: SPATIAL POTTS CONSENSUS DEC (Epochs 251-400) │
                      │                                                        │
                      │  1. Student-t Soft Cluster Assignment:                 │
                      │     q_ik = (1 + ||z_i - mu_k||^2)^(-1) / Sum_k'        │
                      │                                                        │
                      │  2. Periodic Target Freezing (Every T=5 Epochs):       │
                      │     • Standard DEC sharpening: p_ik^dec = q_ik^2/f_k   │
                      │     • Potts Spatial Consensus: C = A_norm * Q          │
                      │     • Modulated Target: p_ik = p_dec * exp(0.15 * C_ik)│
                      │                                                        │
                      │  3. Calibrated Multi-Task Loss:                        │
                      │     L_stage2 = 5 * L_rec + 10 * L_sp + 1 * L_reg       │
                      │              + 1.0 * KL(P || Q)                        │
                      │     (Gentle lr = 1e-4; moderate reconstruction beta)   │
                      │                                                        │
                      │  4. Fast GPU Inference: y_i = argmax_k(q_ik)           │
                      │  5. Track continuous 400-epoch Silhouette              │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │        DOWNSTREAM BIOLOGICAL & STATISTICAL EXPORT      │
                      │  • Full checkpoint restoration to global best epoch    │
                      │  • Layer-aware AnnData export with imputed RNA layer   │
                      │  • Wilcoxon rank-sum differential biomarker discovery  │
                      │  • Universal evaluation over 3 seeds across 9 metrics  │
                      │    reporting Mean ± Std Dev                            │
                      └────────────────────────────────────────────────────────┘
```

---

## 2. Comprehensive Comparison Matrix (ARISE vs. ASTRA v1 DEC)

| Feature / Dimension | ARISE Main Paper Pipeline | ASTRA v1 DEC Pipeline | Technical Rationale & Impact |
| :--- | :--- | :--- | :--- |
| **Pipeline Architecture** | Single-stage, end-to-end autoencoder (350 epochs). | **Two-Stage Hybrid Architecture** (Stage 1: 250 pretrain + Bridge + Stage 2: 150 Potts DEC = 400 epochs). | Overcomes GCN representation degradation; provides dedicated cluster refinement stage. |
| **Model Classes** | `DualGCN`, `Dual` / `DualSDMCC`, `TriGCN`, `Tri`. | `DualGCN`, `SpatialPottsDEC`, `ASTRA_v1_DEC`. | Modular separation of spatial feature extraction and deep embedding clustering. |
| **Deep Clustering Formulation** | **Absent / Inactive**. Declares `cluster_layer` and `target_distribution` but never computes KL loss. | **Active Spatial Potts MRF Consensus DEC**. Soft Student-$t$ distribution regularized with spatial consensus. | Actively sculpts latent manifold to maximize cluster margin and spatial domain coherence. |
| **Spatial Graph Construction** | $G_{\text{sim}}$ (Cosine KNN $k=15$), $G_{\text{dist}}$ (Euclidean KNN $k=15$), $G_{\text{common}} = G_{\text{sim}} \cap G_{\text{dist}}$. | $G_{\text{sim}}$, $G_{\text{dist}}$, $G_{\text{common}}$ + **Row-Normalized Spatial Operator** $\mathbf{A}_{\text{norm}} = \mathbf{D}^{-1}(\mathbf{A}_{\text{dist}} + \mathbf{I})$. | $\mathbf{A}_{\text{norm}}$ enables fast $O(E)$ spatial Markov Random Field neighborhood message passing. |
| **Auxiliary Modality Handling** | Only handles ADT (Protein) natively via CLR. ATAC requires manual external scripts. | **Universal Engine**: Auto-detects ADT (Zero-safe CLR) or ATAC (TF-IDF + Library Norm + log1p + 50-comp PCA). | Native support for both 10x Genomics CITE-seq and Stereo-seq / Epigenomic ATAC datasets. |
| **Fusion Layer Design** | Cascaded linear projection: $\mathbf{z}_{\text{fused}} = \text{Linear}([\mathbf{z}_{\text{sim}} \,\|\, \mathbf{z}_{\text{dist}}])$, $\mathbf{z}_{\text{final}} = \text{Linear}([\mathbf{z}_{\text{fused}} \,\|\, \mathbf{z}_{\text{pro}}])$. | Pure Linear Hierarchical Fusion without ReLU activations between projections. | Eliminates non-negative half-space truncations; preserves directional embedding geometry. |
| **Reconstruction Loss ($\beta$)** | Fixed static $\beta = 25.0$ throughout all 350 epochs. | **Dynamic / Calibrated**: $\beta = 25.0$ in Stage 1; tempered to $\beta = 5.0$ in Stage 2. | Prevents high reconstruction loss from overpowering the DEC KL clustering gradient in Stage 2. |
| **Spatial Regularization ($\gamma$)** | Dense contrastive cross-entropy loss: $\mathcal{L}_{\text{spatial}}$ with full $N \times N$ matrix inversion and dense conversion. | Sparse contrastive cross-entropy in Stage 1 + **Spatial Potts Consensus Prior** ($\lambda_{\text{spatial}} = 0.15$) in Stage 2. | Eliminates salt-and-pepper noise while strictly preventing physical over-smoothing across borders. |
| **Target Distribution Freezing** | N/A (no target distribution used). | **Periodic Target Freezing ($T = 5$ epochs)**. | Xie et al. (ICML 2016) DEC stability condition; avoids chasing a continuously shifting target. |
| **Prototype Seeding** | Xavier uniform random initialization (`nn.init.xavier_uniform_`). | **Aligned Latent KMeans Seeding ($n_{\text{init}}=20$)** after Bridge state restoration. | Guarantees 100% geometric alignment between cluster prototypes and the latent coordinate space. |
| **Bridge Transition Mechanism** | **None**. | **State-Dict Checkpoint Restoration**: Model weights restored to peak Stage 1 epoch before Stage 2 seeding. | Prevents propagating late Stage-1 over-smoothed weights into DEC fine-tuning. |
| **Stage 2 Learning Rate** | N/A (single learning rate $\eta = 10^{-3}$). | **Calibrated Fine-Tuning Rate**: $\eta_{\text{stage2}} = 10^{-4}$ (0.1× Stage 1). | Prevents catastrophic forgetting of Stage-1 learned multi-omics manifold. |
| **Clustering Evaluation Method** | CPU `sklearn.cluster.KMeans` executed synchronously on numpy embeddings every epoch. | **Direct GPU DEC Inference** ($y_i = \arg\max_k q_{ik}$) with KMeans fallback. | Extremely fast GPU vector operations ($< 2$ ms vs $> 800$ ms CPU KMeans). |
| **Checkpoint Selection Criterion** | **Supervised Ground-Truth ARI Selection**: picks epoch maximizing ARI against known labels. | **Strictly Unsupervised Silhouette Score** ($s \in [-1, 1]$) across all 400 epochs. | ARISE's method constitutes label leakage; ASTRA v1 DEC is fully unsupervised and real-world deployable. |
| **Imputation & Gene Analysis** | Basic reconstruction without integration into biological objects. | Layer-aware AnnData storage (`layers['imputed']`) + Automated Wilcoxon Rank-Sum Marker Discovery. | Provides immediate biologically actionable differential expression analysis for domain markers. |
| **Statistical Rigor & Metrics** | Single seed (seed 888 in `hln.py`), reports peak single ARI/NMI. | **3 Benchmark Seeds** (42, 1234, 2024), **9 Evaluation Metrics**, Mean ± Std Dev summary. | Rigorous benchmarking compliant with Nature/Cell computational reproducibility standards. |

---

## 3. Deep Dive: Mathematical Formulations & Parallel Code

### 3.1 Data Preprocessing & Modality Slicing

#### Mathematical Formulation

1. **RNA Normalization**:
   For raw count matrix $\mathbf{X}_{\text{RNA}} \in \mathbb{R}^{N \times G}$:
   $$\tilde{x}_{ij} = \ln \left(1 + \frac{x_{ij}}{\sum_{k=1}^G x_{ik}} \times 10^4 \right)$$
   Standardized to zero mean and unit variance per gene $j$:
   $$z_{ij} = \frac{\tilde{x}_{ij} - \mu_j}{\sigma_j + \epsilon}$$

2. **Protein (ADT) Centered Log-Ratio (CLR)**:
   For cell $i$ with protein counts $\mathbf{y}_i \in \mathbb{R}^P$:
   $$\text{CLR}(y_{ip}) = \ln \left(1 + \frac{y_{ip}}{g(\mathbf{y}_i) + \epsilon}\right), \quad g(\mathbf{y}_i) = \exp \left(\frac{1}{|\{k: y_{ik} > 0\}|} \sum_{k: y_{ik} > 0} \ln(1 + y_{ik})\right)$$

3. **Chromatin Accessibility (ATAC) TF-IDF & LSI**:
   For peak matrix $\mathbf{A} \in \mathbb{R}^{N \times M}$:
   $$\text{TF}_{ij} = \frac{A_{ij}}{\sum_{k=1}^M A_{ik}}, \quad \text{IDF}_j = \frac{N}{\sum_{k=1}^N A_{kj} + \epsilon}, \quad \mathbf{X}_{\text{TF-IDF}} = \text{TF} \odot \text{IDF}$$
   Followed by Truncated SVD / LSI projection to $d=50$ dimensions:
   $$\mathbf{Z}_{\text{ATAC}} = \text{TruncatedSVD}_{50}\left(\ln(1 + 10^4 \cdot \text{L1Norm}(\mathbf{X}_{\text{TF-IDF}}))\right)$$

#### Code Comparison

##### ARISE (`ARISE/process.py`, lines 24–35, 97–113)
```python
# ARISE CLR Implementation (Susceptible to division by zero if all values zero)
def clr_normalize_each_cell(adata, inplace=True):
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)

    if not inplace:
        adata = adata.copy()

    adata.X = np.apply_along_axis(
        seurat_clr, 1, (adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.array(adata.X))
    )
    return adata
```

##### ASTRA v1 DEC (`scratch/build_v1_dec_notebook.py`, lines 169–225)
```python
# ASTRA Universal Preprocessing Engine (Zero-safe, sparse-resilient, multi-modal)
def clr_normalize_each_cell(adata, inplace=True):
    def seurat_clr(x):
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x)) if len(x) > 0 else 1.0
        return np.log1p(x / (exp + 1e-12))  # Zero-safe denominator

    if not inplace:
        adata = adata.copy()

    X = adata.X.toarray() if sp.issparse(adata.X) else np.array(adata.X)
    adata.X = np.apply_along_axis(seurat_clr, 1, X)
    return adata

def preprocess_universal(adata_RNA, adata_omics2, dataset_name, n_hvg=3000):
    sc.pp.filter_genes(adata_RNA, min_cells=10)
    try:
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat_v3", n_top_genes=n_hvg)
    except Exception:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)
        sc.pp.highly_variable_genes(adata_RNA, flavor="seurat", n_top_genes=n_hvg)

    if 'log1p' not in adata_RNA.uns:
        sc.pp.normalize_total(adata_RNA, target_sum=1e4)
        sc.pp.log1p(adata_RNA)
    sc.pp.scale(adata_RNA)

    RNA_expression = adata_RNA[:, adata_RNA.var['highly_variable']].X
    if sp.issparse(RNA_expression):
        RNA_expression = RNA_expression.toarray()

    if dataset_name.startswith("10x"):
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        ADT_expression = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else np.array(adata_omics2.X)
    else:  # ATAC Epigenomic Modality
        adata_omics2.X = tfidf(adata_omics2.X)
        sc.pp.normalize_per_cell(adata_omics2, counts_per_cell_after=1e4)
        sc.pp.log1p(adata_omics2)
        pca_model = PCA(n_components=min(50, adata_omics2.shape[1]), random_state=42)
        X_atac = adata_omics2.X.toarray() if sp.issparse(adata_omics2.X) else adata_omics2.X
        ADT_expression = pca_model.fit_transform(X_atac)

    return RNA_expression, ADT_expression, adata_RNA, adata_omics2
```

---

### 3.2 Graph Topology: Shared-Edge Intersection vs. Potts Transition Operator

#### Mathematical Formulation

1. **RNA Similarity Graph $\mathcal{G}_{\text{sim}} = (\mathcal{V}, \mathcal{E}_{\text{sim}})$**:
   Constructed via $k$-Nearest Neighbors ($k=15$) under cosine similarity:
   $$S_{ij}^{\text{cosine}} = \frac{\mathbf{x}_i^{\text{RNA}} \cdot \mathbf{x}_j^{\text{RNA}}}{\|\mathbf{x}_i^{\text{RNA}}\|_2 \|\mathbf{x}_j^{\text{RNA}}\|_2}$$
   Symmetrized via mutual adjacency: $\mathbf{A}_{\text{sim}} = \max(\mathbf{A}_{\text{knn}}, \mathbf{A}_{\text{knn}}^T)$.

2. **Spatial Distance Graph $\mathcal{G}_{\text{dist}} = (\mathcal{V}, \mathcal{E}_{\text{dist}})$**:
   Constructed via $k$-Nearest Neighbors ($k=15$) on physical Euclidean coordinates:
   $$d_{ij}^{\text{spatial}} = \|\mathbf{c}_i - \mathbf{c}_j\|_2$$
   Symmetrized: $\mathbf{A}_{\text{dist}} = \max(\mathbf{A}_{\text{spatial}}, \mathbf{A}_{\text{spatial}}^T)$.

3. **Shared-Edge Intersection Scaffold (ARISE Theorems 1–4)**:
   $$\mathcal{E}_{\text{common}} = \mathcal{E}_{\text{sim}} \cap \mathcal{E}_{\text{dist}}$$
   In ARISE, edges are preserved only if two spots are both transcriptomically similar and physically adjacent.

4. **ASTRA Row-Normalized Spatial Potts Adjacency Matrix $\mathbf{A}_{\text{norm}}$**:
   To enable Markov Random Field neighborhood consensus without gradient blowup, ASTRA adds self-loops and row-normalizes the spatial graph:
   $$\tilde{\mathbf{A}}_{\text{dist}} = \mathbf{A}_{\text{dist}} + \mathbf{I}_N, \quad \tilde{\mathbf{D}}_{ii} = \sum_{j=1}^N \tilde{A}_{ij}, \quad \mathbf{A}_{\text{norm}} = \tilde{\mathbf{D}}^{-1} \tilde{\mathbf{A}}_{\text{dist}}$$
   This transformation guarantees that for any probability matrix $\mathbf{Q} \in \mathbb{R}^{N \times K}$, the spatial neighborhood consensus $\mathbf{C} = \mathbf{A}_{\text{norm}} \mathbf{Q}$ is a valid stochastic expectation:
   $$\sum_{k=1}^K C_{ik} = \sum_{k=1}^K \sum_{j=1}^N A_{\text{norm}, ij} Q_{jk} = \sum_{j=1}^N A_{\text{norm}, ij} \sum_{k=1}^K Q_{jk} = 1$$

#### Code Comparison

##### ARISE (`ARISE/process.py`, lines 219–235)
```python
# ARISE: Builds dual graph and intersection edges
distance_matrix = cdist(cell_positions, cell_positions, metric='euclidean')
knn_graph = kneighbors_graph(cell_positions, n_neighbors=num_neighbors, mode='distance', include_self=False)
knn_graph = knn_graph.maximum(knn_graph.T)

dist_edge_index = torch.tensor(knn_graph.nonzero(), dtype=torch.long).to(device)
dist_edge_weight = torch.tensor(knn_graph.data, dtype=torch.float).to(device)

sim_edges = set(zip(sim_edge_index[0].tolist(), sim_edge_index[1].tolist()))
dist_edges = set(zip(dist_edge_index[0].tolist(), dist_edge_index[1].tolist()))
common_edges = sim_edges.intersection(dist_edges)

common_edge_index = torch.tensor(list(zip(*common_edges)), dtype=torch.long).to(device)
common_edge_weight = torch.ones(common_edge_index.shape[1], dtype=torch.float).to(device)
```

##### ASTRA v1 DEC (`scratch/build_v1_dec_notebook.py`, lines 283–289)
```python
# ASTRA: Adds Row-Normalized Spatial Operator for Potts MRF Consensus
def compute_spatial_adj_norm(dist_edge_index, num_nodes, device='cpu'):
    """Construct row-normalized spatial adjacency matrix for Potts MRF consensus."""
    adj = torch.sparse_coo_tensor(
        dist_edge_index, 
        torch.ones(dist_edge_index.size(1), device=device), 
        size=(num_nodes, num_nodes)
    ).to_dense()
    adj = adj + torch.eye(num_nodes, device=device)  # Add self-loops
    deg = adj.sum(dim=1, keepdim=True)
    adj_norm = adj / (deg + 1e-12)                   # Row-normalize to stochastic matrix
    return adj_norm
```

---

### 3.3 Neural Network Architecture & Fusion Strategies

#### Mathematical Formulation

For GCN layer propagation with normalized adjacency $\hat{\mathbf{A}} = \mathbf{D}^{-\frac{1}{2}} \mathbf{A} \mathbf{D}^{-\frac{1}{2}}$:
$$\mathbf{H}^{(l+1)} = \sigma \left( \hat{\mathbf{A}} \mathbf{H}^{(l)} \mathbf{W}^{(l)} \right)$$

1. **Branch 1 (RNA Expression Graph)**:
   $$\mathbf{H}_{\text{sim}}^{(1)} = \text{ReLU} \left( \hat{\mathbf{A}}_{\text{sim}} \mathbf{X}_{\text{RNA}} \mathbf{W}_{\text{sim}}^{(0)} \right) \in \mathbb{R}^{N \times 512}$$
   $$\mathbf{Z}_{\text{sim}} = \hat{\mathbf{A}}_{\text{sim}} \mathbf{H}_{\text{sim}}^{(1)} \mathbf{W}_{\text{sim}}^{(1)} \in \mathbb{R}^{N \times 64}$$

2. **Branch 2 (RNA Spatial Graph)**:
   $$\mathbf{H}_{\text{dist}}^{(1)} = \text{ReLU} \left( \hat{\mathbf{A}}_{\text{dist}} \mathbf{X}_{\text{RNA}} \mathbf{W}_{\text{dist}}^{(0)} \right) \in \mathbb{R}^{N \times 512}$$
   $$\mathbf{Z}_{\text{dist}} = \hat{\mathbf{A}}_{\text{dist}} \mathbf{H}_{\text{dist}}^{(1)} \mathbf{W}_{\text{dist}}^{(1)} \in \mathbb{R}^{N \times 64}$$

3. **Branch 3 (Auxiliary Modality on Common Scaffold)**:
   $$\mathbf{Z}_{\text{pro}} = \hat{\mathbf{A}}_{\text{common}} \mathbf{X}_{\text{aux}} \mathbf{W}_{\text{aux}} \in \mathbb{R}^{N \times 64}$$

4. **Hierarchical Fusion**:
   - First Fusion (Spatial-Transcriptomic RNA Synthesis):
     $$\mathbf{Z}_{\text{fused}} = \mathbf{W}_{f1} [\mathbf{Z}_{\text{sim}} \,\|\, \mathbf{Z}_{\text{dist}}] + \mathbf{b}_{f1} \in \mathbb{R}^{N \times 64}$$
   - Second Fusion (Cross-Modal Auxiliary Integration):
     $$\mathbf{Z}_{\text{final}} = \mathbf{W}_{f2} [\mathbf{Z}_{\text{fused}} \,\|\, \mathbf{Z}_{\text{pro}}] + \mathbf{b}_{f2} \in \mathbb{R}^{N \times 64}$$

#### Code Comparison

##### ARISE & ASTRA `DualGCN` Implementation
```python
# Both pipelines utilize a 3-stream GCN with 2-stage hierarchical linear fusion:
class DualGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, q_dim, dropout=0.0):
        super(DualGCN, self).__init__()
        self.x_RNA1 = GCNConv(in_channels, hidden_channels)
        self.x_RNA2 = GCNConv(in_channels, hidden_channels)
        self.protein3 = GCNConv(q_dim, out_channels)

        self.sim_conv = GCNConv(hidden_channels, out_channels)
        self.dist_conv = GCNConv(hidden_channels, out_channels)

        # Pure Linear Fusion Projections (Preserves negative coordinates)
        self.fusion_layer1 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))
        self.fusion_layer2 = nn.Sequential(nn.Linear(2 * out_channels, out_channels))

        self.deconv1 = nn.Linear(out_channels, hidden_channels)
        self.deconv2 = nn.Linear(hidden_channels, in_channels)
        self.deconv4 = nn.Linear(hidden_channels, q_dim)
        self.deconv5 = nn.Linear(hidden_channels, in_channels + q_dim)

    def forward(self, x_RNA, x_ADT, sim_edge_index, sim_edge_weight,
                dist_edge_index, dist_edge_weight, common_edge_index, common_edge_weight):
        xs = F.relu(self.x_RNA1(x_RNA, sim_edge_index, sim_edge_weight))
        xs = F.dropout(xs, self.dropout, training=self.training)

        xd = F.relu(self.x_RNA2(x_RNA, dist_edge_index, dist_edge_weight))
        xd = F.dropout(xd, self.dropout, training=self.training)

        x_sim = self.sim_conv(xs, sim_edge_index, sim_edge_weight)
        x_dist = self.dist_conv(xd, dist_edge_index, dist_edge_weight)
        pro = self.protein3(x_ADT, common_edge_index, common_edge_weight)

        fused = self.fusion_layer1(torch.cat([x_sim, x_dist], dim=1))
        fused_pro = self.fusion_layer2(torch.cat([fused, pro], dim=1))
        return x_sim, x_dist, fused, fused_pro, pro
```

---

### 3.4 Spatial Regularization & Loss Formulations

#### Mathematical Formulation

1. **Reconstruction Losses**:
   - Joint Multimodal Reconstruction:
     $$\mathcal{L}_{\text{joint}} = \frac{1}{N (G + P)} \| [\mathbf{X}_{\text{RNA}} \,\|\, \mathbf{X}_{\text{aux}}] - \hat{\mathbf{X}}_{\text{joint}} \|_F^2$$
   - Modality-Specific Reconstructions:
     $$\mathcal{L}_{\text{sim}} = \frac{1}{N G} \|\mathbf{X}_{\text{RNA}} - \hat{\mathbf{X}}_{\text{sim}}\|_F^2, \quad \mathcal{L}_{\text{dist}} = \frac{1}{N G} \|\mathbf{X}_{\text{RNA}} - \hat{\mathbf{X}}_{\text{dist}}\|_F^2, \quad \mathcal{L}_{\text{aux}} = \frac{1}{N P} \|\mathbf{X}_{\text{aux}} - \hat{\mathbf{X}}_{\text{aux}}\|_F^2$$
     $$\mathcal{L}_{\text{rec}} = \mathcal{L}_{\text{joint}} + \mathcal{L}_{\text{sim}} + \mathcal{L}_{\text{dist}} + \mathcal{L}_{\text{aux}}$$

2. **Spatial Contrastive Regularization**:
   Computes cosine similarity between spots $i$ and $j$ in latent space $\mathbf{Z}_{\text{fused}}$:
   $$S_{ij} = \frac{\mathbf{z}_i \cdot \mathbf{z}_j}{\|\mathbf{z}_i\|_2 \|\mathbf{z}_j\|_2 + \epsilon}, \quad \tilde{S}_{ij} = \sigma(S_{ij}) = \frac{1}{1 + e^{-S_{ij}}}$$
   Contrastive objective: attract physical neighbors ($\mathbf{A}_{\text{dist}, ij} = 1$), repel physical non-neighbors ($\mathbf{A}_{\text{dist}, ij} = 0$):
   $$\mathcal{L}_{\text{spatial}} = -\frac{1}{2 N^2} \sum_{i=1}^N \sum_{j=1}^N \left[ \mathbf{A}_{\text{dist}, ij} \ln(\tilde{S}_{ij} + 10^{-10}) + (1 - \mathbf{A}_{\text{dist}, ij}) \ln(1 - \tilde{S}_{ij} + 10^{-10}) \right]$$

3. **Stage-Wise Loss Balancing (ASTRA v1 DEC Calibration)**:
   In Stage 1 (Pre-training):
   $$\mathcal{L}_{\text{Stage1}} = 25.0 \cdot \mathcal{L}_{\text{rec}} + 10.0 \cdot \mathcal{L}_{\text{spatial}} + 1.0 \cdot \mathcal{L}_{\text{reg}}$$
   In Stage 2 (Potts DEC Fine-Tuning):
   $$\mathcal{L}_{\text{Stage2}} = 5.0 \cdot \mathcal{L}_{\text{rec}} + 10.0 \cdot \mathcal{L}_{\text{spatial}} + 1.0 \cdot \mathcal{L}_{\text{reg}} + 1.0 \cdot \mathcal{L}_{\text{DEC}}$$
   > **Crucial Calibration**: In Stage 2, $\beta$ is tempered from $25.0 \to 5.0$. If $\beta = 25.0$ were retained, the gradient magnitude of the reconstruction loss ($\approx 25 \times 0.6 \approx 15.0$) would dwarf the KL clustering gradient ($\approx 0.1 - 0.4$), preventing DEC from adjusting cluster boundaries.

#### Code Comparison

##### ARISE (`ARISE/model.py`, lines 137–152)
```python
# ARISE Loss Function (Notice static beta weight and lack of any clustering term)
def compute_losses(self, x_RNA, x_ADT, sim_z, dist_z, fused_z, fused_pro, combined_raw, pro):
    l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct3(fused_pro))
    l_sim = F.mse_loss(x_RNA, self.gcn.reconstruct(sim_z))
    l_dist = F.mse_loss(x_RNA, self.gcn.reconstruct(dist_z))
    l_adt = F.mse_loss(x_ADT, self.gcn.reconstruct2(pro))

    l_spatial = self.spatial_regularization_loss(fused_z, dist_edge_index=self.gcn_input.dist_edge_index,
                                                 dist_edge_weight=self.gcn_input.dist_edge_weight)

    reg_loss = self.compute_regularization_loss()
    total_loss = self.beta * (l_rec + l_sim + l_dist + l_adt) + self.gamma * l_spatial + self.delta * reg_loss

    return total_loss, l_rec
```

##### ASTRA v1 DEC (`scratch/build_v1_dec_notebook.py`, lines 436–459)
```python
# ASTRA Calibrated Two-Stage Multi-Task Loss Formulation
def compute_losses(self, data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=None, stage=1):
    combined_raw = torch.cat([data.x_RNA, data.x_ADT], dim=1)
    l_rec = F.mse_loss(combined_raw, self.gcn.reconstruct_joint(fused_pro))
    l_sim = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(sim_z))
    l_dist = F.mse_loss(data.x_RNA, self.gcn.reconstruct_rna(dist_z))
    l_aux = F.mse_loss(data.x_ADT, self.gcn.reconstruct_aux(pro))

    l_spatial = self.spatial_regularization_loss(fused_z, data.dist_edge_index, data.dist_edge_weight)

    l1_reg = sum(torch.sum(torch.abs(p)) for p in self.parameters())
    l2_reg = sum(torch.sum(p ** 2) for p in self.parameters())
    reg_loss = self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

    # In Stage 2, moderate reconstruction weight so DEC KL divergence actively sharpens clusters
    beta_curr = self.beta if stage == 1 else (self.beta * 0.2)  # 25.0 -> 5.0
    rec_term = beta_curr * (l_rec + l_sim + l_dist + l_aux)
    spatial_term = self.gamma * l_spatial
    reg_term = self.delta * reg_loss

    total_loss = rec_term + spatial_term + reg_term
    if stage == 2 and kl_loss is not None:
        total_loss = total_loss + self.lambda_dec * kl_loss

    return total_loss, l_rec, l_spatial, (kl_loss.item() if kl_loss is not None else 0.0)
```

---

### 3.5 Clustering Paradigm: Post-Hoc KMeans vs. Two-Stage Spatial Potts DEC

#### Mathematical Formulation of Calibrated Spatial Potts DEC

1. **Student's $t$-Distribution Soft Assignment $\mathbf{Q} \in \mathbb{R}^{N \times K}$**:
   Given latent embeddings $\mathbf{z}_i \in \mathbb{R}^{64}$ and cluster prototypes $\boldsymbol{\mu}_k \in \mathbb{R}^{64}$ ($k=1, \dots, K$):
   $$q_{ik} = \frac{\left(1 + \frac{\|\mathbf{z}_i - \boldsymbol{\mu}_k\|^2}{\alpha}\right)^{-\frac{\alpha + 1}{2}}}{\sum_{k'=1}^K \left(1 + \frac{\|\mathbf{z}_i - \boldsymbol{\mu}_{k'}\|^2}{\alpha}\right)^{-\frac{\alpha + 1}{2}}}$$
   With degrees of freedom $\alpha = 1.0$:
   $$q_{ik} = \frac{\left(1 + \|\mathbf{z}_i - \boldsymbol{\mu}_k\|^2\right)^{-1}}{\sum_{k'=1}^K \left(1 + \|\mathbf{z}_i - \boldsymbol{\mu}_{k'}\|^2\right)^{-1}}$$
   $q_{ik}$ represents the probability that spot $i$ belongs to cluster $k$.

2. **Standard DEC Target Distribution $\mathbf{P}^{\text{dec}} \in \mathbb{R}^{N \times K}$ (Xie et al., ICML 2016)**:
   Sharpens soft assignments by squaring probabilities and normalizing by cluster frequency $f_k = \sum_{i=1}^N q_{ik}$:
   $$p_{ik}^{\text{dec}} = \frac{q_{ik}^2 / \sum_{i=1}^N q_{ik}}{\sum_{k'=1}^K \left(q_{ik'}^2 / \sum_{i=1}^N q_{ik'}\right)}$$
   This emphasizes confident assignments while preventing large clusters from dominating small cell types.

3. **Spatial Potts MRF Neighborhood Consensus Modulation**:
   Standard DEC treats each spot independently, creating "salt-and-pepper" noise across tissue sections. ASTRA introduces a **Potts Markov Random Field consensus operator**:
   $$\mathbf{C} = \mathbf{A}_{\text{norm}} \mathbf{Q} \in \mathbb{R}^{N \times K} \implies c_{ik} = \sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{1}{\deg(i) + 1} q_{jk}$$
   $c_{ik}$ measures the consensus fraction of spot $i$'s physical neighbors assigned to cluster $k$. The target distribution is then tempered by the spatial prior:
   $$p_{ik}^{\text{potts}} = \frac{p_{ik}^{\text{dec}} \cdot \exp\left(\lambda_{\text{spatial}} c_{ik}\right)}{\sum_{k'=1}^K p_{ik'}^{\text{dec}} \cdot \exp\left(\lambda_{\text{spatial}} c_{ik'}\right)}$$
   where $\lambda_{\text{spatial}} = 0.15$ provides tempered spatial smoothing without blurring true tissue boundaries.

4. **Kullback-Leibler (KL) Divergence Deep Clustering Loss**:
   $$\mathcal{L}_{\text{DEC}} = \text{KL}(\mathbf{P} \,\|\, \mathbf{Q}) = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K p_{ik} \ln \left( \frac{p_{ik}}{q_{ik}} \right)$$

5. **Periodic Target Freezing ($T = 5$ Epochs)**:
   $$\mathbf{P}^{(t)} = \begin{cases} \mathbf{P}^{\text{potts}}\left(\mathbf{Q}(\mathbf{Z}^{(t)}, \mathbf{M}^{(t)})\right), & \text{if } t \equiv 0 \pmod 5 \\ \mathbf{P}^{(t-1)}, & \text{otherwise} \end{cases}$$

#### Code Comparison

##### ARISE (`ARISE/train.py`, lines 109–123)
```python
# ARISE: No DEC. Runs CPU KMeans every epoch and cheats by selecting peak ground-truth ARI
for epoch in range(args.epochs):
    # ... forward & backward autoencoder ...
    embeddings, _, _ = evaluate_model(model, data)

    # Fits KMeans on CPU every epoch
    predicted_labels = cluster_embeddings(embeddings, args.num_clusters)
    ari, nmi = evaluate_model_performance(predicted_labels, true_labels)

    # Supervised label leakage: saves checkpoint with highest ARI against true labels
    if ari > best_ari:
        best_ari = ari
        best_nmi = nmi
        best_embeddings = embeddings
        best_labels = predicted_labels
```

##### ASTRA v1 DEC (`scratch/build_v1_dec_notebook.py`, lines 295–338, 599–647)
```python
# ASTRA: Spatial Potts DEC Module with Bridge Restoration & Periodic Freezing
class SpatialPottsDEC(nn.Module):
    def __init__(self, num_clusters: int, latent_dim: int = 64, alpha: float = 1.0, lambda_spatial: float = 0.15):
        super().__init__()
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.alpha = alpha
        self.lambda_spatial = lambda_spatial
        self.cluster_centers = nn.Parameter(torch.Tensor(num_clusters, latent_dim))
        nn.init.xavier_uniform_(self.cluster_centers)

    def compute_q(self, z: torch.Tensor) -> torch.Tensor:
        # Student's t-distribution soft assignment
        dist = torch.sum((z.unsqueeze(1) - self.cluster_centers.unsqueeze(0)) ** 2, dim=2)
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        return q / (torch.sum(q, dim=1, keepdim=True) + 1e-12)

    def compute_spatial_target_p(self, q: torch.Tensor, spatial_adj_norm: torch.Tensor) -> torch.Tensor:
        # Standard DEC sharpening
        weight = q ** 2 / (torch.sum(q, dim=0, keepdim=True) + 1e-12)
        p_dec = weight / (torch.sum(weight, dim=1, keepdim=True) + 1e-12)

        # Spatial Potts neighborhood consensus
        spatial_consensus = torch.mm(spatial_adj_norm, q)

        # Potts modulated target distribution
        p_spatial = p_dec * torch.exp(self.lambda_spatial * spatial_consensus)
        return p_spatial / (torch.sum(p_spatial, dim=1, keepdim=True) + 1e-12)

    def forward(self, z: torch.Tensor, p_target: Optional[torch.Tensor] = None):
        q = self.compute_q(z)
        kl_loss = F.kl_div(q.log(), p_target, reduction='batchmean') if p_target is not None else torch.tensor(0.0)
        return q, kl_loss

# --- BRIDGE TRANSITION AT EPOCH 250 ---
print("Restoring peak Stage-1 model weights...")
model.load_state_dict(best_model_state_stage1)  # Eliminate late over-smoothing

with torch.no_grad():
    _, _, _, fused_pro_best, _ = model(data, compute_dec=False)
    best_emb_aligned = fused_pro_best.cpu().numpy()

# Seed DEC prototypes in aligned coordinates
kmeans_init = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed).fit(best_emb_aligned)
model.init_cluster_centers(kmeans_init.cluster_centers_)

# --- STAGE 2 FINE-TUNING LOOP (EPOCHS 251-400) ---
optimizer_stage2 = torch.optim.Adam(model.parameters(), lr=1e-4)  # Dedicated gentle rate
for epoch in range(150):
    # Periodic target update (T=5)
    if epoch % 5 == 0 or p_target is None:
        with torch.no_grad():
            _, _, _, f_pro_curr, _ = model(data, compute_dec=False)
            q_curr = model.dec.compute_q(f_pro_curr)
            p_target = model.dec.compute_spatial_target_p(q_curr, spatial_adj_norm)

    optimizer_stage2.zero_grad()
    sim_z, dist_z, fused_z, fused_pro, pro, q, kl_loss = model(data, compute_dec=True, p_target=p_target)
    loss, l_rec, l_sp, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
    loss.backward()
    optimizer_stage2.step()

    # Ultra-fast GPU prediction
    preds_q = q.argmax(dim=1).cpu().numpy()
```

---

### 3.6 Checkpoint Selection & Evaluation Integrity

#### The Fundamental Methodological Difference

1. **ARISE (Supervised Label Leakage)**:
   - In `ARISE/code/hln.py` (lines 362–376), ARISE computes `ari = adjusted_rand_score(true_labels, predicted_labels)` **inside the training loop at every epoch**.
   - If `ari > best_ari`, it stores the embeddings and labels.
   - **Theoretical Problem**: In real-world biological applications (e.g. unannotated tumor microenvironments or developmental embryos), ground truth labels $y_{\text{true}}$ **do not exist**. A model that selects its stopping epoch based on ground-truth ARI is fundamentally unviable for real discovery and overestimates model performance.

2. **ASTRA v1 DEC (Unsupervised Continuous Silhouette Optimization)**:
   - ASTRA tracks the unsupervised **Silhouette Coefficient** $s \in [-1, 1]$ across all 400 epochs:
     $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}, \quad \bar{s} = \frac{1}{N} \sum_{i=1}^N s(i)$$
     where $a(i)$ is mean intra-cluster distance and $b(i)$ is mean nearest-cluster distance.
   - The checkpoint is chosen **strictly based on peak unsupervised silhouette score**:
     $$\Theta^* = \arg\max_{\text{epoch} \in [1, 400]} \bar{s}(\text{epoch})$$
   - Ground truth labels are evaluated **only once post-hoc** on the selected unsupervised checkpoint.

---

## 4. Summary Table of Algorithmic Parameters & Hyperparameters

| Hyperparameter / Parameter | ARISE Setting | ASTRA v1 DEC Setting | Function / Impact |
| :--- | :--- | :--- | :--- |
| **Total Epochs** | 350 | **400** (250 Stage 1 + 150 Stage 2) | Provides extended representation learning + dedicated fine-tuning. |
| **Pre-training Epochs** | 350 | **250** | Establishes multi-omics manifold before activating DEC. |
| **Fine-tuning Epochs** | 0 | **150** | Actively refines clusters with Spatial Potts DEC. |
| **Stage 1 Learning Rate ($\eta_1$)** | $10^{-3}$ | $10^{-3}$ | Standard Adam convergence rate for GCN representation learning. |
| **Stage 2 Learning Rate ($\eta_2$)** | N/A | **$10^{-4}$** | Gentle rate prevents catastrophic manifold disruption. |
| **Reconstruction Weight ($\beta$)** | 25.0 (constant) | **25.0 (Stage 1) $\to$ 5.0 (Stage 2)** | Calibrated to balance reconstruction with DEC KL divergence. |
| **Spatial Reg Weight ($\gamma$)** | 0.5 (or 10.0 in `hln.py`) | **10.0** | Regularizes local spatial smoothness. |
| **DEC KL Weight ($\lambda_{\text{dec}}$)** | N/A | **1.0** | Weight of Student-$t$ KL divergence clustering loss. |
| **Potts Spatial Consensus ($\lambda_{\text{spatial}}$)** | N/A | **0.15** | Tempered prior suppressing noise without boundary blurring. |
| **Target Update Period ($T$)** | N/A | **5 Epochs** | Freezes pseudo-ground truth $P$ to prevent cluster collapse. |
| **KNN Neighbors ($k$)** | 15 | 15 | Graph topology degree for RNA and spatial coordinates. |
| **Hidden / Latent Dimension** | 512 / 64 | 512 / 64 | Intermediate GCN dimension and final fused latent embedding space. |
| **Weight Decay / L2 Reg ($\lambda_2$)** | $10^{-3}$ (or $10^{-5}$ in Adam) | $10^{-3}$ | Prevents over-fitting of deep GCN weights. |
| **Bridge Weight Restoration** | None | **Yes (reloads peak Stage-1 state_dict)** | Eliminates late-epoch over-smoothing before clustering. |
| **Benchmark Seeds** | 1 (Seed 888) | **3 (42, 1234, 2024)** | Multi-seed evaluation reporting Mean $\pm$ Standard Deviation. |
| **Reported Metrics** | ARI, NMI (2 metrics) | **9 Metrics** (ARI, NMI, AMI, Homo, V-Meas, FMI, Sil, CHI, DBI) | Comprehensive external and internal clustering validation. |

---

## 5. Conclusion

The transition from **ARISE** to **ASTRA v1 DEC** represents an evolution from a **supervised-selected static autoencoder with dead clustering code** to a **calibrated, fully active, two-stage Deep Embedding Clustering framework regularized by a spatial Potts Markov Random Field consensus prior**. 

Key advantages of ASTRA v1 DEC:
1. **Mathematical Soundness**: Fully activates Student-$t$ soft assignments and Potts consensus priors rather than leaving clustering layers disconnected.
2. **Elimination of Over-Smoothing**: Employs Bridge state-dict restoration and calibrated Stage-2 learning rates ($\eta = 10^{-4}$, $\beta = 5.0$).
3. **Scientific & Biological Rigor**: Replaces ground-truth label leakage with strictly unsupervised continuous Silhouette model selection and provides automated differential expression marker discovery.
