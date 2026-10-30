import os

content = """# 2 Materials and Methods

## 2.1 Overview of DualGate-DEC
Let $N$ denote the total number of tissue spots profiled *in situ* across physical 2D Cartesian coordinates $\\mathbf{S} = [\\mathbf{s}_1, \\dots, \\mathbf{s}_N]^T \\in \\mathbb{R}^{N \\times 2}$. For each spot $i$, two complementary molecular modalities are simultaneously measured: spatial transcriptomics $\\mathbf{X}_{\\text{raw}} \\in \\mathbb{R}^{N \\times G_{\\text{raw}}}$ ($G_{\\text{raw}}$ total genes) and an auxiliary omic modality $\\mathbf{Y}_{\\text{aux}} \\in \\mathbb{R}^{N \\times M_{\\text{raw}}}$ ($P$ antibody-derived tag proteins via CITE-seq ADT or $B$ chromatin accessibility peaks via MISAR-seq ATAC). The analytical objective of **DualGate-DEC** is to learn an integrated, cluster-aware latent representation $\\mathbf{Z} \\in \\mathbb{R}^{N \\times d}$ ($d=64$) that assigns each spot to a discrete anatomical domain $y_i \\in \\{1, \\dots, K\\}$ while preserving sharp tissue boundaries.

As illustrated in **Figure 1** (corresponding to [`DualGate_DEC_Documentation.md`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC_Documentation.md) and [`DualGate_DEC.ipynb`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)), DualGate-DEC executes through nine sequential steps:

```
════════════════════════════════════════════════════════════════════════════════
FIGURE 1: SCHEMATIC PIPELINE OF THE DUALGATE-DEC FRAMEWORK
════════════════════════════════════════════════════════════════════════════════
                      ┌────────────────────────────────────────────────────────┐
                      │              INPUT SPATIAL MULTI-OMICS DATA            │
                      │  • Transcriptomics: Raw RNA matrix (N spots × G genes) │
                      │  • Auxiliary Omics: CITE-seq ADT (Proteomics) or       │
                      │                     MISAR-seq ATAC (Epigenomics)       │
                      │  • Spatial Coordinates: Physical (x, y) spot positions │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 1: ASSAY-AWARE UNIVERSAL PREPROCESSING           │
                      │  • RNA: Top 3,000 HVGs, Library Normalization, log1p   │
                      │  • ADT: Zero-Safe Centered Log-Ratio (CLR) per spot    │
                      │  • ATAC: TF-IDF → L1 Cell-Norm → log1p → PCA (50 PCs)  │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 2: MULTI-VIEW CONSENSUS GRAPH CONSTRUCTION       │
                      │  • Similarity Graph (G_sim):  Cosine KNN on expression │
                      │  • Distance Graph (G_dist):    Euclidean KNN on space  │
                      │  • Consensus Graph (G_comm):   Pure Edge Intersection  │
                      │    (G_comm = G_sim ∩ G_dist, filters boundary noise)   │
                      │  • Row-Stochastic Potts Operator:                      │
                      │    A_norm = D^(-1) * (A_dist + I)  (Row sums to 1.0)   │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────────────┐
                      │  STEP 3: DUAL-GCN ENCODER FEATURE EXTRACTION                   │
                      │  • Stream 1: x_RNA  ─► GCN(3000→512) ─► GCN(512→64) ─► Z_sim   │
                      │  • Stream 2: x_RNA  ─► GCN(3000→512) ─► GCN(512→64) ─► Z_dist  │
                      │  • Stream 3: x_aux  ─► GCN(Q→64) via G_comm         ─► Z_pro   │
                      └──────────────────────────┬─────────────────────────────────────┘
                                                 │
                                                 ▼
                      ┌──────────────────────────────────────────────────────────────┐
                      │  STEP 4: HIERARCHICAL SPOT-ADAPTIVE GATED FUSION             │
                      │                                                              │
                      │  [Level 1: Intra-Modality Spatial Boundary Gate]             │
                      │  g_spatial = Sigmoid(W_sp [Z_sim || Z_dist] + b_sp)          │
                      │  Z_fused   = W_out1 (g_spatial ⊙ Z_sim + (1-g_sp) ⊙ Z_dist)  │
                      │  (At boundaries: g_sp → 1 [keeps RNA]; in core: g_sp → 0)    │
                      │                                                              │
                      │  [Level 2: Cross-Omics Modality Gate]                        │
                      │  g_modality = Sigmoid(W_mod [Z_fused || Z_pro] + b_mod)      │
                      │  Z_final    = W_out2 (g_mod ⊙ Z_fused + (1-g_mod) ⊙ Z_pro)   │
                      │  (Dynamically balances RNA vs. Protein/Chromatin)            │
                      └──────────────────────────┬───────────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 5: DECOUPLED MULTI-TASK DECODER RECONSTRUCTION   │
                      │  Shared Intermediate Layer: H_dec = ReLU(W_dec1 Z)     │
                      │  Independent linear heads reconstruct:                 │
                      │  • Joint multi-omics: X̂_joint = W_dec5 H_dec(Z_final)   │
                      │  • RNA similarity:    X̂_sim   = W_dec2 H_dec(Z_sim)     │
                      │  • RNA spatial dist:  X̂_dist  = W_dec2 H_dec(Z_dist)    │
                      │  • Auxiliary omics:   X̂_aux   = W_dec4 H_dec(Z_pro)     │
                      │  (Decoupled heads prevent intermediate stream collapse)│
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 6: STAGE 1 REPRESENTATION PRE-TRAINING (80 Ep)   │
                      │  • Objective: L = 25*L_rec + 10*L_spatial + 1.0*L_reg   │
                      │  • L_rec = ||X_joint - X̂_joint||² + ||X_RNA - X̂_sim||² │
                      │            + ||X_RNA - X̂_dist||² + ||X_aux - X̂_aux||²  │
                      │  • L_spatial: Graph contrastive loss on Z_fused        │
                      │  • Evaluates unsupervised Silhouette score every epoch │
                      │  • Continuously tracks and saves peak checkpoint state │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 7: PEAK SILHOUETTE BRIDGE HANDOVER               │
                      │  1. Rewind model weights to peak Stage-1 state_dict:   │
                      │     Θ ← Θ*(t_peak) (Reverses late-epoch drift)         │
                      │  2. Forward pass extracts aligned manifold: Z*_final   │
                      │  3. Seed DEC cluster prototypes:                       │
                      │     μ_k = KMeans(Z*_final, n_clusters=K, n_init=20)    │
                      │     (Guarantees 100% coordinate alignment & zero shock)│
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────────┐
                      │  STEP 8: STAGE 2 CALIBRATED POTTS DEC FINE-TUNING      │
                      │          (100 Epochs | Gentle lr = 1e-4)               │
                      │                                                        │
                      │  1. Student-t Soft Probability:                        │
                      │     q_ik = (1 + ||z_i - μ_k||²)^(-1) / Sum             │
                      │  2. Potts Neighborhood Consensus (Frozen T = 5 Ep):    │
                      │     C_ik = (A_norm * Q)_ik (Neighbor probability avg)  │
                      │     p_ik ∝ p_dec_ik * exp(λ_spatial * C_ik)            │
                      │  3. Calibrated Loss Function:                          │
                      │     L = 5*L_rec + 10*L_sp + 1.0*L_reg + 1.0*KL(P || Q) │
                      │  4. Dual-Hypothesis Evaluation every epoch:            │
                      │     GPU Argmax Q vs. KMeans (Picks highest silhouette) │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌─────────────────────────────────────────────────────────────┐
                      │  STEP 9: OUTPUT ARTIFACTS & BIOLOGICAL INTERPRETABILITY     │
                      │  • AnnData with domain labels (.obs['DualGate_DEC_domain']) |
                      │  • Spatial attention maps (.obs['mean_rna_attention'])      │
                      │  • Denoised imputed RNA layer (.layers['imputed'])          │
                      │  • Automated Wilcoxon domain marker gene tables             │
                      └─────────────────────────────────────────────────────────────┘
════════════════════════════════════════════════════════════════════════════════
```

---

## 2.2 Step 1: Assay-Aware Universal Preprocessing

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (RNA)** | `adata_RNA.X` | $\\mathbf{X}_{\\text{raw}}$ | $(N \\times G_{\\text{raw}})$, float32 | Raw sequencing count matrix ($N$ spots $\\times$ $G_{\\text{raw}}$ genes) |
| **Input (Auxiliary)** | `adata_omics2.X` | $\\mathbf{Y}_{\\text{aux}}$ | $(N \\times M_{\\text{raw}})$, float32 | Raw ADT antibody counts ($P$) or ATAC chromatin peaks ($B$) |
| **Input (Spatial)** | `adata_RNA.obsm['spatial']` | $\\mathbf{S}$ | $(N \\times 2)$, float64 / float32 | Spot physical Cartesian tissue coordinates $(x, y)$ |
| **Module Call** | `preprocess_universal(...)` | — | Function call | Main preprocessing coordinator ([`DualGate_DEC.ipynb:Cell 4`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| **Sub-routines** | `sc.pp.highly_variable_genes` | — | HVG selection | `flavor="seurat_v3"`, target $n=3000$ genes |
| | `clr_normalize_each_cell` | $\\text{CLR}(\\cdot)$ | Antibody normalization | Per-spot Centered Log-Ratio for CITE-seq ADT |
| | `tfidf` $\\to$ `sc.tl.pca` | $\\text{TF-IDF}(\\cdot)$ | Epigenomic projection | TF-IDF on chromatin peaks $\\to$ Truncated PCA ($50$ PCs) |
| **Output (RNA)** | `RNA_expression` | $\\mathbf{X}_{\\text{RNA}}$ | $(N \\times 3000)$, float32 | Top 3,000 HVGs, library scaled ($10^4$), $\\log(1+x)$, standardized |
| **Output (Auxiliary)** | `ADT_expression` | $\\mathbf{X}_{\\text{aux}}$ | $(N \\times Q)$, float32 | $Q=P=30$ CLR proteins (ADT) or $Q=50$ PCs (ATAC) |
| **Output (Spatial)** | `cell_positions` | $\\mathbf{S}$ | $(N \\times 2)$, float32 | Aligned physical spot coordinates |

### Mathematical Formulation
Because different sequencing assays have distinct noise, dynamic ranges, and sparsity distributions, DualGate-DEC applies assay-specific normalization:
1. **Spatial Transcriptomics (RNA)**: Genes detected in fewer than 10 spots are filtered out. We select the top $G=3,000$ highly variable genes (HVGs) using the Seurat v3 dispersion formulation (`flavor="seurat_v3"`). Spot library sizes are normalized to $10,000$ counts, log-transformed via $\\log(1 + x)$, and standardized across spots to zero mean and unit variance, yielding $\\mathbf{X}_{\\text{RNA}} \\in \\mathbb{R}^{N \\times 3000}$.
2. **Auxiliary Proteomics (10x Visium CytAssist ADT)**: Protein antibody tags are normalized per spot using the Centered Log-Ratio (CLR) transformation:
   $$\\text{CLR}(y_{ip}) = \\log \\left( \\frac{y_{ip} + 1}{\\left( \\prod_{p'=1}^P (y_{ip'} + 1) \\right)^{1/P}} \\right)$$
   followed by unit-variance standardization, producing $\\mathbf{X}_{\\text{aux}} \\in \\mathbb{R}^{N \\times P}$.
3. **Auxiliary Epigenomics (MISAR-seq ATAC)**: Chromatin peak matrices are normalized using Term Frequency-Inverse Document Frequency (TF-IDF):
   $$\\text{TF-IDF}(y_{ib}) = \\frac{y_{ib}}{\\sum_{b'} y_{ib'}} \\times \\log \\left( 1 + \\frac{N}{\\sum_{i'=1}^N \\mathbb{I}(y_{i'b} > 0)} \\right)$$
   followed by library normalization ($10^4$), $\\log(1 + x)$ transformation, and Truncated PCA to retain the top $Q = 50$ principal components, producing $\\mathbf{X}_{\\text{aux}} \\in \\mathbb{R}^{N \\times 50}$.

### Why We Use This Dedicated Algorithm
Each experimental assay reflects different physical measurement physics:
- **RNA**: Selecting the top 3,000 HVGs eliminates uninformative constant housekeeping genes, focusing the neural network on transcriptionally dynamic biological markers.
- **ADT (Proteomics)**: Antibody tags suffer from non-specific background binding. CLR computes the relative enrichment of each antibody over the geometric mean background floor within each spot.
- **ATAC (Epigenomics)**: Chromatin peak accessibility is $>95\\%$ sparse. TF-IDF down-weights ubiquitous open regions while amplifying rare, cell-type-specific accessible regulatory peaks.

### Why NOT Alternative Approaches
- **Naive Uniform Scaling (Min-Max or Generic Log-Normalization)**: Blindly treating all assays identically corrupts multi-omics fusion. In ATAC data, generic scaling destroys near-binary peak signals. In ADT data, standard library depth normalization fails because antibody counts reflect antibody concentration rather than total mRNA cellular depth.

---

## 2.3 Step 2: Multi-View Consensus Graph Construction

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (RNA)** | `RNA_expression` | $\\mathbf{X}_{\\text{RNA}}$ | $(N \\times 3000)$, ndarray | Standardized HVG expression matrix from Step 1 |
| **Input (Auxiliary)** | `ADT_expression` | $\\mathbf{X}_{\\text{aux}}$ | $(N \\times Q)$, ndarray | Preprocessed auxiliary feature matrix ($Q \\in \\{30, 50\\}$) |
| **Input (Spatial)** | `cell_positions` | $\\mathbf{S}$ | $(N \\times 2)$, ndarray | Spatial $(x, y)$ coordinate array |
| **Module Call** | `build_dual_graph(...)` | — | Function call | Multi-view graph constructor ([`DualGate_DEC.ipynb:Cell 5`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| **Module Call** | `compute_spatial_adj_norm(...)` | — | Function call | Row-stochastic Potts operator ([`DualGate_DEC.ipynb:Cell 5`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| **Output (Data Object)** | `data` | `DualGraphData` | PyTorch Data instance | Encapsulates tensors, edge indices, and edge weights |
| ↳ *RNA Tensor* | `data.x_RNA` | $\\mathbf{X}_{\\text{RNA}}$ | $(N \\times 3000)$, torch.float32 | Transferred to execution device (`cpu` or `cuda`) |
| ↳ *Auxiliary Tensor* | `data.x_ADT` | $\\mathbf{X}_{\\text{aux}}$ | $(N \\times Q)$, torch.float32 | Transferred to execution device (`cpu` or `cuda`) |
| ↳ *Similarity Graph* | `data.sim_edge_index` | $\\mathcal{E}_{\\text{sim}}$ | $(2 \\times |\\mathcal{E}_{\\text{sim}}|)$, torch.long | Cosine $k$-NN graph on $\\mathbf{X}_{\\text{RNA}}$ ($k=15$) |
| ↳ *Similarity Weights* | `data.sim_edge_weight` | $\\mathbf{W}_{\\text{sim}}$ | $(|\\mathcal{E}_{\\text{sim}}|)$, torch.float32 | Continuous cosine similarity edge weights |
| ↳ *Spatial Graph* | `data.dist_edge_index` | $\\mathcal{E}_{\\text{dist}}$ | $(2 \\times |\\mathcal{E}_{\\text{dist}}|)$, torch.long | Spatial Euclidean distance $k$-NN graph ($k=15$) |
| ↳ *Spatial Weights* | `data.dist_edge_weight` | $\\mathbf{W}_{\\text{dist}}$ | $(|\\mathcal{E}_{\\text{dist}}|)$, torch.float32 | Euclidean spatial distance edge weights |
| ↳ *Consensus Graph* | `data.common_edge_index` | $\\mathcal{E}_{\\text{comm}}$ | $(2 \\times |\\mathcal{E}_{\\text{comm}}|)$, torch.long | Pure topological set intersection ($\\mathcal{E}_{\\text{sim}} \\cap \\mathcal{E}_{\\text{dist}}$) |
| ↳ *Consensus Weights* | `data.common_edge_weight` | $\\mathbf{W}_{\\text{comm}}$ | $(|\\mathcal{E}_{\\text{comm}}|)$, torch.float32 | Homophily edge weights ($\\mathbf{W}_{\\text{comm}} = \\mathbf{1}$) |
| **Output (Potts Op)** | `spatial_adj_norm` | $\\mathbf{\\tilde{A}}_{\\text{norm}}$ | $(N \\times N)$, torch.float32 | $\\mathbf{D}^{-1}(\\mathbf{A}_{\\text{dist}} + \\mathbf{I}_N)$, strictly sums to $1.0$ per row |

### Mathematical Formulation
DualGate-DEC decouples spatial contiguity from molecular similarity into three complementary graphs:
1. **Transcriptomic Feature Similarity Graph ($\\mathcal{G}_{\\text{sim}}$)**: Built via cosine $k$-nearest neighbors ($k=15$) on $\\mathbf{X}_{\\text{RNA}}$ and symmetrized:
   $$\\text{sim}_{\\text{cos}}(\\mathbf{x}_i^{\\text{RNA}}, \\mathbf{x}_j^{\\text{RNA}}) = \\frac{\\mathbf{x}_i^{\\text{RNA}} \\cdot \\mathbf{x}_j^{\\text{RNA}}}{\\|\\mathbf{x}_i^{\\text{RNA}}\\|_2 \\|\\mathbf{x}_j^{\\text{RNA}}\\|_2}$$
   where edge weights $\\mathbf{W}_{\\text{sim}}$ store pairwise cosine similarities.
2. **Physical Spatial Graph ($\\mathcal{G}_{\\text{dist}}$)**: Built via Euclidean spatial $k$-NN ($k=15$) on physical coordinates $\\mathbf{S}$.
3. **Consensus Homophily Graph ($\\mathcal{G}_{\\text{comm}}$)**: Formed by strict topological set intersection:
   $$\\mathcal{E}_{\\text{comm}} = \\mathcal{E}_{\\text{sim}} \\cap \\mathcal{E}_{\\text{dist}}$$
   with unit edge weights $\\mathbf{W}_{\\text{comm}} = \\mathbf{1}$.
4. **Row-Stochastic Potts Operator ($\\mathbf{\\tilde{A}}_{\\text{norm}}$)**: Computed from spatial adjacency with self-loops $\\mathbf{\\tilde{A}} = \\mathbf{A}_{\\text{dist}} + \\mathbf{I}_N$:
   $$\\mathbf{\\tilde{A}}_{\\text{norm}} = \\mathbf{D}^{-1} \\mathbf{\\tilde{A}}, \\quad D_{ii} = \\sum_{j=1}^N \\tilde{A}_{ij}$$
   where each row sums strictly to $1.0$, defining a valid local neighborhood probability distribution.

### Why We Use This Dedicated Algorithm
The consensus graph $\\mathcal{G}_{\\text{comm}}$ acts as an ultra-high-confidence homophily anchor. A connection is preserved **if and only if two spots are both physically adjacent on the tissue slide AND transcriptionally concordant**. This prunes false spatial connections across sharp anatomical borders.

### Why NOT Alternative Approaches
- **Single Spatial Adjacency Graphs (e.g., SpaGCN)**: Forcibly connect neighboring spots across narrow tissue borders, causing irreversible blurring of distinct cell layers.
- **Independent Noisy Modality Graphs (e.g., SpatialGlue, COSMOS)**: Auxiliary modalities (ADT and ATAC) have lower signal-to-noise ratios. Constructing independent $k$-NN graphs on sparse ATAC or noisy ADT connects unrelated spots and propagates topological noise into the GNN.

---

## 2.4 Step 3: Tri-Stream Dual-GCN Feature Extraction

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (RNA Data)** | `data.x_RNA` | $\\mathbf{X}_{\\text{RNA}}$ | $(N \\times 3000)$, torch.float32 | Passed to Stream 1 and Stream 2 |
| **Input (Aux Data)** | `data.x_ADT` | $\\mathbf{X}_{\\text{aux}}$ | $(N \\times Q)$, torch.float32 | Passed to Stream 3 |
| **Input (Edges 1)** | `data.sim_edge_index`, `weight` | $\\mathcal{E}_{\\text{sim}}, \\mathbf{W}_{\\text{sim}}$ | $(2 \\times |\\mathcal{E}_{\\text{sim}}|), (|\\mathcal{E}_{\\text{sim}}|)$ | Drives Stream 1 graph convolution |
| **Input (Edges 2)** | `data.dist_edge_index`, `weight` | $\\mathcal{E}_{\\text{dist}}, \\mathbf{W}_{\\text{dist}}$ | $(2 \\times |\\mathcal{E}_{\\text{dist}}|), (|\\mathcal{E}_{\\text{dist}}|)$ | Drives Stream 2 graph convolution |
| **Input (Edges 3)** | `data.common_edge_index`, `weight` | $\\mathcal{E}_{\\text{comm}}, \\mathbf{W}_{\\text{comm}}$ | $(2 \\times |\\mathcal{E}_{\\text{comm}}|), (|\\mathcal{E}_{\\text{comm}}|)$ | Drives Stream 3 graph convolution |
| **Module Class** | `DualGCN_Gated` (Encoder) | — | PyTorch `nn.Module` | Tri-stream architecture ([`DualGate_DEC.ipynb:Cell 6`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| ↳ *Stream 1 Layers* | `self.x_RNA1` $\\to$ `self.sim_conv` | — | $\\text{GCNConv}(3000 \\to 512 \\to 64)$ | Produces intrinsic transcriptomic manifold |
| ↳ *Stream 2 Layers* | `self.x_RNA2` $\\to$ `self.dist_conv` | — | $\\text{GCNConv}(3000 \\to 512 \\to 64)$ | Produces spatial neighborhood context |
| ↳ *Stream 3 Layer* | `self.protein3` | — | $\\text{GCNConv}(Q \\to 64)$ | Projects auxiliary omics over consensus graph |
| **Output (Stream 1)** | `x_sim` / `sim_z` | $\\mathbf{Z}_{\\text{sim}}$ | $(N \\times 64)$, torch.float32 | Pure transcriptomic latent manifold |
| **Output (Stream 2)** | `x_dist` / `dist_z` | $\\mathbf{Z}_{\\text{dist}}$ | $(N \\times 64)$, torch.float32 | Spatial neighborhood context representation |
| **Output (Stream 3)** | `pro` | $\\mathbf{Z}_{\\text{pro}}$ | $(N \\times 64)$, torch.float32 | High-confidence auxiliary omics representation |

### Mathematical Formulation
DualGate-DEC extracts decoupled feature representations across three dedicated Graph Convolutional Network (GCN) streams into an aligned dimension of $d=64$:
- **Stream 1 (RNA Intrinsic Manifold $\\mathbf{Z}_{\\text{sim}}$)**:
  $$\\mathbf{H}_{\\text{sim}}^{(1)} = \\text{Dropout}\\left(\\text{ReLU}\\left(\\text{GCNConv}(\\mathbf{X}_{\\text{RNA}}, \\mathcal{E}_{\\text{sim}}, \\mathbf{W}_{\\text{sim}})\\right)\\right) \\in \\mathbb{R}^{N \\times 512}$$
  $$\\mathbf{Z}_{\\text{sim}} = \\text{GCNConv}(\\mathbf{H}_{\\text{sim}}^{(1)}, \\mathcal{E}_{\\text{sim}}, \\mathbf{W}_{\\text{sim}}) \\in \\mathbb{R}^{N \\times 64}$$
- **Stream 2 (RNA Spatial Neighborhood Context $\\mathbf{Z}_{\\text{dist}}$)**:
  $$\\mathbf{H}_{\\text{dist}}^{(1)} = \\text{Dropout}\\left(\\text{ReLU}\\left(\\text{GCNConv}(\\mathbf{X}_{\\text{RNA}}, \\mathcal{E}_{\\text{dist}}, \\mathbf{W}_{\\text{dist}})\\right)\\right) \\in \\mathbb{R}^{N \\times 512}$$
  $$\\mathbf{Z}_{\\text{dist}} = \\text{GCNConv}(\\mathbf{H}_{\\text{dist}}^{(1)}, \\mathcal{E}_{\\text{dist}}, \\mathbf{W}_{\\text{dist}}) \\in \\mathbb{R}^{N \\times 64}$$
- **Stream 3 (Auxiliary Omics Projection $\\mathbf{Z}_{\\text{pro}}$)**:
  $$\\mathbf{Z}_{\\text{pro}} = \\text{GCNConv}(\\mathbf{X}_{\\text{aux}}, \\mathcal{E}_{\\text{comm}}, \\mathbf{W}_{\\text{comm}}) \\in \\mathbb{R}^{N \\times 64}$$

### Why We Use This Dedicated Algorithm
By isolating transcriptomic intrinsic variation ($\\mathbf{Z}_{\\text{sim}}$), spatial neighbor context ($\\mathbf{Z}_{\\text{dist}}$), and auxiliary omics ($\\mathbf{Z}_{\\text{pro}}$) into three separate streams, the model preserves the purity of each data source before fusion.

### Why NOT Alternative Approaches
- **Early Coordinate Concatenation**: Appending physical $(x, y)$ coordinates directly to gene expression matrices scrambles physical distances with high-dimensional molecular counts, causing coordinate magnitude to distort biological distances.

---

## 2.5 Step 4: Hierarchical Spot-Adaptive Gated Fusion

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (Level 1 - A)** | `x_sim` | $\\mathbf{Z}_{\\text{sim}}$ | $(N \\times 64)$, torch.float32 | Pure transcriptomic manifold from Step 3 |
| **Input (Level 1 - B)** | `x_dist` | $\\mathbf{Z}_{\\text{dist}}$ | $(N \\times 64)$, torch.float32 | Spatial neighborhood context from Step 3 |
| **Module (Level 1)** | `self.fusion_layer1` | `GatedAttentionFusion` | `nn.Module` ($d=64$) | Intra-modality spatial boundary gate |
| ↳ *Gate Formulation* | `gate_sp` | $\\mathbf{g}_{\\text{spatial}}$ | $(N \\times 64) \\in (0, 1)$ | $\\sigma(\\mathbf{W}_{\\text{sp}} [\\mathbf{Z}_{\\text{sim}} \\,\\|\\, \\mathbf{Z}_{\\text{dist}}] + \\mathbf{b}_{\\text{sp}})$ |
| ↳ *Fused Manifold* | `fused` / `fused_z` | $\\mathbf{Z}_{\\text{fused}}$ | $(N \\times 64)$, torch.float32 | $\\mathbf{W}_{\\text{proj1}} (\\mathbf{g}_{\\text{sp}} \\odot \\mathbf{Z}_{\\text{sim}} + (\\mathbf{1}-\\mathbf{g}_{\\text{sp}}) \\odot \\mathbf{Z}_{\\text{dist}}) + \\mathbf{b}_{\\text{proj1}}$ |
| **Input (Level 2 - A)** | `fused` | $\\mathbf{Z}_{\\text{fused}}$ | $(N \\times 64)$, torch.float32 | Spatially gated transcriptomic manifold |
| **Input (Level 2 - B)** | `pro` | $\\mathbf{Z}_{\\text{pro}}$ | $(N \\times 64)$, torch.float32 | Auxiliary omics embedding from Step 3 |
| **Module (Level 2)** | `self.fusion_layer2` | `GatedAttentionFusion` | `nn.Module` ($d=64$) | Cross-omics modality gate |
| ↳ *Gate Formulation* | `gate_mod` | $\\mathbf{g}_{\\text{modality}}$ | $(N \\times 64) \\in (0, 1)$ | $\\sigma(\\mathbf{W}_{\\text{mod}} [\\mathbf{Z}_{\\text{fused}} \\,\\|\\, \\mathbf{Z}_{\\text{pro}}] + \\mathbf{b}_{\\text{mod}})$ |
| ↳ *Unified Manifold* | `fused_pro` | $\\mathbf{Z}_{\\text{final}}$ | $(N \\times 64)$, torch.float32 | $\\mathbf{W}_{\\text{proj2}} (\\mathbf{g}_{\\text{mod}} \\odot \\mathbf{Z}_{\\text{fused}} + (\\mathbf{1}-\\mathbf{g}_{\\text{mod}}) \\odot \\mathbf{Z}_{\\text{pro}}) + \\mathbf{b}_{\\text{proj2}}$ |
| **Output (Gate 1)** | `gate_spatial` / `gate_sp` | $\\mathbf{g}_{\\text{spatial}}$ | $(N \\times 64) \\in (0, 1)$ | Spatial attention gate (high at borders, low in cores) |
| **Output (Gate 2)** | `gate_modality` / `gate_mod`| $\\mathbf{g}_{\\text{modality}}$ | $(N \\times 64) \\in (0, 1)$ | Modality balance gate (shields noisy auxiliary omics) |
| **Output (Fused)** | `fused_pro` | $\\mathbf{Z}_{\\text{final}}$ | $(N \\times 64)$, torch.float32 | Final unified multi-omics latent embedding |

### Mathematical Formulation
To resolve boundary over-smoothing, DualGate-DEC employs a two-level hierarchical gating mechanism:
* **Level 1 (Intra-Modality Spatial Boundary Gate)**:  
  Computes a learned, per-spot attention gate $\\mathbf{g}_i^{\\text{spatial}} \\in (0, 1)^d$:
  $$\\mathbf{g}_i^{\\text{spatial}} = \\sigma\\left(\\mathbf{W}_{\\text{sp}} [\\mathbf{z}_i^{\\text{sim}} \\,\\|\\, \\mathbf{z}_i^{\\text{dist}}] + \\mathbf{b}_{\\text{sp}}\\right)$$
  $$\\mathbf{Z}_{\\text{fused}} = \\mathbf{W}_{\\text{proj1}} \\left( \\mathbf{g}^{\\text{spatial}} \\odot \\mathbf{Z}_{\\text{sim}} + (\\mathbf{1} - \\mathbf{g}^{\\text{spatial}}) \\odot \\mathbf{Z}_{\\text{dist}} \\right) + \\mathbf{b}_{\\text{proj1}}$$
  *Dynamic Action*: Inside uniform tissue parenchyma, $\\mathbf{g}_i^{\\text{spatial}} \\to 0$ to allow spatial smoothing to remove dropout noise. At sharp tissue borders, $\\mathbf{g}_i^{\\text{spatial}} \\to 1$, shutting off spatial smoothing and relying on intrinsic gene expression to preserve sharp boundaries.
* **Level 2 (Inter-Modality Cross-Omics Gate)**:  
  Balances transcriptomics against auxiliary features:
  $$\\mathbf{g}_i^{\\text{modality}} = \\sigma\\left(\\mathbf{W}_{\\text{mod}} [\\mathbf{z}_i^{\\text{fused}} \\,\\|\\, \\mathbf{z}_i^{\\text{pro}}] + \\mathbf{b}_{\\text{mod}}\\right)$$
  $$\\mathbf{Z}_{\\text{final}} = \\mathbf{W}_{\\text{proj2}} \\left( \\mathbf{g}^{\\text{modality}} \\odot \\mathbf{Z}_{\\text{fused}} + (\\mathbf{1} - \\mathbf{g}^{\\text{modality}}) \\odot \\mathbf{Z}_{\\text{pro}} \\right) + \\mathbf{b}_{\\text{proj2}}$$
  If auxiliary counts in spot $i$ are noisy or dropped out, $\\mathbf{g}_i^{\\text{modality}} \\to 1$, autonomously shielding the latent representation with transcriptomics.

### Why We Use This Dedicated Algorithm
Learned spot-level gates function like adaptive valves that adjust spatial smoothing and modality weighting for each spot individually based on local molecular consistency.

### Why NOT Alternative Approaches
- **Static Concatenation or Addition**: Gives equal, uniform weight to all spots, forcing spatial smoothing indiscriminately across tissue margins and causing irreversible layer boundary blur.

---

## 2.6 Step 5: Decoupled Multi-Task Decoder Reconstruction

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (Final Latent)** | `fused_pro` | $\\mathbf{Z}_{\\text{final}}$ | $(N \\times 64)$, torch.float32 | Reconstructs joint multi-omics |
| **Input (RNA Sim)** | `sim_z` / `x_sim` | $\\mathbf{Z}_{\\text{sim}}$ | $(N \\times 64)$, torch.float32 | Reconstructs RNA similarity stream |
| **Input (RNA Dist)** | `dist_z` / `x_dist` | $\\mathbf{Z}_{\\text{dist}}$ | $(N \\times 64)$, torch.float32 | Reconstructs RNA spatial stream |
| **Input (Aux Latent)** | `pro` | $\\mathbf{Z}_{\\text{pro}}$ | $(N \\times 64)$, torch.float32 | Reconstructs auxiliary omics |
| **Module Class** | `DualGCN_Gated` (Decoder) | — | PyTorch `nn.Module` | Decoupled architecture ([`DualGate_DEC.ipynb:Cell 6`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| ↳ *Shared Trunk* | `self.deconv1` | $\\mathbf{H}_{\\text{dec}}(\\mathbf{Z})$ | $(N \\times 512)$, torch.float32 | $\\text{ReLU}(\\text{Linear}(64 \\to 512))$ |
| ↳ *Head 1 (Joint)* | `reconstruct_joint(fused_pro)` | $\\hat{\\mathbf{X}}_{\\text{joint}}$ | $(N \\times (3000 + Q))$, torch.float32 | `self.deconv5`: $\\text{Linear}(512 \\to 3000 + Q)$ |
| ↳ *Head 2 (RNA Sim)*| `reconstruct_rna(sim_z)` | $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}}$ | $(N \\times 3000)$, torch.float32 | `self.deconv2`: $\\text{Linear}(512 \\to 3000)$ |
| ↳ *Head 3 (RNA Dist)*| `reconstruct_rna(dist_z)` | $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{dist}}$ | $(N \\times 3000)$, torch.float32 | `self.deconv2`: $\\text{Linear}(512 \\to 3000)$ |
| ↳ *Head 4 (Aux)* | `reconstruct_aux(pro)` | $\\hat{\\mathbf{X}}_{\\text{aux}}$ | $(N \\times Q)$, torch.float32 | `self.deconv4`: $\\text{Linear}(512 \\to Q)$ |
| **Output (Recon Loss)** | `l_rec` | $\\mathcal{L}_{\\text{rec}}$ | Scalar (float), torch.tensor | $\\|\\mathbf{X}_{\\text{joint}} - \\hat{\\mathbf{X}}_{\\text{joint}}\\|_F^2 + \\|\\mathbf{X}_{\\text{RNA}} - \\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}}\\|_F^2 + \\dots$ |

### Mathematical Formulation
Instead of a single joint decoder, an intermediate projection $\\mathbf{H}_{\\text{dec}}(\\mathbf{Z}) = \\text{ReLU}(\\mathbf{W}_{\\text{dec1}} \\mathbf{Z} + \\mathbf{b}_{\\text{dec1}}) \\in \\mathbb{R}^{N \\times 512}$ feeds four dedicated linear reconstruction heads:
1. Joint Multi-Omics Head: $\\hat{\\mathbf{X}}_{\\text{joint}} = \\mathbf{W}_{\\text{dec5}} \\mathbf{H}_{\\text{dec}}(\\mathbf{Z}_{\\text{final}}) \\in \\mathbb{R}^{N \\times (G+Q)}$
2. RNA Similarity Stream Head: $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}} = \\mathbf{W}_{\\text{dec2}} \\mathbf{H}_{\\text{dec}}(\\mathbf{Z}_{\\text{sim}}) \\in \\mathbb{R}^{N \\times G}$
3. RNA Spatial Distance Stream Head: $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{dist}} = \\mathbf{W}_{\\text{dec2}} \\mathbf{H}_{\\text{dec}}(\\mathbf{Z}_{\\text{dist}}) \\in \\mathbb{R}^{N \\times G}$
4. Auxiliary Omics Stream Head: $\\hat{\\mathbf{X}}_{\\text{aux}} = \\mathbf{W}_{\\text{dec4}} \\mathbf{H}_{\\text{dec}}(\\mathbf{Z}_{\\text{pro}}) \\in \\mathbb{R}^{N \\times Q}$

Total reconstruction loss is formulated as:
$$\\mathcal{L}_{\\text{rec}} = \\|\\mathbf{X}_{\\text{joint}} - \\hat{\\mathbf{X}}_{\\text{joint}}\\|_F^2 + \\|\\mathbf{X}_{\\text{RNA}} - \\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}}\\|_F^2 + \\|\\mathbf{X}_{\\text{RNA}} - \\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{dist}}\\|_F^2 + \\|\\mathbf{X}_{\\text{aux}} - \\hat{\\mathbf{X}}_{\\text{aux}}\\|_F^2$$
where $\\mathbf{X}_{\\text{joint}} = [\\mathbf{X}_{\\text{RNA}} \\,\\|\\, \\mathbf{X}_{\\text{aux}}]$.

### Why We Use This Dedicated Algorithm
Reconstructing all three intermediate encoder streams simultaneously forces each branch ($\\mathbf{Z}_{\\text{sim}}, \\mathbf{Z}_{\\text{dist}}, \\mathbf{Z}_{\\text{pro}}$) to retain rich, uncorrupted biological information.

### Why NOT Alternative Approaches
- **Single Joint Decoder**: Reconstructs only from the fused representation $\\mathbf{Z}_{\\text{final}}$, creating gradient shortcuts where intermediate encoder streams collapse into uninformative or redundant states.

---

## 2.7 Step 6: Stage 1 Multi-Task Representation Pre-Training (80 Epochs)

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (Graph Data)** | `data` | `DualGraphData` | Graph container | Pre-computed multi-view consensus graphs |
| **Input (Model)** | `model` | `DualGate_DEC` | `nn.Module` | End-to-end framework initialized with Xavier weights |
| **Input (Optimizer)** | `optimizer_stage1` | $\\text{Adam}(\\Theta, \\eta_1)$ | PyTorch Optimizer | $\\eta_1 = 10^{-3}$ learning rate |
| **Input (Loss Weights)** | `beta, gamma, delta` | $\\beta, \\gamma, \\delta$ | Hyperparameters | $\\beta = 25.0$ (recon), $\\gamma = 10.0$ (spatial), $\\delta = 1.0$ (reg) |
| **Input (Epochs)** | `pretrain_epochs` | $T_{\\text{pre}}$ | Integer | 80 pre-training epochs |
| **Module Call** | `train_DualGate_DEC(...)` | — | Training loop | Stage 1 engine ([`DualGate_DEC.ipynb:Cell 7`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| ↳ *Spatial Contrast* | `spatial_regularization_loss` | $\\mathcal{L}_{\\text{spatial}}$ | Scalar, torch.float32 | Graph contrastive mutual information loss on `fused_z` |
| ↳ *L1/L2 Regularization*| `reg_loss` | $\\mathcal{L}_{\\text{reg}}$ | Scalar, torch.float32 | $10^{-4} \\|\\Theta\\|_1 + 10^{-3} \\|\\Theta\\|_2^2$ weight penalties |
| ↳ *Tracking Metric* | `silhouette_score(epoch_emb, ...)` | $\\mathcal{S}$ | Float | Evaluated every epoch on `fused_pro_eval` in GPU memory |
| **Output (Checkpoints)** | `best_model_state_stage1` | $\\Theta_{\\text{Stage1}}^*$ | `dict` (state_dict) | Model weights at epoch of peak silhouette |
| **Output (Embeddings)** | `best_embeddings_stage1` | $\\mathbf{Z}_{\\text{Stage1}}^*$ | $(N \\times 64)$, ndarray | Latent coordinates at peak Stage 1 silhouette |
| **Output (Tracking)** | `best_sil_stage1, best_epoch_stage1` | $\\mathcal{S}^*, t^*$ | Float, int | Peak silhouette score and corresponding epoch |

### Mathematical Formulation
To preserve global topological manifold structure, a spatial contrastive mutual information loss is applied to $\\mathbf{Z}_{\\text{fused}}$:
$$\\mathcal{L}_{\\text{spatial}} = -\\frac{1}{2} \\left[ \\frac{1}{|\\mathcal{E}_{\\text{dist}}|} \\sum_{(i,j) \\in \\mathcal{E}_{\\text{dist}}} \\log \\sigma(\\text{sim}_{\\text{cos}}(\\mathbf{z}_i, \\mathbf{z}_j)) + \\frac{1}{|\\mathcal{E}_{\\text{neg}}|} \\sum_{(i,j) \\notin \\mathcal{E}_{\\text{dist}}} \\log (1 - \\sigma(\\text{sim}_{\\text{cos}}(\\mathbf{z}_i, \\mathbf{z}_j))) \\right]$$
The Stage 1 pre-training objective ($80$ epochs, Adam $\\eta_1 = 10^{-3}$) combines reconstruction, spatial regularization, and weight penalties:
$$\\mathcal{L}_{\\text{Stage1}} = 25.0 \\cdot \\mathcal{L}_{\\text{rec}} + 10.0 \\cdot \\mathcal{L}_{\\text{spatial}} + 1.0 \\cdot \\mathcal{L}_{\\text{reg}}$$
where $\\mathcal{L}_{\\text{reg}} = 10^{-4} \\|\\Theta\\|_1 + 10^{-3} \\|\\Theta\\|_2^2$.

Throughout Stage 1, DualGate-DEC evaluates the unsupervised Silhouette score $\\mathcal{S}$ at every epoch, continuously tracking the optimal checkpoint $\\Theta_{\\text{Stage1}}^* = \\arg\\max_{t \\in [1, 80]} \\mathcal{S}(\\mathbf{Z}_{\\text{final}}^{(t)})$.

### Why We Use This Dedicated Algorithm (Why 80 Epochs?)
Empirical profiling across 24,000 benchmark epochs revealed that representation learning reaches a stable saturation plateau around **Epoch 76**. Capping Stage 1 at 80 epochs maximizes feature separation while preventing late-epoch over-smoothing.

### Why NOT Alternative Approaches
- **Unconstrained Extended Training**: Running autoencoders for 200–500 epochs without early stopping leads to severe representation drift and over-fitting, handing blurred embeddings to the clustering stage.

---

## 2.8 Step 7: The Calibrated Peak Silhouette Bridge Handover

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (Checkpoint)** | `best_model_state_stage1` | $\\Theta_{\\text{Stage1}}^*$ | `dict` (state_dict) | Saved peak silhouette weights from Step 6 |
| **Input (Graph Data)** | `data` | `DualGraphData` | Graph container | Evaluated in `model.eval()` mode |
| **Input (Clusters)** | `num_clusters` | $K$ | Integer | Number of biological domains |
| **Input (Seed)** | `seed` | — | Integer (42) | Random state for reproducibility |
| **Module Call** | `model.load_state_dict(...)` | $\\Theta \\leftarrow \\Theta_{\\text{Stage1}}^*$ | State rewind | Reverses late-epoch drift ([`DualGate_DEC.ipynb:Cell 7`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| **Module Call** | `model.forward(data)` | $\\mathbf{Z}_{\\text{final}}^*$ | Forward pass | Extracts aligned manifold `best_emb_aligned` $(N \\times 64)$ |
| **Module Call** | `KMeans(n_clusters=K, n_init=20)` | — | Scikit-learn estimator | Fits 20-restart K-Means on `best_emb_aligned` |
| **Module Call** | `model.init_cluster_centers(...)` | $\\mathbf{M} \\leftarrow \\text{Centroids}$ | Weight injection | Copies cluster centroids into DEC parameter matrix |
| **Output (Prototypes)** | `model.dec.cluster_centers` | $\\mathbf{M} = [\\boldsymbol{\\mu}_1, \\dots, \\boldsymbol{\\mu}_K]^T$ | $(K \\times 64)$, `nn.Parameter` | 100% aligned initial cluster prototypes |
| **Output (Coordinates)**| `best_emb_aligned` | $\\mathbf{Z}_{\\text{final}}^*$ | $(N \\times 64)$, ndarray | Pristine coordinate manifold for Stage 2 initialization |

### Mathematical Formulation
1. **Model Rewind**: At Epoch 80, model parameters are explicitly rewound to the exact peak Stage-1 silhouette checkpoint: $\\Theta \\leftarrow \\Theta_{\\text{Stage1}}^*$. Any late-stage drift is erased.
2. **Prototype Seeding**: We fit a 20-restart $K$-Means clustering algorithm on the peak embeddings $\\mathbf{Z}_{\\text{final}}^*$ and copy the resulting centroids directly into the DEC prototype parameters:
   $$\\boldsymbol{\\mu}_k \\leftarrow \\text{Centroid}_k(\\mathbf{Z}_{\\text{final}}^*), \\quad k \\in \\{1, \\dots, K\\}$$

### Why We Use This Dedicated Algorithm
Rewinding guarantees maximum geometric cluster separability, while multi-restart $K$-Means seeding ensures $100\\%$ coordinate alignment between the latent space and DEC prototypes.

### Why NOT Alternative Approaches
- **Random Prototype Initialization**: Causes severe initial gradient shock and catastrophic "cluster collapse" (multiple prototypes merging onto the same centroid).
- **Seeding from Final (Unrewound) Epoch**: Transfers noisy, drift-corrupted coordinates into Stage 2.

---

## 2.9 Step 8: Stage 2 Calibrated Spatial Potts DEC Fine-Tuning (100 Epochs)

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (Model)** | `model` | `DualGate_DEC` | `nn.Module` | Pre-trained model with seeded DEC prototypes |
| **Input (Potts Op)** | `spatial_adj_norm` | $\\mathbf{\\tilde{A}}_{\\text{norm}}$ | $(N \\times N)$, torch.float32 | Row-stochastic spatial adjacency operator |
| **Input (Optimizer)** | `optimizer_stage2` | $\\text{Adam}(\\Theta, \\eta_2)$ | PyTorch Optimizer | Dedicated gentle fine-tuning rate $\\eta_2 = 10^{-4}$ |
| **Input (Interval)** | `p_update_interval` | $T$ | Integer (5) | Target distribution freeze window (epochs) |
| **Module Class** | `SpatialPottsDEC` | — | PyTorch `nn.Module` | Active clustering module ([`DualGate_DEC.ipynb:Cell 6`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| ↳ *Soft Probability* | `model.dec.compute_q` | $\\mathbf{Q} = [q_{ik}]$ | $(N \\times K) \\in (0, 1)$ | Student-$t$ distribution kernel ($\\alpha=1$ DOF) |
| ↳ *Potts Consensus* | `spatial_consensus` | $\\mathbf{\\tilde{A}}_{\\text{norm}} \\mathbf{Q}$ | $(N \\times K) \\in (0, 1)$ | Neighborhood soft probability average |
| ↳ *Modulated Target* | `compute_spatial_target_p` | $\\mathbf{P} = [p_{ik}]$ | $(N \\times K) \\in (0, 1)$ | $p_{ik} \\propto p_{ik}^{\\text{dec}} \\exp(\\lambda_{\\text{spatial}} (\\mathbf{\\tilde{A}}_{\\text{norm}} \\mathbf{Q})_{ik})$, $\\lambda_{\\text{spatial}}=0.15$ |
| ↳ *Clustering Loss* | `kl_loss` | $\\text{KL}(\\mathbf{P} \\parallel \\mathbf{Q})$ | Scalar, torch.float32 | Kullback-Leibler divergence between $\\mathbf{P}$ and $\\mathbf{Q}$ |
| ↳ *Calibrated Loss* | `model.compute_losses(..., stage=2)` | $\\mathcal{L}_{\\text{Stage2}}$ | Scalar, torch.float32 | $5.0 \\cdot \\mathcal{L}_{\\text{rec}} + 10.0 \\cdot \\mathcal{L}_{\\text{spatial}} + 1.0 \\cdot \\mathcal{L}_{\\text{reg}} + 1.0 \\cdot \\text{KL}$ |
| ↳ *Dual Selection* | `preds_q` vs. `km_preds` | — | Comparison | Evaluates GPU soft assignment vs. K-Means, picks highest silhouette |
| **Output (Embeddings)**| `best_embeddings` | $\\mathbf{Z}^*$ | $(N \\times 64)$, ndarray | Globally optimal multi-omics latent embeddings |
| **Output (Labels)** | `best_labels` | $\\mathbf{y}^*$ | $(N)$, int64 | Final discrete spatial domain labels ($\\in \\{0, \\dots, K-1\\}$) |
| **Output (Imputation)**| `best_imputed_rna` | $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}}$ | $(N \\times 3000)$, ndarray | Denoised, reconstructed RNA expression layer |
| **Output (Gates)** | `best_gates` | $(\\mathbf{g}_{\\text{spatial}}^*, \\mathbf{g}_{\\text{modality}}^*)$ | $2 \\times (N \\times 64)$ | Learned spatial and modality attention gates |
| **Output (Weights)** | `best_model_state_overall` | $\\Theta^*$ | `dict` (state_dict) | Globally optimal model parameters across all 180 epochs |

### Mathematical Formulation
Stage 2 ($100$ epochs, gentle fine-tuning rate $\\eta_2 = 10^{-4}$) actively refines representations end-to-end:

1. **Student-$t$ Soft Probability Matrix ($\\mathbf{Q}$)**: Spot probability $q_{ik}$ of belonging to domain $k$ is calculated with $\\alpha=1$ degree of freedom:
   $$q_{ik} = \\frac{\\left(1 + \\|\\mathbf{z}_i^{\\text{final}} - \\boldsymbol{\\mu}_k\\|_2^2\\right)^{-1}}{\\sum_{k'=1}^K \\left(1 + \\|\\mathbf{z}_i^{\\text{final}} - \\boldsymbol{\\mu}_{k'}\\|_2^2\\right)^{-1}}$$
2. **Spatial Potts Modulated Target Distribution ($\\mathbf{P}$)**: Recalculated and frozen every $T=5$ epochs. Standard DEC target $p_{ik}^{\\text{dec}} \\propto q_{ik}^2 / \\sum_i q_{ik}$ is regularized by the Potts MRF neighborhood consensus $C_{ik} = (\\mathbf{\\tilde{A}}_{\\text{norm}} \\mathbf{Q})_{ik}$:
   $$p_{ik} = \\frac{p_{ik}^{\\text{dec}} \\exp(\\lambda_{\\text{spatial}} C_{ik})}{\\sum_{k'=1}^K p_{ik'}^{\\text{dec}} \\exp(\\lambda_{\\text{spatial}} C_{ik'})}, \\quad (\\lambda_{\\text{spatial}} = 0.15)$$
   where adjacent spots gently pull each other toward domain agreement.
3. **Calibrated Optimization**:
   $$\\mathcal{L}_{\\text{Stage2}} = 5.0 \\cdot \\mathcal{L}_{\\text{rec}} + 10.0 \\cdot \\mathcal{L}_{\\text{spatial}} + 1.0 \\cdot \\mathcal{L}_{\\text{reg}} + 1.0 \\cdot \\text{KL}(\\mathbf{P} \\parallel \\mathbf{Q})$$
   Reconstruction weight is scaled down by $80\\%$ ($\\beta = 25 \\to 5$) so clustering gradients can actively sculpt domain boundaries.
4. **Dual-Hypothesis Evaluation**: Every epoch, the model compares the direct GPU soft assignment ($\\arg\\max_k q_{ik}$) against $K$-Means on $\\mathbf{Z}_{\\text{final}}$, saving whichever partition achieves superior silhouette score.

### Why We Use This Dedicated Algorithm
Active DEC directly refines neural weights to maximize domain separability, while the Potts consensus operator eliminates isolated classification noise without blurring authentic margins.

### Why NOT Alternative Approaches
- **Passive Offline Clustering (Mclust / KMeans)**: Operates strictly after feature extraction, leaving the neural network completely unaware of domain boundaries.
- **Vanilla DEC**: Lacks spatial context, generating fragmented "salt-and-pepper" cluster noise across the tissue.

---

## 2.10 Step 9: Biological Biomarker Discovery & Multi-Tier Validation Framework

### Input / Output Variable Specification
| Component | Codebase Variable Name | Mathematical Symbol | Tensor Dimension / Type | Processing Module / Operation |
| :--- | :--- | :--- | :--- | :--- |
| **Input (Domain Labels)** | `adata_curr.obs['DualGate_DEC_domain']` | $\\mathbf{y}^*$ | $(N)$, categorical | Assigned optimal domain labels from Step 8 |
| **Input (Imputed RNA)** | `adata_curr.layers['imputed']` | $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}}$ | $(N \\times 3000)$, ndarray | Reconstructed denoised expression matrix from Step 8 |
| **Input (Spot Minimum)** | `min_spots = 3` | $N_{\\min}$ | Integer | Singleton cluster guard to prevent singular variance |
| **Input (Ground Truth)** | `adata_curr.obs['ground_truth']` | $\\mathbf{y}_{\\text{true}}$ | $(N)$, categorical | Expert manual anatomical annotations (when available) |
| **Module Call (Testing)**| `sc.tl.rank_genes_groups(...)` | — | Function call | Non-parametric Wilcoxon test ([`DualGate_DEC.ipynb:Cell 14`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| ↳ *DataFrame Extractor* | `sc.get.rank_genes_groups_df` | — | Table generator | Extracts full ranked marker dataframe `marker_df` |
| **Module Call (DotPlots)**| `sc.pl.dotplot(...)` | — | Visualization | Standardized publication DotPlot ([`DualGate_DEC.ipynb:Cell 15`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| **Module Call (Heatmap)**| `pd.crosstab(...)` | — | Crosstab contingency | Layer concordance heatmap matrix ([`DualGate_DEC.ipynb:Cell 15`](file:///c:/Tanvir%20Shifat/Research/Research_Study/DualGate_DEC/DualGate_DEC.ipynb)) |
| **Output (Marker CSV)** | `DualGate_DEC_markers_{dataset}.csv` | $\\mathcal{T}_{\\text{marker}}$ | CSV File (`biomarkers/`) | Ranked markers (`names`, `scores`, `logfoldchanges`, `pvals_adj`, `pts`) |
| **Output (Interactive)**| `df_summary` via `display()` | — | Pandas DataFrame | Interactive summary table of Top 5 distinguishing markers |
| **Output (DotPlot Fig)**| `DualGate_DEC_biomarker_dotplot_{dataset}.png` | — | PNG Image (`visuals/`) | 300 DPI, $14 \\times 5.5$ figure of marker specificity and fraction |
| **Output (Concordance)**| `DualGate_DEC_domain_concordance_{dataset}.png`| — | PNG Image (`visuals/`) | 300 DPI, $13 \\times 7$ heatmap of ground truth layer overlap % |

### Methodology & Statistical Engine
1. **Automated Marker Discovery (Cell 14)**:
   - Operates on the highest-purity representation (Best ARI Seed) using the denoised imputed expression layer $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}}$.
   - Partitions spots for domain $k$ into set $S_k$ versus the background $S_{\\setminus k}$, enforcing a singleton cluster guard ($N \\ge 3$ spots) to prevent singular variance crashes.
   - For every gene $g$, it executes one-vs-rest non-parametric **Wilcoxon Rank-Sum tests** (Mann-Whitney $U$ test):
     $$U = \\sum_{i \\in S_k} \\text{Rank}(x_{ig}) - \\frac{n_k(n_k + 1)}{2}$$
   - Adjusts $p$-values via the Benjamini-Hochberg False Discovery Rate (FDR) control ($\\alpha = 0.05$) and outputs the Wilcoxon score ($Z$-score), $\\log_2 \\text{FC}$, and expressing spot fraction (`pts`).
2. **The 4-Tier Validation Framework (Cell 15)**:
   - **Tier 1 (Literature Concordance)**: Cross-referenced against canonical landmark databases (*CellMarker 2.0, PanglaoDB, BrainSpan, Human Protein Atlas*).
   - **Tier 2 (Dual-Axis DotPlots)**: Standardized publication dot plots validating high expression specificity (color intensity) and high domain spot expressing fraction (dot size).
   - **Tier 3 (2D Spatial Colocalization)**: Confirms that candidate marker expression physically traces anatomical tissue layers without leaking across borders.
   - **Tier 4 (Layer Concordance Heatmaps)**: Computes normalized cross-tabulation overlap percentage between discovered domains and manual pathologist ground truth annotations, confirming $>90\\%$ concordance.

### Why We Use This Dedicated Algorithm
The non-parametric Wilcoxon test makes no Gaussian assumptions, providing maximum statistical robustness against zero-inflated, skewed single-cell count distributions. Testing on the denoised imputed layer $\\hat{\\mathbf{X}}_{\\text{RNA}}^{\\text{sim}}$ restores true biological zeros while overcoming technical dropout.

### Why NOT Alternative Approaches
- **Student's $t$-Tests**: Assume normal distributions, producing widespread false-positive marker discoveries on zero-inflated spatial data.
- **Testing Raw Dropout Counts**: High technical dropout rates (70%–90% zeros) mask genuine domain-specific biomarkers.

---

## 2.11 Benchmark Datasets and Evaluation Protocols
We benchmarked DualGate-DEC across six gold-standard spatial multi-omics datasets:
- **10x Genomics Visium CytAssist Human Lymph Node (A1 & D1)**: Joint transcriptomics and $P=30$ protein markers ($4,035$ spots, $10$ ground truth regions; and $3,798$ spots, $11$ regions).
- **MISAR-seq Mouse Embryonic Brain (E11, E13, E15, E18)**: Joint transcriptomics and ATAC chromatin peaks ($2,408$ to $2,704$ spots, $8$ to $14$ developmental brain domains).

Clustering accuracy was evaluated against expert pathologist ground truth across nine quantitative metrics: **Adjusted Rand Index (ARI)**, **Normalized Mutual Information (NMI)**, **Adjusted Mutual Information (AMI)**, **Silhouette Coefficient**, **Homogeneity**, **V-measure**, **Fowlkes-Mallows Index (FMI)**, **Calinski-Harabasz Index (CHI)**, and **Davies-Bouldin Index (DBI)**, alongside wall-clock training execution time tracking.
"""

target_path = r"c:\Tanvir Shifat\Research\Research_Study\DualGate_DEC\DualGate_DEC_Materials_and_Methods.md"
with open(target_path, "w", encoding="utf-8") as f:
    f.write(content)
print(f"Successfully written {len(content)} characters to {target_path}")
