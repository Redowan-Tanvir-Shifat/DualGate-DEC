# DualGate-DEC: Dual-Graph Gated Representation with Calibrated Potts-Regularized Deep Embedded Clustering for Spatial Multi-Omics

**Tanvir Shifat$^{1,\dagger}$, [Co-Author Name]$^{2,\dagger}$, [Corresponding Author Name]$^{1,*}$**

$^{1}$Department of Computer Science / Biomedical Engineering, [Institution Name], [City, Postal Code], [Country]  
$^{2}$Department of Bioinformatics / Computational Biology, [Institution Name], [City, Postal Code], [Country]  
$^{\dagger}$These authors contributed equally to this work.  
$^*$To whom correspondence should be addressed. E-mail: `[author@institution.edu]`  
*Associate Editor: [Name]*

---

## 1 Introduction

Spatially resolved multi-omics technologies have emerged as a transformative frontier in modern molecular biology, enabling the concurrent profiling of transcriptomes alongside complementary molecular layers—such as antibody-derived tag (ADT) cell-surface proteomics and assay for transposase-accessible chromatin (ATAC) epigenomics—directly *in situ* within intact histological architectures (Hao *et al.*, 2025; Zhang *et al.*, 2023). By preserving the native two-dimensional Cartesian coordinates of cellular microenvironments, spatial multi-omics bridges the gap between single-cell molecular heterogeneity and macroscopic anatomical organization (Zhang *et al.*, 2024). This multi-layered perspective provides an unprecedented lens into tissue morphogenesis, the dissection of tumor-stroma immune interfaces, the mapping of developmental lineages, and the characterization of niche-specific cellular communication (Hunter *et al.*, 2021).

A fundamental computational objective in spatial biology is **spatial domain identification**: segmenting heterogeneous tissue sections into discrete, biologically cohesive anatomical regions based on joint spatial and multi-molecular evidence (Hu *et al.*, 2021). Accurately resolving these domains is critical for downstream biological discoveries, including the identification of spatially variable genes, candidate cis-regulatory interactions, and niche-specific disease biomarkers. In recent years, Graph Neural Networks (GNNs) have established themselves as the premier computational paradigm for spatial representation learning (Wang *et al.*, 2023). By constructing spatial graphs that link physically adjacent spots, pioneering single-omics methods—such as SpaGCN (Hu *et al.*, 2021), STAGATE (Dong and Zhang, 2022), SEDR (Fu *et al.*, 2021), and GraphST (Long *et al.*, 2023)—leverage neighborhood message passing to smooth technical measurement dropouts and project spots into low-dimensional latent manifolds that preserve tissue continuity.

Building upon these foundations, recent computational efforts have extended graph-based representation learning to spatial multi-omics integration. Notable architectures, such as SpatialGlue (Long *et al.*, 2024), SMART (Du *et al.*, 2026), and SpaFusion (Chen *et al.*, 2025), employ graph neural networks and attention mechanisms to combine disparate omic signals into unified representations. Despite these conceptual advances, existing spatial multi-omics architectures encounter three fundamental, intertwined computational bottlenecks:

First, constructing independent $k$-nearest-neighbor ($k$NN) graphs separately for each omic modality introduces severe **topological discordance and spurious edge propagation**. Auxiliary modalities differ fundamentally from transcriptomics in measurement physics, dynamic range, and noise distributions. Single-cell chromatin accessibility profiles are ultra-sparse and near-binary (>95% zero entries), while surface antibody tags are frequently distorted by non-specific background binding and uneven staining intensity. When $k$NN graphs are generated independently from these noisy auxiliary layers, technical noise becomes permanently embedded in the neighborhood graph topology itself. Propagating features over these discordant topologies introduces spurious cross-cluster edges, corrupts cross-modal message passing, and degrades the spatial coherence of the learned manifold (Wang *et al.*, 2026).

Second, current frameworks face an unresolved **boundary over-smoothing versus denoising dilemma**. Standard spatial graph convolutions enforce feature aggregation across physical neighborhoods. While this smoothing is indispensable for eliminating single-cell dropout in uniform tissue parenchyma, it creates a severe failure mode at anatomical margins: indiscriminate spatial message passing forcibly averages expression across distinct cell types, blurring sharp biological transitions (such as adjacent cerebral cortex layers or tumor-stroma boundaries). Existing frameworks—including those utilizing static linear fusion (ARISE) or uniform stacking (SMART)—apply fixed, slide-wide fusion parameters that lack the capacity to dynamically shut off spatial smoothing when crossing sharp tissue boundaries.

Third, current spatial multi-omics pipelines operate almost universally under a **detached, passive clustering paradigm**. Models typically train autoencoders or contrastive networks to produce static latent embeddings, after which independent post-hoc algorithms (such as $K$-Means, Leiden, or Mclust) are executed. Under this detached strategy, clustering assignments provide zero gradient feedback to refine the representation, leaving ambiguous boundary spots poorly resolved. Conversely, methods that attempt active end-to-end clustering via Deep Embedding Clustering (DEC) frequently suffer from severe optimization instability, prototype drift, and "salt-and-pepper" noise due to the lack of spatial neighborhood consensus constraints.

To resolve these interrelated challenges, we introduce **DualGate-DEC**, an end-to-end computational framework integrating dual-graph gated representation learning with calibrated spatial Potts deep embedding clustering for spatial multi-omics. DualGate-DEC is designed around four core architectural principles:
1. **Consensus Homophily Graph Topology:** Rather than constructing noisy independent graphs for auxiliary omics, DualGate-DEC establishes a high-confidence consensus scaffold ($\mathcal{G}_{\text{comm}} = \mathcal{G}_{\text{sim}} \cap \mathcal{G}_{\text{dist}}$) by taking the strict topological intersection of an RNA feature-similarity graph and a physical spatial-proximity graph. Auxiliary measurements are projected strictly across this shared scaffold, guaranteeing that cross-modal message passing is restricted to edges supported by both transcriptional similarity and physical adjacency.
2. **Hierarchical Spot-Adaptive Gated Fusion:** To eliminate boundary over-smoothing, DualGate-DEC implements a two-level gating module that functions as a dynamic biological valve: an intra-modality spatial gate ($g_{\text{sp}}$) autonomously suppresses spatial averaging at tissue margins while aggregating spatial context in uniform parenchyma, and an inter-modality cross-omics gate ($g_{\text{mod}}$) dynamically shields the latent space against local auxiliary dropout.
3. **Decoupled Multi-Task Decoders:** A shared intermediate trunk branches into four independent linear reconstruction heads, preventing intermediate representation streams from collapsing into degenerate states.
4. **Calibrated Spatial Potts DEC with Peak Silhouette Bridge Handover:** DualGate-DEC bridges Stage 1 pre-training and Stage 2 active clustering through a mathematically synchronized handover protocol: the network rewinds parameters to the historical peak Silhouette checkpoint and initializes cluster prototypes via multi-restart $K$-Means, completely eliminating initial gradient shock. In Stage 2, soft domain assignments are regularized by a spatial Potts Markov Random Field (MRF) consensus operator, actively sharpening domain margins while suppressing salt-and-pepper artifacts.

Across six gold-standard benchmark datasets spanning both spatial proteomics (10x Visium CytAssist Human Lymph Node) and spatial epigenomics (MISAR-seq Mouse Embryonic Brain), DualGate-DEC consistently outperforms state-of-the-art baselines in clustering accuracy, structural boundary crispness, and multi-seed stability. Furthermore, DualGate-DEC directly outputs denoised expression layers, spatial attention maps, and statistically validated domain-specific biomarkers, providing an accurate, robust, and interpretable framework for spatial multi-omics integration.

---

## 2 Materials and methods

### 2.1 Overview of DualGate-DEC

Let $N$ denote the total number of tissue spots profiled *in situ* across two-dimensional physical Cartesian coordinates $\mathbf{S} = [\mathbf{s}_1, \dots, \mathbf{s}_N]^T \in \mathbb{R}^{N \times 2}$, where $\mathbf{s}_i = (x_i, y_i)$ indicates the physical location of spot $i$. For each spot, two distinct molecular modalities are simultaneously acquired: a raw spatial transcriptomic count matrix $\mathbf{X}_{\text{raw}} \in \mathbb{R}^{N \times G_{\text{raw}}}$ across $G_{\text{raw}}$ genes, and an auxiliary omic count matrix $\mathbf{Y}_{\text{aux}} \in \mathbb{R}^{N \times M_{\text{raw}}}$ representing either $P$ surface antibody proteins (in CITE-seq ADT assays) or $B$ chromatin accessibility peaks (in MISAR-seq ATAC assays). The overarching objective of DualGate-DEC is to project these heterogeneous molecular and spatial inputs into a unified, cluster-aligned latent manifold $\mathbf{Z} \in \mathbb{R}^{N \times 64}$, assigning each spot to an anatomical tissue domain $y_i \in \{1, \dots, K\}$ while preserving sharp biological transitions.

The complete architectural pipeline of DualGate-DEC is schematically illustrated in **Figure 1**:

```
                      ┌────────────────────────────────────────────────────────┐
                      │              INPUT SPATIAL MULTI-OMICS DATA            │
                      │  • Transcriptomics: Raw RNA matrix (N spots × G genes) │
                      │  • Auxiliary Omics: CITE-seq ADT (Proteomics) or       │
                      │                     MISAR-seq ATAC (Epigenomics)       │
                      │  • Spatial Coordinates: Physical (x, y) spot positions │
                      └──────────────────────────┬─────────────────────────────┘
                                                 │
                                                 ▼
                      ┌──────────────────────────────────────────────────────────┐
                      │  STEP 1: ASSAY-AWARE UNIVERSAL PREPROCESSING             │
                      │  • X_RNA: Top 3,000 HVGs, Library Normalization, log1p   │
                      │  • X_ADT: Zero-Safe Centered Log-Ratio (CLR) per spot    │
                      │  • X_ATAC: TF-IDF → L1 Cell-Norm → log1p → PCA (50 PCs)  │
                      └──────────────────────────┬───────────────────────────────┘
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
                      ┌────────────────────────────────────────────────────────────────────────┐
                      │  STEP 3: DUAL-GCN ENCODER FEATURE EXTRACTION                           │
                      │  • Stream 1: x_RNA, G_sim  ─► GCN(3000→512) ─► GCN(512→64) ─► Z_sim    │
                      │  • Stream 2: x_RNA, G_dist  ─► GCN(3000→512) ─► GCN(512→64) ─► Z_dist  │
                      │  • Stream 3: x_aux, G_comm  ─► GCN(Q→64) via G_comm         ─► Z_pro   │
                      └──────────────────────────┬─────────────────────────────────────────────┘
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
                      │  • Objective: L = 25*L_rec + 10*L_spatial + 1.0*L_reg  │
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
```

**Figure 1. Detailed schematic workflow of the DualGate-DEC framework.** The model proceeds through nine modular steps, spanning assay-aware preprocessing, multi-view consensus graph construction, tri-stream graph encoding, hierarchical spot-adaptive gated fusion, decoupled multi-task decoding, Stage 1 representation pre-training, the Peak Silhouette Bridge Handover, Stage 2 calibrated spatial Potts DEC fine-tuning, and downstream biological biomarker interpretation.

---

### 2.2 Assay-aware universal preprocessing

Spatial multi-omics protocols rely on distinct physical and biochemical measurement modalities whose statistical distributions, dynamic ranges, and noise structures vary fundamentally. Transcriptomic counts follow a negative binomial sampling model characterized by technical dropouts; antibody-derived tag (ADT) measurements suffer from non-specific antibody background binding and staining fluctuations; and chromatin accessibility (ATAC) profiles are ultra-sparse (>95% zeros) and near-binary. Applying a naive, uniform normalization pipeline across all modalities distorts biological relationships—for example, standard library-size scaling is mathematically invalid for antibody capture, while simple logarithmic scaling fails on sparse chromatin peaks. To ensure biological fidelity across disparate measurement physics, preprocessing must be tailored to the specific statistical characteristics of each sequencing assay.

To address these assay-specific challenges, DualGate-DEC implements a modular preprocessing engine that transforms raw molecular matrices into normalized, continuous feature representations:

For spatial transcriptomics ($\mathbf{X}_{\text{raw}}$), genes detected in fewer than 10 spots are first filtered to remove extreme technical dropouts. To enrich for transcriptionally dynamic biological markers while excluding uninformative housekeeping genes, we select the top $G = 3,000$ highly variable genes (HVGs) using the Seurat v3 dispersion formulation. Spot library sizes are then normalized to a constant target depth of $10,000$ counts:
$$\tilde{x}_{ig} = \frac{x_{ig}}{\sum_{g'=1}^G x_{ig'}} \times 10^4$$
followed by a natural logarithmic transformation $\log(1 + \tilde{x}_{ig})$ and standardization across spots to zero mean and unit variance, yielding the normalized transcriptomic matrix $\mathbf{X}_{\text{RNA}} \in \mathbb{R}^{N \times 3000}$.

For auxiliary surface proteomics (10x Visium CytAssist ADT), non-specific background binding creates an artificial baseline floor in protein counts. To eliminate this non-specific background while preserving relative antibody enrichment within each spot, we apply the zero-safe Centered Log-Ratio (CLR) transformation across the $P$ measured antibodies for each spot $i$:
$$\text{CLR}(y_{ip}) = \log \left( \frac{y_{ip} + 1}{\left( \prod_{p'=1}^P (y_{ip'} + 1) \right)^{1/P}} \right)$$
followed by per-protein standardization across spots, producing $\mathbf{X}_{\text{aux}} \in \mathbb{R}^{N \times P}$ ($P=30$). Unlike global library-size scaling, CLR computes relative enrichment over the geometric mean protein abundance within the individual spot, providing robust immunity against spot-to-spot variations in staining efficiency.

For auxiliary epigenomics (MISAR-seq ATAC), chromatin accessibility matrices exhibit extreme sparsity (>95% zero entries) and near-binary count distributions, representing local chromatin openness. To handle this structure, we apply Term Frequency-Inverse Document Frequency (TF-IDF) transformation:
$$\text{TF-IDF}(y_{ib}) = \frac{y_{ib}}{\sum_{b'=1}^B y_{ib'}} \times \log \left( 1 + \frac{N}{\sum_{i'=1}^N \mathbb{I}(y_{i'b} > 0)} \right)$$
where $\mathbb{I}(\cdot)$ is the indicator function. TF-IDF down-weights ubiquitously accessible non-specific peaks while amplifying cell-type-specific regulatory elements. The transformed peak matrix is cell-normalized ($10^4$), log-transformed via $\log(1 + x)$, and projected via Truncated Principal Component Analysis (PCA) to retain the top $Q = 50$ principal components, producing $\mathbf{X}_{\text{aux}} \in \mathbb{R}^{N \times 50}$. This projection eliminates high-frequency measurement noise while condensing high-dimensional chromatin states into a continuous manifold.

---

### 2.3 Multi-view consensus graph construction and row-stochastic Potts operator

Spatial domain identification requires reconciling physical tissue continuity with molecular transcriptional identity. Traditional spatial clustering algorithms construct a single spatial adjacency graph based solely on physical Euclidean distance. However, enforcing graph message passing across a purely spatial graph forces spots spanning sharp histological boundaries (such as adjacent cortical layers or tumor-stroma margins) to aggregate features, leading to boundary over-smoothing. Conversely, constructing independent $k$-nearest neighbor ($k$NN) graphs on noisy auxiliary modalities (such as ATAC or ADT) propagates spurious topological noise into message passing, destroying spatial coherence.

To overcome these conflicting topological demands, DualGate-DEC decouples graph construction into three complementary views and formulates a high-confidence consensus scaffold:

The transcriptomic feature similarity graph $\mathcal{G}_{\text{sim}} = (\mathcal{V}, \mathcal{E}_{\text{sim}})$ models intrinsic molecular affinity. It is constructed via cosine $k$-NN ($k=15$) on the normalized transcriptomic matrix $\mathbf{X}_{\text{RNA}}$:
$$\text{sim}_{\text{cos}}(\mathbf{x}_i^{\text{RNA}}, \mathbf{x}_j^{\text{RNA}}) = \frac{\mathbf{x}_i^{\text{RNA}} \cdot \mathbf{x}_j^{\text{RNA}}}{\|\mathbf{x}_i^{\text{RNA}}\|_2 \|\mathbf{x}_j^{\text{RNA}}\|_2}$$
where edges $\mathcal{E}_{\text{sim}}$ connect each spot to its 15 most transcriptionally concordant neighbors, and continuous edge weights $\mathbf{W}_{\text{sim}}$ preserve pairwise cosine similarities.

The physical spatial proximity graph $\mathcal{G}_{\text{dist}} = (\mathcal{V}, \mathcal{E}_{\text{dist}})$ models spatial neighborhood context. Constructed via Euclidean spatial $k$-NN ($k=15$) on physical spot coordinates $\mathbf{S} \in \mathbb{R}^{N \times 2}$, edges $\mathcal{E}_{\text{dist}}$ and Euclidean weights $\mathbf{W}_{\text{dist}}$ capture local physical neighborhoods.

The consensus homophily graph $\mathcal{G}_{\text{comm}} = (\mathcal{V}, \mathcal{E}_{\text{comm}})$ is formed by the strict topological intersection of transcriptional similarity and physical proximity:
$$\mathcal{E}_{\text{comm}} = \mathcal{E}_{\text{sim}} \cap \mathcal{E}_{\text{dist}}$$
with unit weights $\mathbf{W}_{\text{comm}} = \mathbf{1}$. Topological intersection functions as an ultra-high-confidence filter: a spatial connection is preserved **if and only if two spots are both physically adjacent on the slide AND transcriptionally concordant**. Connections crossing sharp tissue borders are eliminated because spots belonging to distinct cell types lack transcriptional similarity, preventing cross-boundary noise propagation.

To regularize deep embedding clustering in Stage 2, we define a row-stochastic Potts neighborhood operator $\mathbf{\tilde{A}}_{\text{norm}} \in \mathbb{R}^{N \times N}$. Starting from the spatial adjacency matrix with added self-loops $\mathbf{\tilde{A}} = \mathbf{A}_{\text{dist}} + \mathbf{I}_N$, the operator is computed via degree normalization:
$$\mathbf{\tilde{A}}_{\text{norm}} = \mathbf{D}^{-1} \mathbf{\tilde{A}}, \quad D_{ii} = \sum_{j=1}^N \tilde{A}_{ij}$$
By construction, every row of $\mathbf{\tilde{A}}_{\text{norm}}$ sums strictly to $1.0$, defining a valid local spatial probability distribution over each spot and its physical neighbors.

---

### 2.4 Tri-stream graph convolutional feature extraction

Directly concatenating physical $(x, y)$ coordinates with molecular expression matrices corrupts biological distance metrics: physical coordinates have arbitrary spatial units and scales that overpower high-dimensional molecular variation. Furthermore, forcing auxiliary modalities (ADT or ATAC) to undergo graph convolutions over discordant or noisy graphs injects false topological priors.

To address this challenge, DualGate-DEC implements a **tri-stream encoder** that decouples feature propagation across three specialized Graph Convolutional Network (GCN) branches, projecting all modalities into an aligned latent dimension of $d=64$:

Stream 1 extracts the transcriptomic intrinsic manifold ($\mathbf{Z}_{\text{sim}}$) by encoding raw gene expression $\mathbf{X}_{\text{RNA}}$ over the similarity graph $\mathcal{G}_{\text{sim}}$ to capture pure molecular state independent of spatial proximity:
$$\mathbf{H}_{\text{sim}}^{(1)} = \text{Dropout}\left(\text{ReLU}\left(\text{GCNConv}(\mathbf{X}_{\text{RNA}}, \mathcal{E}_{\text{sim}}, \mathbf{W}_{\text{sim}})\right)\right) \in \mathbb{R}^{N \times 512}$$
$$\mathbf{Z}_{\text{sim}} = \text{GCNConv}(\mathbf{H}_{\text{sim}}^{(1)}, \mathcal{E}_{\text{sim}}, \mathbf{W}_{\text{sim}}) \in \mathbb{R}^{N \times 64}$$

Stream 2 extracts the transcriptomic spatial context ($\mathbf{Z}_{\text{dist}}$) by encoding gene expression $\mathbf{X}_{\text{RNA}}$ over the spatial proximity graph $\mathcal{G}_{\text{dist}}$, smoothing local technical dropouts across immediate physical neighbors:
$$\mathbf{H}_{\text{dist}}^{(1)} = \text{Dropout}\left(\text{ReLU}\left(\text{GCNConv}(\mathbf{X}_{\text{RNA}}, \mathcal{E}_{\text{dist}}, \mathbf{W}_{\text{dist}})\right)\right) \in \mathbb{R}^{N \times 512}$$
$$\mathbf{Z}_{\text{dist}} = \text{GCNConv}(\mathbf{H}_{\text{dist}}^{(1)}, \mathcal{E}_{\text{dist}}, \mathbf{W}_{\text{dist}}) \in \mathbb{R}^{N \times 64}$$

Stream 3 computes the high-confidence auxiliary omics projection ($\mathbf{Z}_{\text{pro}}$) by encoding auxiliary features $\mathbf{X}_{\text{aux}}$ ($Q \in \{30, 50\}$) strictly over the consensus homophily graph $\mathcal{G}_{\text{comm}}$:
$$\mathbf{Z}_{\text{pro}} = \text{GCNConv}(\mathbf{X}_{\text{aux}}, \mathcal{E}_{\text{comm}}, \mathbf{W}_{\text{comm}}) \in \mathbb{R}^{N \times 64}$$
Because $\mathcal{G}_{\text{comm}}$ contains only transcriptionally validated spatial edges, message passing for the auxiliary modality is anchored to high-confidence tissue homophily, preventing noisy ADT counts or sparse ATAC peaks from bridging unrelated cell populations.

---

### 2.5 Hierarchical spot-adaptive gated fusion

Conventional multi-omics integration methods rely on static concatenation or fixed linear combinations to merge spatial and molecular representations. Such static fusion schemes impose uniform spatial smoothing across the entire tissue slice, creating an inescapable dilemma: smoothing parameters that successfully denoise homogeneous tissue regions inevitably blur fine boundaries between adjacent anatomical layers. Furthermore, when auxiliary modalities suffer from local technical dropout or high noise, static schemes lack the capacity to dynamically protect the latent representation.

To overcome this fundamental limitation, DualGate-DEC introduces a **two-level hierarchical spot-adaptive gated fusion** mechanism, where learned gates function as dynamic biological valves:

```
               Z_sim (Transcriptomic)       Z_dist (Spatial Context)
                         │                            │
                         └──────────────┬─────────────┘
                                        │
                                        ▼
                   ┌──────────────────────────────────────────┐
                   │ LEVEL 1: INTRA-MODALITY SPATIAL GATE     │
                   │ g_sp = σ(W_sp [Z_sim || Z_dist] + b_sp)  │
                   └────────────────────┬─────────────────────┘
                                        │
                                        ▼
                                     Z_fused           Z_pro (Auxiliary Omics)
                                        │                         │
                                        └─────────────┬───────────┘
                                                      │
                                                      ▼
                                 ┌──────────────────────────────────────────┐
                                 │ LEVEL 2: CROSS-OMICS MODALITY GATE       │
                                 │ g_mod = σ(W_mod [Z_fused || Z_pro]+b_mod)│
                                 └────────────────────┬─────────────────────┘
                                                      │
                                                      ▼
                                                   Z_final (Unified Manifold)
```

#### 2.5.1 Intra-modality spatial boundary gating
To balance transcriptomic identity against spatial neighborhood context, Level 1 computes a learned, spot-specific gate vector $\mathbf{g}_i^{\text{spatial}} \in (0, 1)^d$:
$$\mathbf{g}_i^{\text{spatial}} = \sigma\left(\mathbf{W}_{\text{sp}} [\mathbf{z}_i^{\text{sim}} \,\|\, \mathbf{z}_i^{\text{dist}}] + \mathbf{b}_{\text{sp}}\right)$$
$$\mathbf{Z}_{\text{fused}} = \mathbf{W}_{\text{out1}} \left( \mathbf{g}^{\text{spatial}} \odot \mathbf{Z}_{\text{sim}} + (\mathbf{1} - \mathbf{g}^{\text{spatial}}) \odot \mathbf{Z}_{\text{dist}} \right) + \mathbf{b}_{\text{out1}}$$
where $\sigma(\cdot)$ is the element-wise sigmoid function, $[\cdot \,\|\, \cdot]$ denotes feature concatenation, $\odot$ represents the Hadamard product, and $\mathbf{W}_{\text{out1}} \in \mathbb{R}^{d \times d}$ is a trainable projection matrix.

The dynamic action of this gate directly resolves boundary over-smoothing: inside uniform anatomical parenchyma where neighboring spots share cell identities, $\mathbf{g}_i^{\text{spatial}} \to 0$, directing the network to aggregate spatial context ($\mathbf{Z}_{\text{dist}}$) to purge technical dropout noise. Conversely, at sharp tissue borders where neighboring spots diverge in expression, $\mathbf{g}_i^{\text{spatial}} \to 1$, shutting off spatial neighborhood averaging and preserving pure transcriptomic state ($\mathbf{Z}_{\text{sim}}$).

#### 2.5.2 Cross-omics modality gating
Level 2 dynamically balances the fused transcriptomic representation against auxiliary omic evidence:
$$\mathbf{g}_i^{\text{modality}} = \sigma\left(\mathbf{W}_{\text{mod}} [\mathbf{z}_i^{\text{fused}} \,\|\, \mathbf{z}_i^{\text{pro}}] + \mathbf{b}_{\text{mod}}\right)$$
$$\mathbf{Z}_{\text{final}} = \mathbf{W}_{\text{out2}} \left( \mathbf{g}^{\text{modality}} \odot \mathbf{Z}_{\text{fused}} + (\mathbf{1} - \mathbf{g}^{\text{modality}}) \odot \mathbf{Z}_{\text{pro}} \right) + \mathbf{b}_{\text{out2}}$$

This cross-omics arbitration acts as a noise shield: if auxiliary omic measurements in spot $i$ suffer from local dropout or high technical noise, $\mathbf{g}_i^{\text{modality}} \to 1$, autonomously shielding the latent representation with transcriptomic evidence. When auxiliary signals exhibit strong, coherent marker enrichment, $\mathbf{g}_i^{\text{modality}} \to 0$, incorporating the complementary protein or chromatin features into $\mathbf{Z}_{\text{final}}$.

---

### 2.6 Decoupled multi-task decoder reconstruction

In deep autoencoder frameworks, training with a single joint decoder that reconstructs all features exclusively from the final fused latent representation $\mathbf{Z}_{\text{final}}$ introduces severe gradient shortcuts. Under joint-only decoding, the network frequently minimizes total loss by allowing intermediate encoder streams to collapse into redundant or uninformative states.

To prevent intermediate stream collapse, DualGate-DEC implements a **decoupled multi-task reconstruction decoder**. A shared intermediate projection layer maps the latent representations into a hidden state:
$$\mathbf{H}_{\text{dec}}(\mathbf{Z}) = \text{ReLU}(\mathbf{W}_{\text{dec1}} \mathbf{Z} + \mathbf{b}_{\text{dec1}}) \in \mathbb{R}^{N \times 512}$$
which subsequently feeds four independent linear reconstruction heads:

The joint multi-omics head reconstructs concatenated input profiles from the final fused manifold:
$$\hat{\mathbf{X}}_{\text{joint}} = \mathbf{W}_{\text{dec5}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{final}}) \in \mathbb{R}^{N \times (G + Q)}$$

The RNA similarity stream head reconstructs transcriptomics directly from $\mathbf{Z}_{\text{sim}}$:
$$\hat{\mathbf{X}}_{\text{RNA}}^{\text{sim}} = \mathbf{W}_{\text{dec2}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{sim}}) \in \mathbb{R}^{N \times G}$$

The RNA spatial distance stream head reconstructs transcriptomics directly from $\mathbf{Z}_{\text{dist}}$:
$$\hat{\mathbf{X}}_{\text{RNA}}^{\text{dist}} = \mathbf{W}_{\text{dec2}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{dist}}) \in \mathbb{R}^{N \times G}$$

The auxiliary omics stream head reconstructs auxiliary features directly from $\mathbf{Z}_{\text{pro}}$:
$$\hat{\mathbf{X}}_{\text{aux}} = \mathbf{W}_{\text{dec4}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{pro}}) \in \mathbb{R}^{N \times Q}$$

The composite multi-task reconstruction loss is formulated as:
$$\mathcal{L}_{\text{rec}} = \|\mathbf{X}_{\text{joint}} - \hat{\mathbf{X}}_{\text{joint}}\|_F^2 + \|\mathbf{X}_{\text{RNA}} - \hat{\mathbf{X}}_{\text{RNA}}^{\text{sim}}\|_F^2 + \|\mathbf{X}_{\text{RNA}} - \hat{\mathbf{X}}_{\text{RNA}}^{\text{dist}}\|_F^2 + \|\mathbf{X}_{\text{aux}} - \hat{\mathbf{X}}_{\text{aux}}\|_F^2$$
where $\mathbf{X}_{\text{joint}} = [\mathbf{X}_{\text{RNA}} \,\|\, \mathbf{X}_{\text{aux}}]$ and $\|\cdot\|_F$ denotes the Frobenius norm. By supervising each intermediate branch independently, DualGate-DEC forces every encoder pathway to retain uncorrupted biological information.

---

### 2.7 Stage 1 multi-task representation pre-training and Peak Silhouette Bridge Handover

Directly applying deep clustering from randomly initialized weights inevitably leads to prototype collapse, where multiple cluster centers converge onto identical coordinate regions. To establish a structured, well-separated latent space, DualGate-DEC begins with an 80-epoch pre-training stage. Furthermore, empirical profiling reveals that extending autoencoder training indefinitely leads to late-stage representation drift and over-fitting, which blurs fine domain boundaries. Transitioning between stages without coordination causes "handover shock", destabilizing network parameters.

To ensure pristine coordinate geometry before clustering, DualGate-DEC couples pre-training with a mathematically synchronized **Peak Silhouette Bridge Handover**:

To encourage global topological coherence while preserving local domain separation, we apply a spatial contrastive mutual information loss to the fused transcriptomic manifold $\mathbf{Z}_{\text{fused}}$:
$$\mathcal{L}_{\text{spatial}} = -\frac{1}{2} \left[ \frac{1}{|\mathcal{E}_{\text{dist}}|} \sum_{(i,j) \in \mathcal{E}_{\text{dist}}} \log \sigma(\text{sim}_{\text{cos}}(\mathbf{z}_i, \mathbf{z}_j)) + \frac{1}{|\mathcal{E}_{\text{neg}}|} \sum_{(i,j) \notin \mathcal{E}_{\text{dist}}} \log (1 - \sigma(\text{sim}_{\text{cos}}(\mathbf{z}_i, \mathbf{z}_j))) \right]$$
where $\mathcal{E}_{\text{neg}}$ represents randomly sampled non-adjacent spot pairs. This objective pulls physical neighbors closer in latent space while pushing non-adjacent spots apart.

The composite Stage 1 pre-training objective combines reconstruction, spatial contrast, and weight regularization:
$$\mathcal{L}_{\text{Stage1}} = 25.0 \cdot \mathcal{L}_{\text{rec}} + 10.0 \cdot \mathcal{L}_{\text{spatial}} + 1.0 \cdot \mathcal{L}_{\text{reg}}$$
optimized via Adam ($\eta_1 = 10^{-3}$) with weight decay penalties $\mathcal{L}_{\text{reg}} = 10^{-4} \|\Theta\|_1 + 10^{-3} \|\Theta\|_2^2$.

During Stage 1, DualGate-DEC evaluates the unsupervised Silhouette score $\mathcal{S}^{(t)}$ on the latent manifold at every epoch. At the conclusion of Epoch 80, the bridge handover executes in three steps:
1. **State Dictionary Rewind:** Model parameters are explicitly rewound to the historical peak silhouette checkpoint:
   $$\Theta \leftarrow \Theta^*(t_{\text{peak}})$$
   reversing any late-epoch manifold drift and guaranteeing pristine coordinate geometry.
2. **Synchronized Manifold Forward Pass:** In evaluation mode (`model.eval()`), a forward pass extracts the aligned peak latent coordinates $\mathbf{Z}_{\text{final}}^* \in \mathbb{R}^{N \times 64}$.
3. **Multi-Restart Prototype Seeding:** To eliminate random seed variance, we execute a 20-restart $K$-Means clustering algorithm on $\mathbf{Z}_{\text{final}}^*$ and inject the resulting centroids directly into the DEC prototype parameter matrix:
   $$\boldsymbol{\mu}_k \leftarrow \text{Centroid}_k(\mathbf{Z}_{\text{final}}^*), \quad k \in \{1, \dots, K\}$$

This bridge protocol ensures **100% coordinate alignment** between the latent representations and DEC prototypes, completely eliminating initial gradient shock and guaranteeing zero cluster collapse.

---

### 2.8 Stage 2 calibrated spatial Potts DEC fine-tuning

Most spatial transcriptomics pipelines adopt passive clustering, running post-hoc algorithms (such as $K$-Means or Mclust) on static embeddings. In such pipelines, clustering gradients never propagate back to refine the neural network. Conversely, unconstrained Deep Embedding Clustering (DEC) optimizes purely in latent space without spatial constraints, producing fragmented "salt-and-pepper" noise across tissue sections.

To achieve crisp, anatomically continuous tissue domains, Stage 2 of DualGate-DEC implements an **active, calibrated spatial Potts DEC fine-tuning** framework ($100$ epochs, gentle learning rate $\eta_2 = 10^{-4}$):

Using the seeded prototypes $\{\boldsymbol{\mu}_k\}_{k=1}^K$, the soft probability $q_{ik}$ that spot $i$ belongs to domain $k$ is calculated with a Student-$t$ kernel ($\alpha = 1.0$ degree of freedom):
$$q_{ik} = \frac{\left(1 + \|\mathbf{z}_i^{\text{final}} - \boldsymbol{\mu}_k\|_2^2\right)^{-1}}{\sum_{k'=1}^K \left(1 + \|\mathbf{z}_i^{\text{final}} - \boldsymbol{\mu}_{k'}\|_2^2\right)^{-1}}$$
The fat-tailed Student-$t$ kernel handles outlier spots gracefully, preventing extreme distances from skewing cluster assignments.

The target distribution $\mathbf{P}$ is updated and frozen across a window of $T=5$ epochs. Standard DEC sharpens assignments via $p_{ik}^{\text{dec}} \propto q_{ik}^2 / \sum_i q_{ik}$. DualGate-DEC modulates this target through a spatial Potts Markov Random Field (MRF) consensus operator:
$$C_{ik} = (\mathbf{\tilde{A}}_{\text{norm}} \mathbf{Q})_{ik} = \sum_{j=1}^N \tilde{A}_{ij}^{\text{norm}} q_{jk}$$
$$p_{ik} = \frac{p_{ik}^{\text{dec}} \exp(\lambda_{\text{spatial}} C_{ik})}{\sum_{k'=1}^K p_{ik'}^{\text{dec}} \exp(\lambda_{\text{spatial}} C_{ik'})}, \quad (\lambda_{\text{spatial}} = 0.15)$$
Here, $C_{ik}$ represents the average probability that the physical neighbors of spot $i$ belong to domain $k$. If a spot is surrounded by domain $k$, $\exp(\lambda_{\text{spatial}} C_{ik})$ boosts its target probability, gently encouraging spatial continuity. Crucially, because $\lambda_{\text{spatial}} = 0.15$ is calibrated and frozen for 5 epochs, the Potts consensus acts as a gentle regularizer rather than an over-smoothing filter.

In Stage 2, the total optimization objective is formulated as:
$$\mathcal{L}_{\text{Stage2}} = 5.0 \cdot \mathcal{L}_{\text{rec}} + 10.0 \cdot \mathcal{L}_{\text{spatial}} + 1.0 \cdot \mathcal{L}_{\text{reg}} + 1.0 \cdot \text{KL}(\mathbf{P} \parallel \mathbf{Q})$$
where the Kullback-Leibler divergence is:
$$\text{KL}(\mathbf{P} \parallel \mathbf{Q}) = \sum_{i=1}^N \sum_{k=1}^K p_{ik} \log \left( \frac{p_{ik}}{q_{ik}} \right)$$

Reconstruction weight $\beta$ is intentionally scaled down by 80% (from $25.0 \to 5.0$). This reduction allows clustering gradients to actively sculpt the latent manifold and sharpen domain margins, while preserving sufficient reconstruction constraint to prevent biological distortion. To prevent suboptimal discrete labeling, DualGate-DEC performs dual-hypothesis evaluation at every epoch in Stage 2, comparing the direct GPU soft assignment ($\arg\max_k q_{ik}$) against $K$-Means clustering on $\mathbf{Z}_{\text{final}}$, automatically saving the partition that achieves the superior Silhouette score.

---

### 2.9 Biological biomarker discovery and multi-tier validation framework

A clinical and biological spatial multi-omics tool must yield interpretable molecular outputs alongside spatial domain assignments rather than remaining an inscrutable black box. Researchers require tools to validate discovered domains against known histology, extract denoised expression profiles that overcome single-cell dropouts, and inspect which molecular modality drove local domain identification.

To support biological interpretation, DualGate-DEC provides four core analytical deliverables and a four-tier validation protocol:

First, DualGate-DEC outputs a denoised imputed RNA expression layer ($\hat{\mathbf{X}}_{\text{RNA}}^{\text{sim}} \in \mathbb{R}^{N \times 3000}$) directly from the similarity decoder head. Testing marker genes on this imputed layer rescues authentic biological signal from technical dropout while preserving genuine expression zeros.

Second, DualGate-DEC generates spatial modality attention heatmaps. By extracting the learned cross-omics gate vector $\mathbf{g}_i^{\text{modality}} \in (0, 1)^d$ and averaging across channels, the model computes a spatial attention score for each spot:
$$\bar{g}_i = \frac{1}{d} \sum_{c=1}^d g_{ic}^{\text{modality}}$$
which reveals whether local domain identity is predominantly governed by transcriptomic programs or auxiliary epigenetic/proteomic markers.

Third, the framework performs automated Wilcoxon domain biomarker discovery. For each discovered domain $k$, spots are partitioned into set $S_k$ versus the background $S_{\setminus k}$. A singleton cluster guard ($N \ge 3$ spots) prevents singular variance crashes. For each gene $g$, non-parametric one-vs-rest Wilcoxon rank-sum tests (Mann-Whitney $U$) are executed:
$$U = \sum_{i \in S_k} \text{Rank}(x_{ig}) - \frac{n_k(n_k + 1)}{2}$$
$P$-values are adjusted using the Benjamini-Hochberg False Discovery Rate (FDR $\alpha = 0.05$). Unlike parametric Student's $t$-tests that falsely assume Gaussian distributions on zero-inflated single-cell counts, the non-parametric Wilcoxon test guarantees statistical validity.

Finally, candidate domains undergo a four-tier validation protocol: (i) literature concordance cross-referencing identified markers against reference atlases (*CellMarker 2.0, PanglaoDB, BrainSpan, Human Protein Atlas*); (ii) dual-axis DotPlots validating expression specificity and expressing spot fractions; (iii) 2D spatial colocalization confirming markers physically trace anatomical tissue layers; and (iv) layer concordance heatmaps cross-tabulating discovered domains against pathologist manual ground truth annotations.
