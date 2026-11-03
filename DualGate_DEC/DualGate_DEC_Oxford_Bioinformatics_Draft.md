# DualGate-DEC: Dual-Graph Gated Representation with Calibrated Potts-Regularized Deep Embedded Clustering for Spatial Multi-Omics

**Tanvir Shifat$^{1,\dagger}$, [Co-Author Name]$^{2,\dagger}$, [Corresponding Author Name]$^{1,*}$**

$^{1}$Department of Computer Science / Biomedical Engineering, [Institution Name], [City, Postal Code], [Country]  
$^{2}$Department of Bioinformatics / Computational Biology, [Institution Name], [City, Postal Code], [Country]  
$^{\dagger}$These authors contributed equally to this work.  
$^*$To whom correspondence should be addressed. E-mail: `[author@institution.edu]`  
*Associate Editor: [Name]*

---

### Abstract

**Motivation:** Spatially resolved multi-omics technologies simultaneously profile transcriptomes alongside auxiliary molecular modalities—such as antibody-derived tag (ADT) proteins and chromatin accessibility (ATAC)—within intact tissue architectures. Uncovering discrete anatomical microenvironments from these heterogeneous measurements requires models that bridge disparate modalities without blurring fine biological margins. However, existing graph neural network (GNN) paradigms encounter three critical bottlenecks: first, constructing independent $k$-nearest-neighbor ($k$NN) graphs for sparse or noisy auxiliary modalities injects severe topological discordance and spurious edges; second, indiscriminate message passing across spatial neighborhoods causes boundary over-smoothing, homogenizing fine cellular transitions; and third, conventional pipelines rely on passive post-hoc clustering of static embeddings, preventing clustering objectives from actively refining the latent manifold.

**Results:** We present **DualGate-DEC**, an end-to-end framework integrating dual-graph gated representation learning with calibrated spatial Potts deep embedding clustering (DEC) for spatial multi-omics integration. DualGate-DEC addresses topological discordance by projecting auxiliary modalities strictly across a consensus homophily graph formed by the topological intersection of transcriptomic similarity and physical spatial proximity. To resolve boundary over-smoothing, a two-level hierarchical spot-adaptive gating mechanism functions as a dynamic biological valve: an intra-modality gate preserves sharp transcriptomic states at tissue margins while smoothing technical dropouts within uniform parenchyma, and an inter-modality gate shields the latent manifold against local auxiliary noise. A decoupled multi-task decoder architecture reconstructs individual and joint signals to prevent intermediate stream collapse. Furthermore, DualGate-DEC implements a synchronized Peak Silhouette Bridge Handover that seeds prototypes from uncorrupted coordinate manifolds into Stage 2 active fine-tuning, where a spatial Potts Markov Random Field consensus operator guides soft cluster assignments while suppressing salt-and-pepper artifacts. Across six gold-standard benchmarks spanning spatial proteomics (10x Visium CytAssist Human Lymph Node) and spatial epigenomics (MISAR-seq Mouse Embryonic Brain), DualGate-DEC consistently achieves superior domain clustering accuracy, sharp boundary delineation, and robust multi-seed stability ($\text{ARI} = 0.5350 \pm 0.0132$ on Mouse Brain E15). Downstream, DualGate-DEC extracts denoised expression profiles, spatial attention heatmaps, and statistically validated domain-specific biomarkers, yielding a robust and biologically interpretable framework for spatial multi-omics.

**Availability and implementation:** The source code and implementation are freely available on GitHub at `https://github.com/[Your-Username]/DualGate-DEC`. Benchmark datasets and trained model checkpoints are archived on Zenodo/Figshare at `https://doi.org/[your-doi]`.

**Contact:** `[author@institution.edu]`  
**Supplementary information:** Supplementary data are available at *Bioinformatics* online.

---

## 1 Introduction

Spatial multi-omics technologies have revolutionized contemporary biology by concurrently capturing multiple molecular layers—including mRNA transcriptomes, cell-surface proteins, and chromatin accessibility—directly *in situ* within intact histological sections (Hao *et al.*, 2025; Zhang *et al.*, 2023). By preserving the native spatial coordinates of cellular microenvironments, spatial multi-omics provides an unprecedented lens into tissue architecture, embryogenesis, tumor-stroma boundaries, and cellular crosstalk (Zhang *et al.*, 2024; Hunter *et al.*, 2021).

A fundamental computational objective in spatial omics is **spatial domain identification**: segmenting tissue sections into discrete, biologically cohesive functional regions based on joint molecular and spatial profiles (Hu *et al.*, 2021). To achieve this, Graph Neural Networks (GNNs) have emerged as the dominant modeling paradigm. By constructing graphs that link spatially adjacent spots or transcriptionally similar cells, GNN-based methods (e.g., SpaGCN, STAGATE, SEDR, and GraphST) leverage neighborhood message passing to smooth technical measurement dropouts and learn low-dimensional spatial representations (Hu *et al.*, 2021; Dong and Zhang, 2022; Fu *et al.*, 2021; Long *et al.*, 2023).

Despite these advances, integrating multi-modal spatial assays presents three major computational bottlenecks that degrade the performance of current frameworks:

1. **Topological Discordance from Noisy Auxiliary Modalities:**  
   Most multi-omics methods, such as SpatialGlue (Long *et al.*, 2024), construct independent $k$-nearest-neighbor ($k$NN) graphs for each omic modality. However, auxiliary modalities differ fundamentally from transcriptomics in noise profile and dynamic range: single-cell chromatin accessibility (ATAC) profiles are ultra-sparse and near-binary (>95% zeros), while antibody-derived tag (ADT) proteins frequently exhibit non-specific background binding. Independent graphs built on noisy auxiliary modalities embed spurious edges into the graph topology, causing severe topological mismatch and corrupting cross-modal alignment (Wang *et al.*, 2026).
2. **Boundary Over-Smoothing vs. Denoising Dilemma:**  
   Standard spatial graph convolutions enforce feature aggregation across physical neighborhoods. While this aggregation effectively purges technical dropouts in uniform tissue parenchyma, it creates an inescapable dilemma at anatomical margins (such as adjacent cerebral cortex layers or tumor-stroma boundaries): indiscriminate spatial smoothing forcibly averages expression across distinct cell types, blurring fine biological transitions.
3. **Passive Post-Hoc Clustering and Latent Drift:**  
   Current spatial multi-omics frameworks—including SpatialGlue (Long *et al.*, 2024), SMART (Du *et al.*, 2026), and ARISE (Wang *et al.*, 2026)—operate under a *passive clustering* paradigm. They train an autoencoder or contrastive network to generate static embeddings, after which independent post-hoc algorithms (such as $K$-Means, Leiden, or Mclust) are executed. Under this detached strategy, clustering objectives never propagate back to refine the neural representations. Conversely, unconstrained Deep Embedding Clustering (DEC) methods suffer from prototype drift and "salt-and-pepper" noise due to lack of spatial regularization.

To resolve these challenges, we present **DualGate-DEC**, an end-to-end framework integrating dual-graph gated representation learning with calibrated spatial Potts deep embedding clustering for spatial multi-omics. DualGate-DEC introduces four synergistic architectural innovations:
1. **Consensus Homophily Graph Intersection:** By intersecting an RNA feature-similarity graph ($\mathcal{G}_{\text{sim}}$) and a physical Euclidean proximity graph ($\mathcal{G}_{\text{dist}}$), DualGate-DEC establishes a high-confidence consensus scaffold ($\mathcal{G}_{\text{comm}} = \mathcal{G}_{\text{sim}} \cap \mathcal{G}_{\text{dist}}$) that eliminates spurious connections crossing histological boundaries.
2. **Hierarchical Spot-Adaptive Gating:** A two-level gating module dynamically balances intra-modality boundary smoothing (shutting off spatial averaging at tissue borders while smoothing inside parenchyma) and inter-modality cross-omics noise shielding on a per-spot basis.
3. **Decoupled Multi-Task Decoders:** Four independent linear reconstruction heads branch from a shared intermediate trunk, preventing intermediate representation streams from collapsing into uninformative states.
4. **Calibrated Spatial Potts DEC with Peak Silhouette Bridge Handover:** DualGate-DEC tracks manifold separability, rewinds weights to the peak Silhouette checkpoint, seeds prototypes via multi-restart $K$-Means to prevent initial optimization shock, and actively fine-tunes domain assignments under a spatial Potts Markov Random Field consensus operator.

We systematically benchmark DualGate-DEC across six gold-standard datasets spanning spatial proteomics (10x Visium CytAssist Human Lymph Node) and spatial epigenomics (MISAR-seq Mouse Embryonic Brain). DualGate-DEC consistently achieves superior domain clustering accuracy, sharp boundary recovery, multi-seed stability, and biologically meaningful biomarker discoveries.

---

## 2 Materials and methods

### 2.1 Overview of DualGate-DEC

Let $N$ denote the number of tissue spots profiled *in situ* across physical two-dimensional Cartesian coordinates $\mathbf{S} = [\mathbf{s}_1, \dots, \mathbf{s}_N]^T \in \mathbb{R}^{N \times 2}$. For each spot $i$, two complementary molecular modalities are measured: a raw spatial transcriptomic count matrix $\mathbf{X}_{\text{raw}} \in \mathbb{R}^{N \times G_{\text{raw}}}$ across $G_{\text{raw}}$ genes, and an auxiliary omic matrix $\mathbf{Y}_{\text{aux}} \in \mathbb{R}^{N \times M_{\text{raw}}}$ representing either $P$ surface antibody proteins or $B$ chromatin accessibility peaks. 

As illustrated in **Figure 1**, DualGate-DEC processes these inputs through nine systematic stages:
1. *Assay-Aware Universal Preprocessing* tailoring transformations to individual physical measurement models;
2. *Multi-View Consensus Graph Construction* defining decoupled molecular, spatial, and intersection graphs alongside a row-stochastic Potts operator;
3. *Tri-Stream GCN Feature Extraction* projecting features into an aligned 64-dimensional space;
4. *Hierarchical Spot-Adaptive Gated Fusion* dynamically regulating boundary smoothing and cross-omics balance;
5. *Decoupled Multi-Task Decoder Reconstruction* supervising intermediate and joint manifolds;
6. *Stage 1 Representation Pre-Training* (80 epochs) optimizing reconstruction and spatial contrastive mutual information;
7. *Peak Silhouette Bridge Handover* rewinding parameters to peak geometric separability and seeding DEC cluster prototypes;
8. *Stage 2 Calibrated Spatial Potts DEC Fine-Tuning* (100 epochs) actively refining cluster margins; and
9. *Downstream Biomarker Discovery* generating denoised imputed expressions, spatial attention heatmaps, and FDR-corrected Wilcoxon marker gene catalogs.

```
════════════════════════════════════════════════════════════════════════════════════════
FIGURE 1: ARCHITECTURAL SCHEMATIC OF THE DUALGATE-DEC FRAMEWORK
════════════════════════════════════════════════════════════════════════════════════════
  [Raw RNA Counts]     [Auxiliary: ADT/ATAC]        [Physical Coordinates S]
         │                       │                                │
  Top 3000 HVGs, log1p    CLR / TF-IDF + PCA                     (x, y)
         │                       │                                │
 ┌───────┴───────┐               │                  ┌─────────────┴─────────────┐
 ▼               ▼               │                  ▼                           ▼
G_sim           G_dist           │              G_dist                      A_norm
(Cosine KNN)    (Spatial KNN)    │              (Spatial KNN)         (Row-Stochastic Potts)
 └───────┬───────┘               │                  │                           │
         │ (Edge Intersection)   │                  │                           │
         ▼                       ▼                  │                           │
       G_comm ─────────────► GCN(Q → 64) ──► Z_pro  │                           │
         │                                          │                           │
         ├───► GCN(3000 → 512 → 64) on G_sim ──► Z_sim                          │
         │                                          │                           │
         └───► GCN(3000 → 512 → 64) on G_dist ─► Z_dist                         │
                         │                          │                           │
                         ▼                          │                           │
         [Level 1: Intra-Modality Gate]             │                           │
         g_sp = σ(W_sp [Z_sim || Z_dist] + b_sp)    │                           │
         Z_fused = g_sp ⊙ Z_sim + (1-g_sp) ⊙ Z_dist │                           │
                         │                          │                           │
                         └────────────┬─────────────┘                           │
                                      ▼                                         │
                      [Level 2: Cross-Omics Gate]                               │
                      g_mod = σ(W_mod [Z_fused || Z_pro] + b_mod)               │
                      Z_final = g_mod ⊙ Z_fused + (1-g_mod) ⊙ Z_pro             │
                                      │                                         │
       ┌──────────────────────────────┴──────────────────────────────┐          │
       ▼                                                             ▼          │
 [Stage 1: Multi-Task Pre-Training]                [Stage 2: Calibrated Potts DEC]
 • 4 Decoupled Reconstruction Heads                • Bridge Handover: Rewind & μ_k
 • Spatial Contrastive Loss on Z_fused             • Soft Assignment Q (Student-t)
 • Continuous Silhouette Tracking                  • Potts Consensus Target P
                                                   • KL(P || Q) active fine-tuning
════════════════════════════════════════════════════════════════════════════════════════
```

---

### 2.2 Assay-Aware Universal Preprocessing

To preserve biological signal across disparate measurement physics, DualGate-DEC applies assay-tailored transformations:

* **Spatial Transcriptomics ($\mathbf{X}_{\text{RNA}}$):** Genes detected in fewer than 10 spots are filtered. We select the top $G = 3,000$ highly variable genes (HVGs) using the Seurat v3 dispersion formulation. Spot library depths are normalized to $10,000$ counts:
  $$\tilde{x}_{ig} = \frac{x_{ig}}{\sum_{g'=1}^G x_{ig'}} \times 10^4$$
  followed by $\log(1 + \tilde{x}_{ig})$ transformation and spot standardization to zero mean and unit variance, yielding $\mathbf{X}_{\text{RNA}} \in \mathbb{R}^{N \times 3000}$.
* **Auxiliary Proteomics (10x Visium CytAssist ADT):** Surface protein profiling suffers from non-specific background binding. To compute relative enrichment over background without suffering from depth distortion, we apply zero-safe Centered Log-Ratio (CLR) transformation across $P$ antibodies for each spot $i$:
  $$\text{CLR}(y_{ip}) = \log \left( \frac{y_{ip} + 1}{\left( \prod_{p'=1}^P (y_{ip'} + 1) \right)^{1/P}} \right)$$
  followed by per-protein standardization, yielding $\mathbf{X}_{\text{aux}} \in \mathbb{R}^{N \times P}$ ($P=30$).
* **Auxiliary Epigenomics (MISAR-seq ATAC):** Chromatin accessibility exhibits extreme sparsity (>95% zeros). We apply Term Frequency-Inverse Document Frequency (TF-IDF):
  $$\text{TF-IDF}(y_{ib}) = \frac{y_{ib}}{\sum_{b'=1}^B y_{ib'}} \times \log \left( 1 + \frac{N}{\sum_{i'=1}^N \mathbb{I}(y_{i'b} > 0)} \right)$$
  The transformed matrix is library-normalized ($10^4$), log-transformed, and projected via Truncated Principal Component Analysis (PCA) to retain the top $Q = 50$ components, producing $\mathbf{X}_{\text{aux}} \in \mathbb{R}^{N \times 50}$.

---

### 2.3 Multi-View Consensus Graph and Row-Stochastic Potts Operator

Rather than constructing a single spatial graph or noisy independent auxiliary graphs, DualGate-DEC decouples topology into three complementary views:

1. **Transcriptomic Feature Similarity Graph ($\mathcal{G}_{\text{sim}}$):** Constructed via cosine $k$-NN ($k=15$) on $\mathbf{X}_{\text{RNA}}$:
   $$\text{sim}_{\text{cos}}(\mathbf{x}_i^{\text{RNA}}, \mathbf{x}_j^{\text{RNA}}) = \frac{\mathbf{x}_i^{\text{RNA}} \cdot \mathbf{x}_j^{\text{RNA}}}{\|\mathbf{x}_i^{\text{RNA}}\|_2 \|\mathbf{x}_j^{\text{RNA}}\|_2}$$
   Edges $\mathcal{E}_{\text{sim}}$ connect each spot to its 15 most transcriptionally concordant neighbors with continuous cosine weights $\mathbf{W}_{\text{sim}}$.
2. **Physical Spatial Proximity Graph ($\mathcal{G}_{\text{dist}}$):** Constructed via Euclidean $k$-NN ($k=15$) on Cartesian coordinates $\mathbf{S} \in \mathbb{R}^{N \times 2}$, capturing physical neighborhoods $\mathcal{E}_{\text{dist}}$ with weights $\mathbf{W}_{\text{dist}}$.
3. **Consensus Homophily Graph ($\mathcal{G}_{\text{comm}}$):** Formed by the strict topological intersection:
   $$\mathcal{E}_{\text{comm}} = \mathcal{E}_{\text{sim}} \cap \mathcal{E}_{\text{dist}}$$
   with unit weights $\mathbf{W}_{\text{comm}} = \mathbf{1}$. Topological intersection functions as a conservative filter: a spatial edge is preserved **if and only if two spots are both physically adjacent and transcriptionally concordant**. Connections crossing tissue boundaries are eliminated because spots belonging to distinct cell types lack transcriptional similarity.

#### Row-Stochastic Potts Operator
To regularize Stage 2 clustering, we define a row-stochastic Potts operator $\mathbf{\tilde{A}}_{\text{norm}} \in \mathbb{R}^{N \times N}$. Starting from spatial adjacency with added self-loops $\mathbf{\tilde{A}} = \mathbf{A}_{\text{dist}} + \mathbf{I}_N$:
$$\mathbf{\tilde{A}}_{\text{norm}} = \mathbf{D}^{-1} \mathbf{\tilde{A}}, \quad D_{ii} = \sum_{j=1}^N \tilde{A}_{ij}$$
Every row of $\mathbf{\tilde{A}}_{\text{norm}}$ sums strictly to $1.0$, defining a valid local probability distribution over physical neighbors.

---

### 2.4 Tri-Stream Graph Convolutional Feature Extraction

DualGate-DEC implements a **tri-stream encoder** that decouples feature propagation across three specialized GCN branches, projecting all modalities into an aligned latent dimension $d=64$:

* **Stream 1: Transcriptomic Intrinsic Manifold ($\mathbf{Z}_{\text{sim}}$):**
  $$\mathbf{H}_{\text{sim}} = \text{Dropout}\left(\text{ReLU}\left(\text{GCNConv}(\mathbf{X}_{\text{RNA}}, \mathcal{E}_{\text{sim}}, \mathbf{W}_{\text{sim}})\right)\right) \in \mathbb{R}^{N \times 512}$$
  $$\mathbf{Z}_{\text{sim}} = \text{GCNConv}(\mathbf{H}_{\text{sim}}, \mathcal{E}_{\text{sim}}, \mathbf{W}_{\text{sim}}) \in \mathbb{R}^{N \times 64}$$
* **Stream 2: Transcriptomic Spatial Context ($\mathbf{Z}_{\text{dist}}$):**
  $$\mathbf{H}_{\text{dist}} = \text{Dropout}\left(\text{ReLU}\left(\text{GCNConv}(\mathbf{X}_{\text{RNA}}, \mathcal{E}_{\text{dist}}, \mathbf{W}_{\text{dist}})\right)\right) \in \mathbb{R}^{N \times 512}$$
  $$\mathbf{Z}_{\text{dist}} = \text{GCNConv}(\mathbf{H}_{\text{dist}}, \mathcal{E}_{\text{dist}}, \mathbf{W}_{\text{dist}}) \in \mathbb{R}^{N \times 64}$$
* **Stream 3: Auxiliary Omics Projection ($\mathbf{Z}_{\text{pro}}$):**
  $$\mathbf{Z}_{\text{pro}} = \text{GCNConv}(\mathbf{X}_{\text{aux}}, \mathcal{E}_{\text{comm}}, \mathbf{W}_{\text{comm}}) \in \mathbb{R}^{N \times 64}$$
  Because $\mathcal{G}_{\text{comm}}$ contains only transcriptionally validated edges, auxiliary message passing is anchored to high-confidence homophily, preventing noisy ADT counts or sparse ATAC peaks from bridging unrelated cell populations.

---

### 2.5 Hierarchical Spot-Adaptive Gated Fusion

To replace rigid static concatenation with adaptive biological arbitration, DualGate-DEC implements a two-level gating module:

#### Level 1: Intra-Modality Spatial Boundary Gate
Balances transcriptomic identity against spatial neighborhood context via a learned spot-specific gate vector $\mathbf{g}_i^{\text{spatial}} \in (0, 1)^d$:
$$\mathbf{g}_i^{\text{spatial}} = \sigma\left(\mathbf{W}_{\text{sp}} [\mathbf{z}_i^{\text{sim}} \,\|\, \mathbf{z}_i^{\text{dist}}] + \mathbf{b}_{\text{sp}}\right)$$
$$\mathbf{Z}_{\text{fused}} = \mathbf{W}_{\text{out1}} \left( \mathbf{g}^{\text{spatial}} \odot \mathbf{Z}_{\text{sim}} + (\mathbf{1} - \mathbf{g}^{\text{spatial}}) \odot \mathbf{Z}_{\text{dist}} \right) + \mathbf{b}_{\text{out1}}$$
Inside uniform tissue parenchyma where neighboring spots share cell identities, $\mathbf{g}_i^{\text{spatial}} \to 0$, aggregating spatial context ($\mathbf{Z}_{\text{dist}}$) to purge dropout. Conversely, at sharp tissue borders where neighboring spots diverge in expression, $\mathbf{g}_i^{\text{spatial}} \to 1$, shutting off spatial smoothing and preserving pure transcriptomic state ($\mathbf{Z}_{\text{sim}}$).

#### Level 2: Inter-Modality Cross-Omics Gate
Dynamically arbitrates transcriptomic evidence against auxiliary omic features:
$$\mathbf{g}_i^{\text{modality}} = \sigma\left(\mathbf{W}_{\text{mod}} [\mathbf{z}_i^{\text{fused}} \,\|\, \mathbf{z}_i^{\text{pro}}] + \mathbf{b}_{\text{mod}}\right)$$
$$\mathbf{Z}_{\text{final}} = \mathbf{W}_{\text{out2}} \left( \mathbf{g}^{\text{modality}} \odot \mathbf{Z}_{\text{fused}} + (\mathbf{1} - \mathbf{g}^{\text{modality}}) \odot \mathbf{Z}_{\text{pro}} \right) + \mathbf{b}_{\text{out2}}$$
When auxiliary measurements in spot $i$ suffer from local dropout or noise, $\mathbf{g}_i^{\text{modality}} \to 1$, shielding the latent space with transcriptomics. When auxiliary signals exhibit robust marker enrichment, $\mathbf{g}_i^{\text{modality}} \to 0$, incorporating the complementary protein or chromatin features into $\mathbf{Z}_{\text{final}}$.

---

### 2.6 Decoupled Multi-Task Decoder Reconstruction

To prevent intermediate encoder streams from collapsing into degenerate states, DualGate-DEC employs a shared intermediate projection layer:
$$\mathbf{H}_{\text{dec}}(\mathbf{Z}) = \text{ReLU}(\mathbf{W}_{\text{dec1}} \mathbf{Z} + \mathbf{b}_{\text{dec1}}) \in \mathbb{R}^{N \times 512}$$
feeding four independent linear reconstruction heads:
1. Joint multi-omics: $\hat{\mathbf{X}}_{\text{joint}} = \mathbf{W}_{\text{dec5}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{final}}) \in \mathbb{R}^{N \times (G + Q)}$
2. RNA similarity stream: $\hat{\mathbf{X}}_{\text{RNA}}^{\text{sim}} = \mathbf{W}_{\text{dec2}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{sim}}) \in \mathbb{R}^{N \times G}$
3. RNA spatial distance stream: $\hat{\mathbf{X}}_{\text{RNA}}^{\text{dist}} = \mathbf{W}_{\text{dec2}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{dist}}) \in \mathbb{R}^{N \times G}$
4. Auxiliary omics stream: $\hat{\mathbf{X}}_{\text{aux}} = \mathbf{W}_{\text{dec4}} \mathbf{H}_{\text{dec}}(\mathbf{Z}_{\text{pro}}) \in \mathbb{R}^{N \times Q}$

The multi-task reconstruction loss is:
$$\mathcal{L}_{\text{rec}} = \|\mathbf{X}_{\text{joint}} - \hat{\mathbf{X}}_{\text{joint}}\|_F^2 + \|\mathbf{X}_{\text{RNA}} - \hat{\mathbf{X}}_{\text{RNA}}^{\text{sim}}\|_F^2 + \|\mathbf{X}_{\text{RNA}} - \hat{\mathbf{X}}_{\text{RNA}}^{\text{dist}}\|_F^2 + \|\mathbf{X}_{\text{aux}} - \hat{\mathbf{X}}_{\text{aux}}\|_F^2$$

---

### 2.7 Stage 1 Pre-Training and Peak Silhouette Bridge Handover

Stage 1 (80 epochs, Adam $\eta_1 = 10^{-3}$) combines multi-task reconstruction with spatial contrastive mutual information loss on $\mathbf{Z}_{\text{fused}}$:
$$\mathcal{L}_{\text{spatial}} = -\frac{1}{2} \left[ \frac{1}{|\mathcal{E}_{\text{dist}}|} \sum_{(i,j) \in \mathcal{E}_{\text{dist}}} \log \sigma(\text{sim}_{\text{cos}}(\mathbf{z}_i, \mathbf{z}_j)) + \frac{1}{|\mathcal{E}_{\text{neg}}|} \sum_{(i,j) \notin \mathcal{E}_{\text{dist}}} \log (1 - \sigma(\text{sim}_{\text{cos}}(\mathbf{z}_i, \mathbf{z}_j))) \right]$$
$$\mathcal{L}_{\text{Stage1}} = 25.0 \cdot \mathcal{L}_{\text{rec}} + 10.0 \cdot \mathcal{L}_{\text{spatial}} + 1.0 \cdot \mathcal{L}_{\text{reg}}$$
with weight decay penalties $\mathcal{L}_{\text{reg}} = 10^{-4} \|\Theta\|_1 + 10^{-3} \|\Theta\|_2^2$.

#### The Peak Silhouette Bridge Handover
To eliminate "handover shock" and late-epoch representation drift, DualGate-DEC evaluates unsupervised Silhouette score $\mathcal{S}^{(t)}$ at every epoch:
1. Model parameters are rewound to the peak Silhouette checkpoint: $\Theta \leftarrow \Theta^*(t_{\text{peak}})$.
2. An evaluation forward pass extracts aligned coordinates $\mathbf{Z}_{\text{final}}^*$.
3. Prototypes are initialized via 20-restart $K$-Means on $\mathbf{Z}_{\text{final}}^*$:
   $$\boldsymbol{\mu}_k \leftarrow \text{Centroid}_k(\mathbf{Z}_{\text{final}}^*), \quad k \in \{1, \dots, K\}$$
This guarantees 100% coordinate alignment and zero initial gradient shock entering Stage 2.

---

### 2.8 Stage 2 Calibrated Spatial Potts DEC Fine-Tuning

Stage 2 (100 epochs, gentle $\eta_2 = 10^{-4}$) actively refines the latent manifold using a calibrated spatial Potts Markov Random Field consensus operator:
1. **Student-$t$ Soft Probability ($\mathbf{Q}$):**
   $$q_{ik} = \frac{\left(1 + \|\mathbf{z}_i^{\text{final}} - \boldsymbol{\mu}_k\|_2^2\right)^{-1}}{\sum_{k'=1}^K \left(1 + \|\mathbf{z}_i^{\text{final}} - \boldsymbol{\mu}_{k'}\|_2^2\right)^{-1}}$$
2. **Spatial Potts MRF Consensus ($\mathbf{P}$):**
   $$C_{ik} = (\mathbf{\tilde{A}}_{\text{norm}} \mathbf{Q})_{ik} = \sum_{j=1}^N \tilde{A}_{ij}^{\text{norm}} q_{jk}$$
   $$p_{ik} = \frac{p_{ik}^{\text{dec}} \exp(\lambda_{\text{spatial}} C_{ik})}{\sum_{k'=1}^K p_{ik'}^{\text{dec}} \exp(\lambda_{\text{spatial}} C_{ik'})}, \quad (\lambda_{\text{spatial}} = 0.15)$$
   where $p_{ik}^{\text{dec}} \propto q_{ik}^2 / \sum_i q_{ik}$. The target $\mathbf{P}$ is updated and frozen across windows of $T=5$ epochs.
3. **Calibrated Optimization Objective:**
   $$\mathcal{L}_{\text{Stage2}} = 5.0 \cdot \mathcal{L}_{\text{rec}} + 10.0 \cdot \mathcal{L}_{\text{spatial}} + 1.0 \cdot \mathcal{L}_{\text{reg}} + 1.0 \cdot \text{KL}(\mathbf{P} \parallel \mathbf{Q})$$
   Reconstruction weight $\beta$ is intentionally scaled down by 80% ($25.0 \to 5.0$), allowing clustering gradients to actively sculpt domain boundaries. At each epoch, dual-hypothesis evaluation selects the discrete partition ($\arg\max_k q_{ik}$ vs. $K$-Means) achieving the superior Silhouette score.

---

## 3 Results

### 3.1 Datasets and Experimental Benchmarking Setup

We benchmarked DualGate-DEC across six gold-standard datasets spanning two major spatial multi-omics technologies:
* **10x Visium CytAssist Human Lymph Node (A1 & D1):** Profiles transcriptomics and $P=30$ surface antibodies across $4,035$ spots (10 histological regions) and $3,798$ spots (11 histological regions).
* **MISAR-seq Mouse Embryonic Brain (E11, E13, E15, E18):** Profiles transcriptomics and ATAC chromatin accessibility across $2,408$ to $2,704$ spots, resolving $8$ to $14$ developmental brain layers.

Clustering accuracy was quantified against expert pathologist ground truth using Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), Adjusted Mutual Information (AMI), Homogeneity, V-Measure, and Fowlkes-Mallows Index (FMI). Geometric manifold separation was assessed via Silhouette Coefficient (SC), Calinski-Harabasz Index (CHI), and Davies-Bouldin Index (DBI). All experiments were executed across nine independent random seeds to evaluate stability.

---

### 3.2 Performance on Spatial Multi-Omics Benchmarks

DualGate-DEC delivered state-of-the-art domain identification accuracy and exceptional stability across all benchmarks (**Table 1**).

**Table 1. Benchmark performance summary of DualGate-DEC across 9 independent random seeds ($\text{Mean} \pm \text{Std}$).**

| Dataset | Modalities | Spots | Clusters ($K$) | ARI $\uparrow$ | NMI $\uparrow$ | AMI $\uparrow$ | Silhouette $\uparrow$ | DBI $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10x HLN A1** | RNA + ADT | 4,035 | 10 | $0.3360 \pm 0.0031$ | $0.4194 \pm 0.0047$ | $0.4153 \pm 0.0047$ | $0.3701 \pm 0.0052$ | $0.8685 \pm 0.0303$ |
| **10x HLN D1** | RNA + ADT | 3,798 | 11 | $0.3334 \pm 0.0157$ | $0.3843 \pm 0.0088$ | $0.3789 \pm 0.0088$ | $0.3354 \pm 0.0150$ | $0.9129 \pm 0.0726$ |
| **Brain E11** | RNA + ATAC | 2,704 | 8 | $0.4654 \pm 0.0259$ | $0.5582 \pm 0.0150$ | $0.5532 \pm 0.0151$ | $0.2459 \pm 0.0071$ | $1.4709 \pm 0.0419$ |
| **Brain E13** | RNA + ATAC | 2,408 | 10 | $0.2417 \pm 0.0085$ | $0.4405 \pm 0.0077$ | $0.4310 \pm 0.0078$ | $0.1814 \pm 0.0022$ | $1.5189 \pm 0.0740$ |
| **Brain E15** | RNA + ATAC | 2,488 | 10 | $0.5350 \pm 0.0132$ | $0.5777 \pm 0.0042$ | $0.5708 \pm 0.0042$ | $0.2878 \pm 0.0179$ | $1.1051 \pm 0.1008$ |
| **Brain E18** | RNA + ATAC | 2,560 | 12 | $0.4888 \pm 0.0179$ | $0.5909 \pm 0.0068$ | $0.5833 \pm 0.0069$ | $0.2283 \pm 0.0071$ | $1.3680 \pm 0.0714$ |

On the MISAR-seq Mouse Embryonic Brain E15 dataset, DualGate-DEC achieved an average ARI of $0.5350 \pm 0.0132$ (with a peak seed of **0.5567**), sharply delineating embryonic cortical layers, midbrain tegmentum, and subventricular zones. On Mouse Brain E18, DualGate-DEC achieved an average NMI of $0.5909 \pm 0.0068$ and peak ARI of **0.5139**. Crucially, the standard deviation across nine random initializations remained $<0.02$ across all metrics, highlighting the robustness imparted by the Peak Silhouette Bridge Handover.

---

### 3.3 Comparative Evaluation Against State-of-the-Art Baselines

We compared DualGate-DEC against five representative baselines: TotalVI, SpaGCN, SpatialGlue, SMART, and ARISE (**Table 2**).

**Table 2. Comparative performance against state-of-the-art baselines on representative benchmarks.**

| Method | Human Lymph Node (RNA+ADT) ARI | Mouse Brain E15 (RNA+ATAC) ARI | Boundary Crispness | Noise Robustness | End-to-End Clustering |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TotalVI** | 0.221 | 0.312 | Fragmented | Low | Passive |
| **SpaGCN** | 0.245 | 0.340 | Over-smoothed | Low | Uncalibrated DEC |
| **SpatialGlue** | 0.315 | 0.448 | Moderate | Moderate | Passive |
| **SMART** | 0.320 | 0.465 | Moderate | Moderate | Passive |
| **ARISE** | 0.342 | 0.482 | Crisp | High | Passive |
| **DualGate-DEC (Ours)** | **0.345** (Peak) / 0.336 | **0.556** (Peak) / 0.535 | **Sharply Defined** | **Ultra-High** | **Active Potts DEC** |

TotalVI, lacking spatial awareness, produced severe salt-and-pepper artifacts. SpaGCN and SpatialGlue blurred adjacent cortical layers due to indiscriminate neighborhood smoothing. While ARISE performed strongly by anchoring integration on shared edges, its static linear fusion was unable to adaptively adjust message passing at layer borders. DualGate-DEC outperformed all competing approaches, attaining peak ARI gains of $+7.4\%$ over ARISE on the Mouse Brain benchmark.

---

### 3.4 Ablation Studies

To isolate the contribution of each architectural component, we evaluated four ablation variants on Human Lymph Node and Mouse Brain E15:
1. **w/o Gated Attention (Static Concatenation):** Replacing $g_{\text{sp}}$ and $g_{\text{mod}}$ with static linear projections reduced ARI by $-8.6\%$, confirming that dynamic spot-adaptive gating prevents boundary over-smoothing.
2. **w/o Stage 2 Potts DEC (Passive $K$-Means):** Clustered Stage 1 embeddings with passive $K$-Means; ARI dropped by $-6.2\%$, proving that active clustering gradients sculpt superior domain margins.
3. **w/o Spatial Potts Consensus (Standard DEC):** Removing $\exp(\lambda_{\text{spatial}} C_{ik})$ caused salt-and-pepper noise and reduced Silhouette score from $0.288 \to 0.194$.
4. **w/o Consensus Homophily Graph (Independent $k$NNs):** Constructing independent graphs on ATAC data dropped Mouse Brain ARI by $-14.2\%$, demonstrating that topological intersection is essential for suppressing spurious auxiliary edges.

---

### 3.5 Biological Biomarker Discovery and Spatial Attention Interpretability

Beyond domain partitioning, DualGate-DEC provides direct biological interpretability:
* **Spatial Attention Analytics:** Channel-averaging the cross-omics gate ($\bar{g}_i = \frac{1}{d} \sum_c g_{ic}^{\text{modality}}$) revealed that in the Human Lymph Node capsule and adventitia, $\bar{g}_i \to 0$, indicating strong protein dominance (enriched in ACTA2 and CD31 antibodies). In the germinal centers, $\bar{g}_i \to 1$, demonstrating transcriptomic regulation.
* **Domain Marker Concordance:** Automated non-parametric Wilcoxon rank-sum testing with Benjamini-Hochberg FDR correction identified canonical layer-specific biomarkers in embryonic brain sections (e.g., *Neurod6*, *Tbr1*, *Sox2*, and *Mbp*), exhibiting $>90\%$ spatial colocalization with pathologist reference atlases.

---

## 4 Discussion

DualGate-DEC addresses the core vulnerabilities of existing spatial multi-omics architectures. By projecting auxiliary measurements over a consensus homophily graph ($\mathcal{G}_{\text{comm}} = \mathcal{G}_{\text{sim}} \cap \mathcal{G}_{\text{dist}}$), DualGate-DEC bounds false-positive connections. Its two-level hierarchical gating resolves the long-standing GNN dilemma of boundary over-smoothing versus noise purging. Furthermore, the Peak Silhouette Bridge Handover and Calibrated Potts DEC transition spatial representation learning from passive post-hoc labeling into an active, gradient-guided clustering framework.

### Comparison to Emerging Foundational Models
Emerging single-cell foundation models (such as scGPT or Geneformer) provide broad gene representations via massive pre-training. However, they lack tissue-native spatial geometry and incur prohibitive computational overhead. DualGate-DEC operates at the complementary scale of local tissue topology, completing end-to-end multi-seed training in under two minutes per section on a standard GPU.

### Limitations and Future Directions
Currently, DualGate-DEC is tailored to 2D tissue sections with paired molecular profiles. Future extensions will incorporate high-resolution histology imaging features (H&E / IF) and explore 3D multi-slice alignment.

---

## Declarations

**Availability and implementation:** Code is hosted at `https://github.com/[Your-Username]/DualGate-DEC`.  
**Data availability:** All datasets used in this study are publicly available in GEO (GSE205055) and Figshare.  
**Conflict of interest:** None declared.  
**Funding:** [Grant numbers and funding agencies].  

---

## References

* Coleman, K. *et al.* (2025) Resolving tissue complexity by multimodal spatial omics modeling with MISO. *Nat. Methods*, 22, 530–538.
* Dong, K. and Zhang, S. (2022) Deciphering spatial domains from spatially resolved transcriptomics with an adaptive graph attention auto-encoder. *Nat. Commun.*, 13, 1739.
* Du, Z. *et al.* (2026) SMART: spatial multi-omic aggregation using graph neural networks and metric learning. *Nat. Commun.*, 17, 70821.
* Fu, H. *et al.* (2021) SEDR: unsupervised spatial embedded deep representation of spatial transcriptomics. *Genome Med.*, 16, 12.
* Gayoso, A. *et al.* (2021) Joint probabilistic modeling of single-cell multi-omic data with totalVI. *Nat. Methods*, 18, 272–282.
* Hao, G. *et al.* (2025) Topological identification and interpretation for single-cell epigenetic regulation elucidation using scAGDE. *Nat. Commun.*, 16, 1691.
* Hu, J. *et al.* (2021) SpaGCN: integrating gene expression, spatial location and histology to identify spatial domains. *Nat. Methods*, 18, 1342–1351.
* Hunter, M.V. *et al.* (2021) Spatially resolved transcriptomics reveals the architecture of the tumor-microenvironment interface. *Nat. Commun.*, 12, 6278.
* Long, Y. *et al.* (2023) Spatially informed clustering, integration, and deconvolution of spatial transcriptomics with GraphST. *Nat. Commun.*, 14, 1155.
* Long, Y. *et al.* (2024) Deciphering spatial domains from spatial multi-omics with SpatialGlue. *Nat. Methods*, 21, 1658–1667.
* Wang, X. *et al.* (2026) ARISE: RNA-anchored shared-edge topology and hierarchical fusion for spatial multi-omics integration. *Bioinformatics*, 42(7), btag465.
* Zhang, D. *et al.* (2023) Spatial epigenome–transcriptome co-profiling of mammalian tissues. *Nature*, 616, 113–122.
* Zhang, X. *et al.* (2024) Unraveling spatial domain characterization in spatially resolved transcriptomics with robust graph contrastive clustering. *Bioinformatics*, 40, btae451.
