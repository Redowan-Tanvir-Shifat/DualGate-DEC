
---

### 2.1 Overview of the DualGate-DEC Framework

**DualGate-DEC** is an end-to-end deep learning framework designed for spatial multi-omics integration and fine-grained spatial domain identification (**Fig. 1a**). Given spatial transcriptomics profiles paired with auxiliary modalities—such as antibody-derived protein tags (ADT) or chromatin accessibility (ATAC)—alongside physical tissue coordinates, the framework unifies graph-based representation learning, hierarchical attention gating, and self-supervised deep embedding clustering. By explicitly coupling multi-modal representation learning with a spatially regularized clustering engine, DualGate-DEC discovers biologically meaningful tissue domains directly from complex spatial multi-omics landscapes.

The first phase of the pipeline builds a harmonized, multi-modal latent representation (**Fig. 1b, Steps 1–5**). Following assay-aware preprocessing tailored to each modality's noise characteristics (**Step 1**), DualGate-DEC captures intercellular relationships through three complementary graph topologies: a gene expression similarity graph ($G_{\text{sim}}$), a physical spatial proximity graph ($G_{\text{dist}}$), and their consensus intersection ($G_{\text{comm}} = G_{\text{sim}} \cap G_{\text{dist}}$) to filter out spurious connections across tissue boundaries (**Step 2**). A tri-stream Dual-GCN encoder maps these graph topologies into decoupled latent representations (**Step 3**). To merge these streams without arbitrary manual weighting, a two-level hierarchical spot-adaptive gated attention mechanism dynamically balances feature integration (**Step 4**). The intra-modality gate evaluates whether each spot should maintain sharp transcriptional identity or adopt local spatial smoothing, while the cross-omics gate tunes the relative influence of the transcriptome versus the auxiliary modality. Decoupled multi-task decoders then reconstruct the multi-omic inputs, ensuring the latent space retains essential molecular signals without stream collapse (**Step 5**).

Unlike conventional autoencoder workflows that apply passive, decoupled clustering (such as standard $k$-means) as an afterthought, DualGate-DEC actively guides domain discovery through a calibrated two-stage Deep Embedding Clustering (DEC) protocol (**Fig. 1b, Steps 6–9**). After representation pre-training in Stage 1 (**Step 6**), an unsupervised bridge handover restores the model parameters to the peak silhouette checkpoint ($\Theta^*$) and seeds DEC cluster prototypes ($\mu_k$) in the aligned latent manifold, preventing coordinate drift and late-epoch over-smoothing (**Step 7**). In Stage 2, the network undergoes self-supervised DEC fine-tuning under a spatial Potts Markov Random Field (MRF) consensus prior (**Step 8**). This Potts operator sharpens Student-$t$ soft cluster assignments by enforcing local neighborhood consensus, effectively eliminating isolated "salt-and-pepper" misclassifications while preserving fine anatomical borders. The complete pipeline outputs discrete spatial domain assignments, spot-level gating interpretability maps, denoised expression profiles, and marker gene discoveries (**Step 9**).


**Fig. 1. Schematic overview of the DualGate-DEC framework for spatial multi-omics domain identification.**  
**(a)** Conceptual workflow: spatial transcriptomics, auxiliary omics (ADT or ATAC), and physical spot coordinates are transformed into three multi-view graph structures ($G_{\text{sim}}$, $G_{\text{dist}}$, and consensus $G_{\text{comm}}$) to delineate fine-grained spatial tissue domains.  
**(b)** Detailed end-to-end computational pipeline across nine sequential stages: (1) assay-aware preprocessing of multimodal profiles; (2) multi-view consensus graph construction; (3) tri-stream Dual-GCN encoder feature extraction; (4) hierarchical two-level spot-adaptive gated attention fusion ($g_{\text{spatial}}$ and $g_{\text{modality}}$); (5) decoupled multi-task reconstruction decoding; (6–7) Stage 1 representation pre-training followed by peak silhouette bridge handover ($\Theta \leftarrow \Theta^*(t_{\text{peak}})$) and cluster prototype seeding; (8) Stage 2 calibrated spatial Potts Markov Random Field consensus DEC fine-tuning; and (9) final translational outputs, including discrete domain annotations, spatial gating attention maps, denoised expression matrices, and marker gene discoveries.

---

### 2.2 Spatial Multi-Omics Benchmark Datasets

To evaluate the generalizability and domain identification accuracy of DualGate-DEC, we benchmarked the framework on six public spatial multi-omics datasets spanning two distinct platforms: spatial transcriptome–proteome co-profiling (Spatial CITE-seq; Long *et al.*, 2024) and spatial epigenome–transcriptome co-profiling (MISAR-seq; Jiang *et al.*, 2023). Across all datasets, each spot couples high-dimensional molecular profiles with physical 2D spatial coordinates $(x, y)$, providing the physical geometric context needed for spatial graph and neighborhood modeling.

The first benchmark series comprises two adult human lymph node sections (**10x Human Lymph Node A1 and D1**), which co-profile whole-transcriptome mRNA with 17 cell-surface antibodies (ADTs) against pathologist-annotated histological ground truth. The second series profiles developing mammalian brain architecture across four embryonic time points (**Mouse Brain E11, E13, E15, and E18**), simultaneously measuring RNA expression and chromatin accessibility (ATAC) mapped to reference anatomical brain structures. Key characteristics, spatial coordinate formats, and references for all six datasets are summarized in **Table 1**.

---

#### Table 1: Summary of spatial multi-omics benchmark datasets evaluated in this study

| Dataset Name | Platform / Technology | Reference | Organism & Tissue | Measured Modalities | Spatial Coordinates ($S \in \mathbb{R}^{N \times 2}$) | Spots ($N$) | Ground Truth Annotation | Clusters ($K$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **10x Human Lymph Node A1** | Spatial CITE-seq (Visium) | Long *et al.* (2024) | Human Lymph Node | RNA + Proteomics (17 ADTs) | Array coordinates $(x, y)$ | 3,484 | Pathologist histological review | 10 |
| **10x Human Lymph Node D1** | Spatial CITE-seq (Visium) | Long *et al.* (2024) | Human Lymph Node | RNA + Proteomics (17 ADTs) | Array coordinates $(x, y)$ | 3,359 | Pathologist histological review | 11 |
| **Mouse Brain E11_S1** | MISAR-seq / Stereo-seq | Jiang *et al.* (2023) | Mouse Embryo Brain (E11) | RNA + Epigenomics (ATAC) | Physical microfluidic $(x, y)$ | 1,263 | Embryonic anatomical atlas | 8 |
| **Mouse Brain E13_S1** | MISAR-seq / Stereo-seq | Jiang *et al.* (2023) | Mouse Embryo Brain (E13) | RNA + Epigenomics (ATAC) | Physical microfluidic $(x, y)$ | 1,777 | Embryonic anatomical atlas | 12 |
| **Mouse Brain E15_S1** | Stereo-seq / MISAR-seq | Jiang *et al.* (2023) | Mouse Embryo Brain (E15) | RNA + Epigenomics (ATAC) | Physical microfluidic $(x, y)$ | 1,949 | Embryonic anatomical atlas | 12 |
| **Mouse Brain E18_S1** | Stereo-seq / MISAR-seq | Jiang *et al.* (2023) | Mouse Embryo Brain (E18) | RNA + Epigenomics (ATAC) | Physical microfluidic $(x, y)$ | 2,129 | Embryonic anatomical atlas | 14 |

---

### 2.3 Assay-Aware Multi-Omics Data Preprocessing

Different spatial multi-omics assays capture distinct biological signals with unique noise patterns. Spatial transcriptomics suffers from gene dropouts, antibody tags (ADTs) have background binding noise, and spatial ATAC-seq is extremely sparse. To handle these differences without distorting the data, DualGate-DEC applies an assay-specific preprocessing workflow tailored to each modality (**Fig. 1b, Step 1**).

For the transcriptomic data, we first remove genes expressed in fewer than 10 spots to eliminate background noise. To focus on genes that define cell identities rather than common housekeeping functions, we select the top 3,000 highly variable genes (HVGs) using the Seurat v3 method. We then normalize each spot to a total count of $10^4$ to remove sequencing depth differences, apply a $\log(1+x)$ transformation, and scale genes to zero mean and unit variance. This produces a standardized matrix $X_{\text{RNA}} \in \mathbb{R}^{N \times 3000}$, where $N$ is the number of spots, preventing high-abundance genes from dominating neural network message passing.

For surface proteins in spatial CITE-seq data, simple library-size normalization fails because antibodies suffer from non-specific background binding. To fix this, we apply a zero-safe Centered Log-Ratio (CLR) transformation to each spot:
$$\text{CLR}(x_{i, p}) = \ln\left(1 + \frac{x_{i, p}}{g(x_i) + \epsilon}\right)$$
Here, $x_{i, p}$ is the count of protein $p$ in spot $i$, $g(x_i) = \exp\left(\frac{1}{P} \sum_{p=1}^P \ln(1 + x_{i, p})\right)$ is the geometric mean across all $P$ measured proteins, and $\epsilon = 10^{-12}$ avoids division by zero. By comparing each antibody against the spot's own geometric background, CLR removes non-specific binding artifacts. After scaling, this yields a clean protein matrix $X_{\text{ADT}} \in \mathbb{R}^{N \times 17}$.

For chromatin accessibility in spatial MISAR-seq data, peak matrices are extremely sparse ($>95\%$ zeros). We apply Term Frequency–Inverse Document Frequency (TF-IDF) transformation to down-weight ubiquitous housekeeping peaks and highlight cell-type-specific regulatory regions. After cell normalization ($10^4$ counts) and $\log(1+x)$ scaling, Principal Component Analysis (PCA) reduces the peak space to the top 50 components. This yields an informative epigenomic matrix $X_{\text{ATAC}} \in \mathbb{R}^{N \times 50}$ that captures major epigenetic variations while filtering technical dropout noise.

Together with the 2D spatial coordinates $S \in \mathbb{R}^{N \times 2}$ capturing spot positions $(x, y)$, the transcriptomic matrix $X_{\text{RNA}}$ and auxiliary matrix $X_{\text{aux}} \in \mathbb{R}^{N \times Q}$ (where $Q=17$ for ADT and $Q=50$ for ATAC) serve as the standardized inputs for graph construction.

---

### 2.4 Multi-View Consensus Graph and Spatial Topology Synthesis

Cells in a tissue do not function in isolation; their biological states are shaped by both their molecular programs and local microenvironmental interactions. To model these relationships, DualGate-DEC transforms the preprocessed features into graph structures where nodes represent tissue spots and edges represent biological connections (**Fig. 1a, b, Step 2**). Rather than relying on a single noisy graph, we construct three multi-view graphs to capture distinct spatial and molecular perspectives.

First, we build the **expression similarity graph** $G_{\text{sim}} = (V, E_{\text{sim}})$ using the normalized transcriptomic matrix $X_{\text{RNA}}$. We compute pairwise cosine similarity between all spots and identify the $k$-nearest neighbors ($k=15$) for each spot. To allow bidirectional information flow during graph convolution, we make the graph undirected by adding an edge if either spot is within the other's top-$k$ neighborhood. The resulting symmetric adjacency matrix $A_{\text{sim}} \in \{0, 1\}^{N \times N}$ connects spots that share similar transcriptional programs, regardless of where they are physically located.

Second, we construct the **physical spatial distance graph** $G_{\text{dist}} = (V, E_{\text{dist}})$ using the 2D spatial coordinates $S \in \mathbb{R}^{N \times 2}$. Using Euclidean distance, we connect each spot to its $k=15$ nearest physical neighbors on the tissue slide and symmetrize the connections. The resulting adjacency matrix $A_{\text{dist}} \in \{0, 1\}^{N \times N}$ captures local spatial context and tissue geometry.

However, using either graph alone introduces severe biological errors. The expression graph $G_{\text{sim}}$ can connect distant spots on opposite sides of a tissue section, introducing long-range noise. Conversely, the spatial graph $G_{\text{dist}}$ forces connections between immediately adjacent spots even when they sit on opposite sides of a sharp tissue boundary (such as the border between brain cortical layers or tumor-stroma margins), causing cross-boundary feature leakage. To solve this, DualGate-DEC computes the **consensus intersection graph** $G_{\text{comm}} = G_{\text{sim}} \cap G_{\text{dist}}$.

This strict edge intersection retains an edge between spot $i$ and spot $j$ **if and only if** they are both physically adjacent in the tissue and transcriptomically similar. By filtering out unverified connections, $G_{\text{comm}}$ eliminates spurious cross-boundary edges and provides a high-confidence topological scaffold for multi-omics integration.

Finally, to support spatial neighborhood consensus in Stage 2 clustering, we derive a **row-stochastic Potts spatial operator** $A_{\text{norm}}$ from the spatial distance graph:
$$A_{\text{norm}} = D^{-1}(A_{\text{dist}} + I_N)$$
where $I_N \in \mathbb{R}^{N \times N}$ adds self-loops to preserve each spot's own identity, and $D$ is a diagonal degree matrix with $D_{ii} = 1 + \sum_j A_{\text{dist}, ij}$. Because each row of $A_{\text{norm}}$ sums to $1.0$, multiplying this operator by a matrix computes a weighted average of each spot's physical neighbors. This mathematical property allows DualGate-DEC to apply gentle Markov Random Field smoothing during clustering fine-tuning without distorting the scale of cluster probabilities.

Together, $G_{\text{sim}}$, $G_{\text{dist}}$, $G_{\text{comm}}$, and $A_{\text{norm}}$ provide the complete topological foundation for the tri-stream graph neural network encoders.

---

### 2.5 Tri-Stream Dual-GCN Feature Extraction

Spatial transcriptomics profiles contain two distinct types of information: cell-type identity (which spots express the same molecular programs) and spatial microenvironmental context (which spots reside together in the same physical neighborhood). Forcing both signals through a single graph causes feature contamination—either blurring distinct tissue borders or introducing long-range technical noise. To resolve this, DualGate-DEC decouples feature extraction into a **tri-stream Graph Convolutional Network (GCN)** architecture (**Fig. 1b, Step 3**). This design processes transcriptomic and auxiliary omics features along parallel, specialized message-passing pathways.

Each GCN layer follows the standardized graph convolution formulation:
$$H^{(l+1)} = \sigma\left(\hat{A} H^{(l)} W^{(l)}\right)$$
where $\hat{A} = \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}}$ is the symmetrically normalized adjacency matrix with added self-loops ($\tilde{A} = A + I_N$), $W^{(l)}$ is a learnable weight matrix, and $\sigma(\cdot)$ is an activation function. The hidden layers use Rectified Linear Unit (ReLU) activations, while the final output layers use linear projections to preserve the full dynamic range for downstream gated attention.

The first two streams process the primary transcriptomic matrix $X_{\text{RNA}} \in \mathbb{R}^{N \times 3000}$. Unlike conventional pipelines that apply linear PCA compression to RNA, DualGate-DEC retains all 3,000 highly variable genes to preserve subtle expression nuances and rare cell-type markers. However, compressing 3,000 dimensions directly down to 64 in a single layer would create an aggressive information bottleneck. We therefore employ a **two-layer hierarchical encoder** ($3000 \to 512 \to 64$) that progressively abstracts complex gene co-expression patterns through an intermediate 512-dimensional representation:
1. **RNA Expression Similarity Stream ($G_{\text{sim}}$):** Message passing along $G_{\text{sim}}$ aggregates features from transcriptionally similar cells across the tissue, capturing pure cell-type identity:
   $$H_{\text{sim}} = \text{ReLU}\left(\hat{A}_{\text{sim}} X_{\text{RNA}} W_{\text{RNA1}}\right), \quad Z_{\text{sim}} = \hat{A}_{\text{sim}} H_{\text{sim}} W_{\text{sim}}$$
   where $W_{\text{RNA1}} \in \mathbb{R}^{3000 \times 512}$ and $W_{\text{sim}} \in \mathbb{R}^{512 \times 64}$, yielding the expression embedding $Z_{\text{sim}} \in \mathbb{R}^{N \times 64}$.
2. **RNA Spatial Distance Stream ($G_{\text{dist}}$):** Concurrently, message passing along $G_{\text{dist}}$ aggregates features from immediate physical neighbors, capturing local histological microenvironments and tissue geometry:
   $$H_{\text{dist}} = \text{ReLU}\left(\hat{A}_{\text{dist}} X_{\text{RNA}} W_{\text{RNA2}}\right), \quad Z_{\text{dist}} = \hat{A}_{\text{dist}} H_{\text{dist}} W_{\text{dist}}$$
   where $W_{\text{RNA2}} \in \mathbb{R}^{3000 \times 512}$ and $W_{\text{dist}} \in \mathbb{R}^{512 \times 64}$, yielding the spatial embedding $Z_{\text{dist}} \in \mathbb{R}^{N \times 64}$.

In contrast, the third stream encodes the auxiliary omics matrix $X_{\text{aux}} \in \mathbb{R}^{N \times Q}$ (where $Q=17$ for CITE-seq ADT proteins or $Q=50$ for MISAR-seq ATAC components). Because auxiliary features are already compact and low-dimensional, an intermediate compression layer is unnecessary and would risk over-parameterization and graph over-smoothing. DualGate-DEC therefore uses a **single-layer GCN** ($Q \to 64$) that directly maps auxiliary features into the shared latent space over the **consensus graph** $G_{\text{comm}}$:
$$Z_{\text{pro}} = \hat{A}_{\text{comm}} X_{\text{aux}} W_{\text{aux}}$$
where $W_{\text{aux}} \in \mathbb{R}^{Q \times 64}$, generating the auxiliary embedding $Z_{\text{pro}} \in \mathbb{R}^{N \times 64}$. Propagating auxiliary features exclusively along consensus edges ties the auxiliary omics directly to the verified spatial-transcriptomic scaffold, preventing unconstrained proteomic or epigenomic noise from bleeding across biological boundaries.

By mapping all three heterogeneous data streams into a shared 64-dimensional latent space ($Z_{\text{sim}}$, $Z_{\text{dist}}$, and $Z_{\text{pro}} \in \mathbb{R}^{N \times 64}$), the tri-stream encoder establishes geometrically aligned representations that are ready for adaptive cross-modal integration.

---
