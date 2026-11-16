# Supplementary Document


# DualGate-DEC: spot-adaptive gating with deep embedding clustering for spatial multi-omics integration and domain identification



## Supplementary Note 1: Detailed Mathematical Formulations


### S1.1 Assay-Aware Multi-Omics Preprocessing

Let $N$ denote the number of spatial spots. After filtering out genes expressed in fewer than $10$ spots and selecting the top $3,000$ highly variable genes (HVGs) via the Seurat v3 criterion, the raw RNA count matrix is library-size normalized to $10^4$ counts per spot, log-transformed, and standardized to zero mean and unit variance per gene:
$$\tilde{x}^{\text{RNA}}_{i, g} = \ln\left(1 + \frac{10^4 \cdot c_{i, g}}{\sum_{g'} c_{i, g'}}\right), \qquad X_{\text{RNA}, i, g} = \frac{\tilde{x}^{\text{RNA}}_{i, g} - \mu_g}{\sigma_g} \tag{S1}$$
where $c_{i, g}$ is the raw UMI count of gene $g$ in spot $i$, $\mu_g$ and $\sigma_g$ are the mean and standard deviation of $\tilde{x}^{\text{RNA}}_{\cdot, g}$ across all $N$ spots, and $X_{\text{RNA}} \in \mathbb{R}^{N \times 3000}$.

For **Spatial CITE-seq** antibody-derived tag (ADT) counts $x_{i, p}$ across $P = 31$ surface proteins, spot-wise zero-safe Centered Log-Ratio (CLR) normalization is applied, followed by per-protein $z$-score standardization:
$$g(x_i) = \exp\left(\frac{1}{P}\sum_{p=1}^{P}\ln(1 + x_{i, p})\right), \qquad \text{CLR}(x_{i, p}) = \ln\left(1 + \frac{x_{i, p}}{g(x_i) + \epsilon}\right) \tag{S2}$$
where $g(x_i)$ is the geometric mean across all $P$ proteins in spot $i$ and $\epsilon = 10^{-12}$ prevents division by zero, yielding $X_{\text{ADT}} \in \mathbb{R}^{N \times 31}$ after scaling.

For **MISAR-seq** chromatin accessibility (ATAC) peak counts $y_{i, r}$ across $R$ peaks, Term Frequency–Inverse Document Frequency (TF-IDF) weighting is computed as:
$$\text{TF}(y_{i, r}) = \frac{y_{i, r}}{\sum_{r'=1}^{R} y_{i, r'} + \epsilon}, \qquad \text{IDF}(r) = \frac{N}{\sum_{i'=1}^{N} y_{i', r} + \epsilon}, \qquad \tilde{y}_{i, r} = \text{TF}(y_{i, r}) \cdot \text{IDF}(r) \tag{S3}$$
The TF-IDF matrix is then normalized to $10^4$ per spot, $\log(1+x)$-transformed, and projected onto the top $Q = \min(50, R) = 50$ Principal Components via PCA:
$$X_{\text{ATAC}} = \text{PCA}_{50}\left(\ln\left(1 + 10^4 \cdot \frac{\tilde{y}_{i, r}}{\sum_{r'} \tilde{y}_{i, r'}}\right)\right) \in \mathbb{R}^{N \times 50} \tag{S4}$$
We unify the auxiliary input matrix as $X_{\text{aux}} \in \mathbb{R}^{N \times Q}$ ($Q=31$ for ADT; $Q=50$ for ATAC).

---

### S1.2 Multi-View Consensus Graph and Spatial Topology Construction

Let $V = \{1, \dots, N\}$ be the set of $N$ tissue spots.

1. **Expression Similarity Graph ($G_{\text{sim}} = (V, E_{\text{sim}})$):** Pairwise cosine similarity between spots $i$ and $j$ is computed from $X_{\text{RNA}}$:
   $$s_{ij} = \frac{\mathbf{x}_{\text{RNA}, i}^{\top} \mathbf{x}_{\text{RNA}, j}}{\|\mathbf{x}_{\text{RNA}, i}\|_2 \, \|\mathbf{x}_{\text{RNA}, j}\|_2 + \epsilon} \tag{S5}$$
   Connecting each spot to its top $k = 15$ nearest neighbors (excluding self-loops) and symmetrizing yields the undirected edge set $E_{\text{sim}}$ and binary adjacency matrix $A_{\text{sim}} \in \{0, 1\}^{N \times N}$ (with cosine weights $s_{ij}$ retained for weighted graph convolution):
   $$A_{\text{sim}, ij} = \begin{cases} 1, & \text{if } j \in \mathcal{N}_k^{\text{cos}}(i) \text{ or } i \in \mathcal{N}_k^{\text{cos}}(j), \\ 0, & \text{otherwise.} \end{cases} \tag{S6}$$

2. **Physical Spatial Distance Graph ($G_{\text{dist}} = (V, E_{\text{dist}})$):** Given 2D coordinates $S \in \mathbb{R}^{N \times 2}$ with spot positions $\mathbf{s}_i = (x_i, y_i)$, Euclidean distances $d_{ij} = \|\mathbf{s}_i - \mathbf{s}_j\|_2$ define the $k = 15$ spatial neighborhood $\mathcal{N}_k^{\text{dist}}(i)$ and symmetric adjacency $A_{\text{dist}} \in \{0, 1\}^{N \times N}$:
   $$A_{\text{dist}, ij} = \begin{cases} 1, & \text{if } j \in \mathcal{N}_k^{\text{dist}}(i) \text{ or } i \in \mathcal{N}_k^{\text{dist}}(j), \\ 0, & \text{otherwise.} \end{cases} \tag{S7}$$

3. **Consensus Intersection Graph ($G_{\text{comm}} = (V, E_{\text{comm}})$):** Retaining only edges verified by both molecular similarity and physical proximity gives:
   $$E_{\text{comm}} = E_{\text{sim}} \cap E_{\text{dist}}, \qquad A_{\text{comm}} = A_{\text{sim}} \odot A_{\text{dist}} \in \{0, 1\}^{N \times N} \tag{S8}$$
   where $\odot$ denotes the Hadamard (element-wise) product.

4. **Row-Stochastic Potts Spatial Operator ($A_{\text{norm}}$):** Adding self-loops $I_N \in \mathbb{R}^{N \times N}$ to $A_{\text{dist}}$ and row-normalizing yields:
   $$A_{\text{norm}} = D^{-1}(A_{\text{dist}} + I_N), \qquad D_{ii} = 1 + \sum_{j=1}^{N} A_{\text{dist}, ij} \tag{S9}$$
   where $D$ is the diagonal degree matrix and $\sum_j A_{\text{norm}, ij} = 1$ for every spot $i$.

---

### S1.3 Tri-Stream Dual-GCN Feature Extraction

For a generic graph adjacency matrix $A$ (with edge weights when applicable), let $\tilde{A} = A + I_N$ and $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$. The symmetrically normalized adjacency matrix and generic Graph Convolutional Network (GCN) layer are:
$$\hat{A} = \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}}, \qquad H^{(l+1)} = \sigma\left(\hat{A} H^{(l)} W^{(l)}\right) \tag{S10}$$
where $H^{(l)}$ is the node feature matrix at layer $l$ (with $H^{(0)}$ as the input matrix), $W^{(l)}$ is a learnable weight matrix, and $\sigma(\cdot)$ is an activation function.

DualGate-DEC processes the three graph views in parallel into a shared $d = 64$-dimensional latent space:
* **Stream 1 — RNA Expression Similarity ($3000 \to 512 \to 64$):**
  $$H_{\text{sim}} = \text{ReLU}\left(\hat{A}_{\text{sim}} X_{\text{RNA}} W_{\text{RNA1}}\right), \qquad Z_{\text{sim}} = \hat{A}_{\text{sim}} H_{\text{sim}} W_{\text{sim}} \tag{S11}$$
  where $W_{\text{RNA1}} \in \mathbb{R}^{3000 \times 512}$, $W_{\text{sim}} \in \mathbb{R}^{512 \times 64}$, $H_{\text{sim}} \in \mathbb{R}^{N \times 512}$, and $Z_{\text{sim}} \in \mathbb{R}^{N \times 64}$.
* **Stream 2 — RNA Spatial Distance ($3000 \to 512 \to 64$):**
  $$H_{\text{dist}} = \text{ReLU}\left(\hat{A}_{\text{dist}} X_{\text{RNA}} W_{\text{RNA2}}\right), \qquad Z_{\text{dist}} = \hat{A}_{\text{dist}} H_{\text{dist}} W_{\text{dist}} \tag{S12}$$
  where $W_{\text{RNA2}} \in \mathbb{R}^{3000 \times 512}$, $W_{\text{dist}} \in \mathbb{R}^{512 \times 64}$, $H_{\text{dist}} \in \mathbb{R}^{N \times 512}$, and $Z_{\text{dist}} \in \mathbb{R}^{N \times 64}$.
* **Stream 3 — Auxiliary Omics on Consensus Graph ($Q \to 64$):**
  $$Z_{\text{aux}} = \hat{A}_{\text{comm}} X_{\text{aux}} W_{\text{aux}} \tag{S13}$$
  where $W_{\text{aux}} \in \mathbb{R}^{Q \times 64}$ and $Z_{\text{aux}} \in \mathbb{R}^{N \times 64}$.

---

### S1.4 Hierarchical Spot-Adaptive Gated Attention Fusion

Following tri-stream GCN encoding ($k = 15$, $d = 64$), let $Z_{\text{sim}}, Z_{\text{dist}} \in \mathbb{R}^{N \times d}$ denote the RNA similarity and spatial-proximity embeddings, and let $Z_{\text{aux}} \in \mathbb{R}^{N \times d}$ denote the auxiliary omics embedding learned over $G_{\text{comm}} = G_{\text{sim}} \cap G_{\text{dist}}$.

**Level 1 (Intra-modality spatial–transcriptomic gating):** For each spot $i \in \{1, \dots, N\}$, the first `GatedAttentionFusion` module computes a feature-wise spatial boundary gate $g_{\text{spatial}, i} \in (0, 1)^d$ and refined transcriptomic embedding $z_{\text{fused}, i} \in \mathbb{R}^d$:
$$g_{\text{spatial}, i} = \sigma\left( W_{g1} [z_{\text{sim}, i} \parallel z_{\text{dist}, i}] + b_{g1} \right) \tag{S14}$$
$$\tilde{z}_{\text{fused}, i} = g_{\text{spatial}, i} \odot z_{\text{sim}, i} + (\mathbf{1} - g_{\text{spatial}, i}) \odot z_{\text{dist}, i} \tag{S15}$$
$$z_{\text{fused}, i} = W_{o1} \tilde{z}_{\text{fused}, i} + b_{o1} \tag{S16}$$
where $W_{g1} \in \mathbb{R}^{d \times 2d}$, $b_{g1} \in \mathbb{R}^d$, $W_{o1} \in \mathbb{R}^{d \times d}$, $b_{o1} \in \mathbb{R}^d$, $\sigma(u) = (1 + e^{-u})^{-1}$, and $\odot$ denotes the Hadamard product.

**Level 2 (Cross-omics modality gating):** Given $z_{\text{fused}, i}$ and $z_{\text{aux}, i}$, the second `GatedAttentionFusion` module computes the modality gate $g_{\text{modality}, i} \in (0, 1)^d$ and unified embedding $z_{\text{final}, i} \in \mathbb{R}^d$:
$$g_{\text{modality}, i} = \sigma\left( W_{g2} [z_{\text{fused}, i} \parallel z_{\text{aux}, i}] + b_{g2} \right) \tag{S17}$$
$$\tilde{z}_{\text{final}, i} = g_{\text{modality}, i} \odot z_{\text{fused}, i} + (\mathbf{1} - g_{\text{modality}, i}) \odot z_{\text{aux}, i} \tag{S18}$$
$$z_{\text{final}, i} = W_{o2} \tilde{z}_{\text{final}, i} + b_{o2} \tag{S19}$$
where $W_{g2} \in \mathbb{R}^{d \times 2d}$, $W_{o2} \in \mathbb{R}^{d \times d}$, and $b_{g2}, b_{o2} \in \mathbb{R}^d$. Stacking $z_{\text{final}, i}$ row-wise yields $Z_{\text{final}} \in \mathbb{R}^{N \times d}$. In both levels, the linear output projections ($W_{o1}, W_{o2}$) lift the gated convex blend $\tilde{z}_i$ beyond the coordinate-wise interval $[\min(a_{ic}, b_{ic}), \max(a_{ic}, b_{ic})]$ to allow cross-channel rotations, while static slide-wide averaging corresponds to the special case $W_g = \mathbf{0}$.

---

### S1.5 Decoupled Multi-Task Decoders and Collapse Prevention

All four reconstruction pathways share a $512$-dimensional hidden dictionary layer $(W_{\text{dec}1} \in \mathbb{R}^{512 \times d}, b_{\text{dec}1} \in \mathbb{R}^{512})$:
$$H_{\text{dec}}(Z) = \operatorname{ReLU}\left( Z W_{\text{dec}1}^T + \mathbf{1}_N b_{\text{dec}1}^T \right) \in \mathbb{R}^{N \times 512} \tag{S20}$$
Four linear output heads reconstruct the joint and stream-specific inputs:
$$\hat{X}_{\text{joint}} = H_{\text{dec}}(Z_{\text{final}}) W_{\text{dec}5}^T + \mathbf{1}_N b_{\text{dec}5}^T \in \mathbb{R}^{N \times (G + Q)} \tag{S21}$$
$$\hat{X}_{\text{sim}} = H_{\text{dec}}(Z_{\text{sim}}) W_{\text{dec}2}^T + \mathbf{1}_N b_{\text{dec}2}^T \in \mathbb{R}^{N \times G} \tag{S22}$$
$$\hat{X}_{\text{dist}} = H_{\text{dec}}(Z_{\text{dist}}) W_{\text{dec}2}^T + \mathbf{1}_N b_{\text{dec}2}^T \in \mathbb{R}^{N \times G} \tag{S23}$$
$$\hat{X}_{\text{aux}} = H_{\text{dec}}(Z_{\text{aux}}) W_{\text{dec}4}^T + \mathbf{1}_N b_{\text{dec}4}^T \in \mathbb{R}^{N \times Q} \tag{S24}$$
where $W_{\text{dec}5} \in \mathbb{R}^{(G + Q) \times 512}$, $W_{\text{dec}2} \in \mathbb{R}^{G \times 512}$, and $W_{\text{dec}4} \in \mathbb{R}^{Q \times 512}$ ($G = 3000$; $Q = 31$ for ADT, $Q = 50$ for ATAC). Because a single concatenated MSE loss scales the auxiliary error contribution by $\frac{Q}{G+Q}$ ($1.02\%$ for $Q=31$; $1.64\%$ for $Q=50$), transcriptomics dominates $98.36\%$–$98.98\%$ of the joint objective. Decoupling $\mathcal{L}_{\text{aux}}$ normalized by $(NQ)^{-1}$ restores $\mathcal{O}(1)$ per-feature feedback directly to $Z_{\text{aux}}$, while $\mathcal{L}_{\text{sim}}$ and $\mathcal{L}_{\text{dist}}$ prevent either RNA branch from collapsing.

---

### S1.6 Spatial Potts MRF Clustering Formulation

Given $Z = Z_{\text{final}} \in \mathbb{R}^{N \times d}$ and cluster prototypes $M = [\mu_1, \dots, \mu_K]^T \in \mathbb{R}^{K \times d}$, the general Student's $t$-kernel soft assignment and its $\alpha = 1.0$ Cauchy specialization are:
$$q_{ik} = \frac{\left( 1 + \frac{\|z_i - \mu_k\|_2^2}{\alpha} \right)^{-\frac{\alpha + 1}{2}}}{\sum_{k'=1}^K \left( 1 + \frac{\|z_i - \mu_{k'}\|_2^2}{\alpha} \right)^{-\frac{\alpha + 1}{2}} + 10^{-12}}, \qquad q_{ik}\big|_{\alpha=1.0} = \frac{\left( 1 + \|z_i - \mu_k\|_2^2 \right)^{-1}}{\sum_{k'=1}^K \left( 1 + \|z_i - \mu_{k'}\|_2^2 \right)^{-1} + 10^{-12}} \tag{S25}$$
The frequency-balanced DEC target matrix $P_{\text{dec}} \in \mathbb{R}^{N \times K}$ is:
$$p_{\text{dec}, ik} = \frac{q_{ik}^2 / f_k}{\sum_{k'=1}^K \left( q_{ik'}^2 / f_{k'} \right) + 10^{-12}}, \qquad f_k = \sum_{i=1}^N q_{ik} + 10^{-12} \tag{S26}$$

**Statistical-physics derivation of Potts MRF modulation:** Consider a $K$-state Potts MRF over discrete spot labels $s = (s_1, \dots, s_N) \in \{1, \dots, K\}^N$ on $G_{\text{dist}}$ with Hamiltonian:
$$H(s) = -\sum_{i=1}^N \sum_{j=1}^N J_{ij}\,\delta(s_i, s_j) - \sum_{i=1}^N h_i(s_i) \tag{S27}$$
where $\delta(\cdot, \cdot)$ is the Kronecker delta, $J_{ij} \ge 0$ is the spatial coupling strength, and $h_i(s_i)$ is unary latent evidence. Under the Gibbs distribution $P(s) \propto \exp(-H(s)/T)$, replacing neighbor indicators $\delta(s_j, k)$ by soft assignments $q_{jk}$, identifying $\exp(h_i(k)/T)$ with $p_{\text{dec}, ik}$, and setting $J_{ij}/T = \lambda_{\text{spatial}} A_{\text{norm}, ij}$ yields the mean-field posterior:
$$p_{\text{final}, ik} \propto p_{\text{dec}, ik} \exp\!\left( \lambda_{\text{spatial}} \sum_{j=1}^N A_{\text{norm}, ij} q_{jk} \right) \tag{S28}$$
Using the row-stochastic spatial operator $A_{\text{norm}}$ from **Eq. (S9)** (with $10^{-12} I_N$ for numerical stability):
$$A_{\text{norm}} = (D + 10^{-12} I_N)^{-1}(A_{\text{dist}} + I_N), \qquad C = A_{\text{norm}} Q_{\text{soft}}, \qquad C_{ik} = \sum_{j=1}^N A_{\text{norm}, ij} q_{jk} \tag{S29}$$
$$p_{\text{spatial}, ik} = p_{\text{dec}, ik} \exp\left( \lambda_{\text{spatial}} C_{ik} \right), \qquad p_{\text{final}, ik} = \frac{p_{\text{spatial}, ik}}{\sum_{k'=1}^K p_{\text{spatial}, ik'} + 10^{-12}} \tag{S30}$$
with $\lambda_{\text{spatial}} = 0.15$.

---

### S1.7 Complete Loss Terms and Stage-2 Attenuation

**Multi-task reconstruction losses:**
$$\mathcal{L}_{\text{rec}} = \frac{1}{N (G + Q)} \sum_{i=1}^N \sum_{j=1}^{G + Q} \left( [X_{\text{RNA}} \parallel X_{\text{aux}}]_{ij} - \hat{X}_{\text{joint}, ij} \right)^2 \tag{S31}$$
$$\mathcal{L}_{\text{sim}} = \frac{1}{N G} \sum_{i=1}^N \sum_{j=1}^{G} \left( X_{\text{RNA}, ij} - \hat{X}_{\text{sim}, ij} \right)^2, \qquad \mathcal{L}_{\text{dist}} = \frac{1}{N G} \sum_{i=1}^N \sum_{j=1}^{G} \left( X_{\text{RNA}, ij} - \hat{X}_{\text{dist}, ij} \right)^2 \tag{S32}$$
$$\mathcal{L}_{\text{aux}} = \frac{1}{N Q} \sum_{i=1}^N \sum_{k=1}^{Q} \left( X_{\text{aux}, ik} - \hat{X}_{\text{aux}, ik} \right)^2, \qquad \mathcal{L}_{\text{multi-rec}} = \mathcal{L}_{\text{rec}} + \mathcal{L}_{\text{sim}} + \mathcal{L}_{\text{dist}} + \mathcal{L}_{\text{aux}} \tag{S33}$$

**Spatial coherence and elastic-net regularization:** Using off-diagonal pairwise cosine similarities $S_{ij}$ on $Z_{\text{fused}}$ and unweighted binary adjacency $A_{\text{dist}}$:
$$S_{ij} = \frac{z_{\text{fused}, i}^T z_{\text{fused}, j}}{\|z_{\text{fused}, i}\|_2 \|z_{\text{fused}, j}\|_2 + 10^{-12}} \cdot (1 - \delta_{ij}), \qquad \tilde{S}_{ij} = \sigma(S_{ij}) \in (0, 1) \tag{S34}$$
$$\mathcal{L}_{\text{spatial}} = -\frac{1}{2 N^2} \sum_{i=1}^N \sum_{j=1}^N \left[ A_{\text{dist}, ij} \ln\left(\tilde{S}_{ij} + 10^{-10}\right) + (1 - A_{\text{dist}, ij}) \ln\left(1 - \tilde{S}_{ij} + 10^{-10}\right) \right] \tag{S35}$$
$$\mathcal{L}_{\text{reg}}(\Theta) = \lambda_{L_1} \sum_{\theta \in \Theta} |\theta| + \lambda_{L_2} \sum_{\theta \in \Theta} \theta^2, \qquad \lambda_{L_1} = 10^{-4},\ \lambda_{L_2} = 10^{-3} \tag{S36}$$

**Spatial Potts KL divergence and analytical gradients:**
$$\mathcal{L}_{\text{KL}}(Q_{\text{soft}} \parallel P_{\text{final}}) = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K p_{\text{final}, ik} \ln\left( \frac{p_{\text{final}, ik}}{q_{ik}} \right) \tag{S37}$$
Treating $P_{\text{final}}$ as fixed during each update, the gradients with respect to $z_i$ and $\mu_k$ are:
$$\frac{\partial \mathcal{L}_{\text{KL}}}{\partial z_i} = \frac{2}{N} \sum_{k=1}^K \left( 1 + \|z_i - \mu_k\|_2^2 \right)^{-1} \left( p_{\text{final}, ik} - q_{ik} \right) \left( z_i - \mu_k \right) \tag{S38}$$
$$\frac{\partial \mathcal{L}_{\text{KL}}}{\partial \mu_k} = -\frac{2}{N} \sum_{i=1}^N \left( 1 + \|z_i - \mu_k\|_2^2 \right)^{-1} \left( p_{\text{final}, ik} - q_{ik} \right) \left( z_i - \mu_k \right) \tag{S39}$$
Because $\frac{r}{1 + r^2} \le \frac{1}{2}$ for all $r = \|z_i - \mu_k\|_2 \ge 0$ and $\sum_k |p_{\text{final}, ik} - q_{ik}| \le 2$, the clustering gradients are strictly bounded:
$$\left\|\frac{\partial \mathcal{L}_{\text{KL}}}{\partial z_i}\right\|_2 \le \frac{1}{N} \sum_{k=1}^K \left| p_{\text{final}, ik} - q_{ik} \right| \le \frac{2}{N}, \qquad \left\|\nabla_Z \mathcal{L}_{\text{KL}}\right\|_F \le \frac{2}{\sqrt{N}} \tag{S40}$$
Accordingly, attenuating $\beta(t)$ from $\beta_{\text{pre}} = 25.0$ (Stage 1) to $\beta_{\text{ft}} = 5.0$ (Stage 2) lowers the reconstruction-to-clustering gradient ratio by $5\times$ ($80\%$), allowing $\lambda_{\text{dec}}\mathcal{L}_{\text{KL}}$ to sharpen spatial borders while reconstruction regularizes the biological manifold.

**Unified epoch-indexed objective ($t \in \{1, \dots, 180\}$):**
$$\mathcal{L}_{\text{total}}(t; \Theta) = \beta(t)\,\mathcal{L}_{\text{multi-rec}} + \gamma\,\mathcal{L}_{\text{spatial}} + \delta\,\mathcal{L}_{\text{reg}}(\Theta) + \mathbb{I}(t > 80)\,\lambda_{\text{dec}}\,\mathcal{L}_{\text{KL}}(Q_{\text{soft}} \parallel P_{\text{final}}) \tag{S41}$$

---

### S1.8 Peak Silhouette Bridge Protocol, Competition, and Training Algorithm

During Stage 1 ($1 \le t \le 80$), epoch-wise embeddings $Z^{(t)} = Z_{\text{final}}^{(t)}$ are clustered via $k$-means ($n_{\text{init}} = 10$) and scored by mean Silhouette Coefficient:
$$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}, \qquad \operatorname{Sil}^{(t)} = \frac{1}{N} \sum_{i=1}^N s(i), \qquad \Theta_1^* = \arg\max_{\Theta_1^{(t)},\, t \in \{1,\dots,80\}} \operatorname{Sil}^{(t)} \tag{S42}$$
After epoch $80$, the **Peak Silhouette Bridge Handover** executes:
$$\Theta_1 \leftarrow \Theta_1^*, \qquad Z_{\text{aligned}} = f_{\text{encoder}}\left(X_{\text{RNA}}, X_{\text{aux}}, G_{\text{sim}}, G_{\text{dist}}, G_{\text{comm}}; \Theta_1^*\right) \in \mathbb{R}^{N \times 64} \tag{S43}$$
$$\{\mu_1^*, \dots, \mu_K^*\} = \arg\min_{\{\mu_k\}_{k=1}^K} \sum_{i=1}^N \min_{k \in \{1, \dots, K\}} \|z_{\text{aligned}, i} - \mu_k\|_2^2, \qquad M \leftarrow [\mu_1^*, \dots, \mu_K^*]^T \tag{S44}$$
using $n_{\text{init}} = 20$ $k$-means restarts, followed by resetting Adam with $\eta_2 = 10^{-4}$.

During Stage 2 ($81 \le t \le 180$), $P_{\text{final}}$ is refreshed asynchronously every $5$ epochs inside `torch.no_grad()`:
$$P_{\text{final}}^{(t)} = \begin{cases} \operatorname{StopGradient}\left( \mathcal{F}_{\text{Potts}}(Q_{\text{soft}}^{(t)}, A_{\text{norm}}) \right), & \text{if } (t - 81) \equiv 0 \pmod{5} \\ P_{\text{final}}^{(t-1)}, & \text{otherwise} \end{cases} \tag{S45}$$
At every Stage 2 epoch, dual-cluster Silhouette competition compares DEC predictions $\hat{y}_{q, i}^{(t)} = \arg\max_k q_{ik}^{(t)}$ (requiring $|\{\hat{y}_{q, i}^{(t)}\}| \ge 2$) against latent $k$-means $\hat{y}_{\text{km}}^{(t)}$ ($n_{\text{init}} = 5$):
$$\operatorname{Sil}_q^{(t)} = \begin{cases} \operatorname{Silhouette}\left(Z^{(t)}, \hat{y}_q^{(t)}\right), & \text{if } \left|\left\{\hat{y}_{q, i}^{(t)}\right\}\right| \ge 2 \\ -1.0, & \text{otherwise} \end{cases}, \qquad \operatorname{Sil}^{(t)} = \max\left(\operatorname{Sil}_q^{(t)}, \operatorname{Sil}_{\text{km}}^{(t)}\right) \tag{S46}$$
Whenever $\operatorname{Sil}^{(t)} > \operatorname{Sil}_{\text{global\_best}}$ across all $180$ epochs, the global checkpoint $\Theta_{\text{best}}$ and denoised RNA reconstruction are saved and restored at convergence:
$$\Theta \leftarrow \Theta_{\text{best}}, \qquad \hat{X}_{\text{RNA}} = H_{\text{dec}}(Z_{\text{sim}}) W_{\text{dec}2}^T + \mathbf{1}_N b_{\text{dec}2}^T \tag{S47}$$

**Table S1.** Architecture specifications and two-stage optimization hyperparameters used across all DualGate-DEC experiments.

| Symbol | Description | Stage 1 ($t \in [1, 80]$) | Stage 2 ($t \in [81, 180]$) |
| :--- | :--- | :---: | :---: |
| $k$ | Neighbors for $G_{\text{sim}}, G_{\text{dist}}$ | $15$ | $15$ |
| $d$ | Latent embedding dimensionality | $64$ | $64$ |
| $d_{\text{dec}}$ | Shared decoder hidden dictionary dimension | $512$ | $512$ |
| $\beta(t)$ | Multi-task reconstruction loss weight | $25.0$ | $5.0$ |
| $\gamma$ | Spatial coherence regularization weight | $10.0$ | $10.0$ |
| $\delta$ | Parameter regularization weight | $1.0$ | $1.0$ |
| $\lambda_{L_1}, \lambda_{L_2}$ | $L_1$ and $L_2$ weight penalties | $10^{-4},\ 10^{-3}$ | $10^{-4},\ 10^{-3}$ |
| $\lambda_{\text{dec}}$ | Spatial Potts KL clustering weight | $0.0$ (dormant) | $1.0$ |
| $\lambda_{\text{spatial}}$ | Potts MRF neighborhood coupling strength | — | $0.15$ |
| $\alpha$ | Student's $t$-kernel degrees of freedom | — | $1.0$ |
| $p_{\text{update\_interval}}$ | Asynchronous target update interval (epochs) | — | $5$ |
| $\eta(t)$ | Adam optimizer learning rate | $10^{-3}$ | $10^{-4}$ |

**Algorithm S1.** Two-Stage Fusion, Decoupled Reconstruction, and Spatial Potts MRF Clustering (`DualGate-DEC`).

1. Compute row-stochastic spatial operator $A_{\text{norm}}$ via **Eq. (S9)** / **Eq. (S29)**.
2. **Stage 1 ($t = 1$ to $80$, Adam $\eta_1 = 10^{-3}$):** Encode $Z_{\text{sim}}, Z_{\text{dist}}, Z_{\text{aux}}$ (**Eqs. S11–S13**); fuse $Z_{\text{fused}}, Z_{\text{final}}$ (**Eqs. S14–S19**); decode $\hat{X}_{\text{joint}}, \hat{X}_{\text{sim}}, \hat{X}_{\text{dist}}, \hat{X}_{\text{aux}}$ (**Eqs. S20–S24**); minimize $\mathcal{L}_{\text{total}}(t; \Theta_1)$ with $\beta_{\text{pre}} = 25.0$ (**Eq. S41**); track $\operatorname{Sil}^{(t)}$ (**Eq. S42**) to update $\Theta_1^*$ and $\Theta_{\text{best}}$.
3. **Peak Silhouette Bridge Handover (after epoch $80$):** Rewind to $\Theta_1^*$, extract $Z_{\text{aligned}}$, initialize $M$ via $20$-restart $k$-means (**Eqs. S43–S44**), and reset Adam with $\eta_2 = 10^{-4}$.
4. **Stage 2 ($t = 81$ to $180$, Adam $\eta_2 = 10^{-4}$):** Refresh $P_{\text{final}}^{(t)}$ every $5$ epochs (**Eqs. S25–S30, S45**); minimize $\mathcal{L}_{\text{total}}(t; \Theta_2)$ with $\beta_{\text{ft}} = 5.0$ (**Eq. S41**); run dual-cluster Silhouette competition (**Eq. S46**) to update $\Theta_{\text{best}}$.
5. **Restore** $\Theta \leftarrow \Theta_{\text{best}}$ (**Eq. S47**) and return domain labels, unified embedding $Z_{\text{final}}$, denoised RNA $\hat{X}_{\text{RNA}}$, and attention gates $(g_{\text{spatial}}, g_{\text{modality}})$.

---

### S1.9 Quantitative Evaluation Metrics

1. **Adjusted Rand Index (ARI):** Let $n_{ij}$ denote the number of spots shared between true cluster $i$ and predicted cluster $j$, with marginals $a_i = \sum_j n_{ij}$ and $b_j = \sum_i n_{ij}$ across $N$ total spots. Defining $A_{\text{pair}} = \sum_i \binom{a_i}{2}$, $B_{\text{pair}} = \sum_j \binom{b_j}{2}$, and $C_{\text{pair}} = \binom{N}{2} = N(N-1)/2$:
   $$\operatorname{ARI} = \frac{\sum_{i,j}\binom{n_{ij}}{2} - A_{\text{pair}} B_{\text{pair}} / C_{\text{pair}}}{\frac{1}{2}(A_{\text{pair}} + B_{\text{pair}}) - A_{\text{pair}} B_{\text{pair}} / C_{\text{pair}}} \tag{S48}$$
   An ARI of $1$ indicates identical partitions, $0$ indicates chance-level agreement, and negative values indicate agreement below chance.

2. **Normalized Mutual Information (NMI):** Given predicted labels $Y$ and ground-truth labels $T$ with mutual information $\operatorname{MI}(T, Y)$ and Shannon entropies $H(T)$ and $H(Y)$:
   $$\operatorname{NMI}(T, Y) = \frac{2\,\operatorname{MI}(T, Y)}{H(T) + H(Y)} \tag{S49}$$
   NMI ranges from $0$ (no shared information) to $1$ (identical labelings).

3. **Adjusted Mutual Information (AMI):** Letting $E_{\mathrm{MI}} = \mathbb{E}[\operatorname{MI}(T, Y)]$ under a random-label baseline and $\bar{H} = [H(T) + H(Y)] / 2$:
   $$\operatorname{AMI}(T, Y) = \frac{\operatorname{MI}(T, Y) - E_{\mathrm{MI}}}{\bar{H} - E_{\mathrm{MI}}} \tag{S50}$$
   AMI equals $1$ for identical partitions and $\approx 0$ for chance-level agreement.

4. **Silhouette Coefficient (SC):** Computed on the final latent representation $Z_{\text{final}}$ (as well as during Stage 1/2 checkpoint selection), let $a(i)$ be spot $i$'s mean intra-cluster Euclidean distance and $b(i)$ be its minimum mean Euclidean distance to spots in any other cluster:
   $$\operatorname{SC} = \frac{1}{N} \sum_{i=1}^{N} \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \tag{S51}$$
   SC ranges from $-1$ to $1$, where higher values indicate tighter, better-separated clusters.

5. **Davies–Bouldin Index (DBI):** For $K$ clusters with mean intra-cluster distance $s_k$ to centroid $\mu_k$ and inter-centroid Euclidean distance $d(\mu_k, \mu_{k'})$:
   $$\operatorname{DBI} = \frac{1}{K} \sum_{k=1}^{K} \max_{k' \neq k} \left( \frac{s_k + s_{k'}}{d(\mu_k, \mu_{k'})} \right) \tag{S52}$$
   Lower DBI values indicate more compact and well-separated clusters.

**Table S2.** Summary of clustering evaluation metrics used to benchmark DualGate-DEC and baseline methods.

| Metric | Type | Score Range | Ground Truth Required | Higher Score | Lower Score |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **ARI** | External | $[-0.5, 1]$ | Yes | Better label agreement | Poorer agreement |
| **NMI** | External | $[0, 1]$ | Yes | More shared information | Less shared information |
| **AMI** | External | $\le 1$ | Yes | Better chance-adjusted agreement | Closer to or below chance |
| **SC** | Internal | $[-1, 1]$ | No | More compact and separated clusters | More overlap between clusters |
| **DBI** | Internal | $[0, \infty)$ | No | Poorer cluster separation | Better compactness and separation |

---

