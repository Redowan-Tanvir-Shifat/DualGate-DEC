## 1. Overall Performance: Macro-Average Across All 6 Datasets

### Table 1: Macro-Average Performance Across All 6 Datasets (Mean ± SD)

Reports the **Mean ± SD across all 6 benchmark datasets** for each ablation configuration. Best scores are highlighted in **bold**.

| Ablation Configuration | ARI ↑ | NMI ↑ | AMI ↑ | Sil ↑ | DBI ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model (Proposed)** | **0.4001 ± 0.1131** | 0.4952 ± 0.0905 | 0.4887 ± 0.0901 | 0.2748 ± 0.0702 | 1.2074 ± 0.2844 |
| **1-Layer Encoder** | 0.3848 ± 0.1328 | 0.4938 ± 0.0995 | 0.4875 ± 0.0992 | 0.2726 ± 0.0669 | 1.2721 ± 0.3018 |
| **w/o DEC (Peak-Silhouette K-Means)** | 0.3912 ± 0.1160 | 0.4904 ± 0.0924 | 0.4840 ± 0.0920 | 0.2338 ± 0.0573 | 1.3597 ± 0.3055 |
| **w/o DEC (After Training Mclust)** | 0.3620 ± 0.1078 | 0.4860 ± 0.0938 | 0.4797 ± 0.0936 | 0.1850 ± 0.0666 | 1.7123 ± 0.5183 |
| **w/o Gated Fusion (Linear Concatenation)** | 0.3895 ± 0.1330 | **0.4997 ± 0.1014** | **0.4935 ± 0.1011** | 0.2343 ± 0.0575 | 1.4235 ± 0.3410 |
| **w/o L1/L2 Regularization** | 0.3692 ± 0.1197 | 0.4811 ± 0.0909 | 0.4748 ± 0.0902 | 0.1968 ± 0.0439 | 1.6956 ± 0.4720 |
| **w/o Reconstruction Loss** | 0.3164 ± 0.0957 | 0.4434 ± 0.0812 | 0.4366 ± 0.0807 | 0.2015 ± 0.0482 | 1.5737 ± 0.3818 |
| **w/o Spatial Regularization** | 0.3435 ± 0.1468 | 0.4695 ± 0.1082 | 0.4630 ± 0.1080 | **0.2915 ± 0.0836** | **1.1901 ± 0.3039** |

---

## 2. Tissue-Specific Performance Breakdown

### Table 2: Human Lymph Node Performance (Mean ± SD Across 2 Datasets)

Evaluated on `10x_human_lymph_node_A1` and `10x_human_lymph_node_D1`. SD represents cross-dataset variation ($N=2$).

| Ablation Configuration | ARI ↑ | NMI ↑ | AMI ↑ | Sil ↑ | DBI ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model (Proposed)** | **0.3347 ± 0.0018** | **0.4018 ± 0.0248** | **0.3971 ± 0.0257** | 0.3528 ± 0.0245 | 0.8907 ± 0.0314 |
| **1-Layer Encoder** | 0.2883 ± 0.0401 | 0.3916 ± 0.0336 | 0.3870 ± 0.0344 | 0.3435 ± 0.0376 | 0.9276 ± 0.0405 |
| **w/o DEC (Peak-Silhouette K-Means)** | 0.3218 ± 0.0054 | 0.3970 ± 0.0211 | 0.3922 ± 0.0218 | 0.2941 ± 0.0386 | 1.0221 ± 0.0585 |
| **w/o DEC (After Training Mclust)** | 0.3150 ± 0.0127 | 0.3907 ± 0.0263 | 0.3860 ± 0.0270 | 0.2585 ± 0.0445 | 1.1026 ± 0.1203 |
| **w/o Gated Fusion (Linear Concatenation)** | 0.2949 ± 0.0379 | 0.3906 ± 0.0294 | 0.3859 ± 0.0303 | 0.2943 ± 0.0438 | 1.0388 ± 0.0893 |
| **w/o L1/L2 Regularization** | 0.2911 ± 0.0315 | 0.3864 ± 0.0310 | 0.3820 ± 0.0319 | 0.2254 ± 0.0262 | 1.2365 ± 0.0604 |
| **w/o Reconstruction Loss** | 0.2753 ± 0.0146 | 0.3676 ± 0.0029 | 0.3629 ± 0.0037 | 0.2367 ± 0.0718 | 1.1583 ± 0.2138 |
| **w/o Spatial Regularization** | 0.2325 ± 0.0382 | 0.3639 ± 0.0409 | 0.3591 ± 0.0419 | **0.3876 ± 0.0172** | **0.8483 ± 0.0105** |

---

### Table 3: Mouse Brain Performance (Mean ± SD Across 4 Datasets)

Evaluated on `Mouse_Brain_E11_S1`, `Mouse_Brain_E13_S1`, `Mouse_Brain_E15_S1`, and `Mouse_Brain_E18_S1`. SD represents cross-dataset variation ($N=4$).

| Ablation Configuration | ARI ↑ | NMI ↑ | AMI ↑ | Sil ↑ | DBI ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Model (Proposed)** | 0.4327 ± 0.1306 | 0.5418 ± 0.0689 | 0.5346 ± 0.0701 | 0.2359 ± 0.0441 | 1.3657 ± 0.1848 |
| **1-Layer Encoder** | 0.4330 ± 0.1399 | 0.5448 ± 0.0755 | 0.5378 ± 0.0768 | 0.2371 ± 0.0442 | 1.4443 ± 0.1806 |
| **w/o DEC (Peak-Silhouette K-Means)** | 0.4259 ± 0.1327 | 0.5372 ± 0.0731 | 0.5299 ± 0.0744 | 0.2036 ± 0.0366 | 1.5285 ± 0.2011 |
| **w/o DEC (After Training Mclust)** | 0.3856 ± 0.1307 | 0.5337 ± 0.0732 | 0.5265 ± 0.0747 | 0.1483 ± 0.0364 | 2.0171 ± 0.2668 |
| **w/o Gated Fusion (Linear Concatenation)** | **0.4367 ± 0.1416** | **0.5542 ± 0.0702** | **0.5474 ± 0.0716** | 0.2043 ± 0.0356 | 1.6159 ± 0.2076 |
| **w/o L1/L2 Regularization** | 0.4083 ± 0.1320 | 0.5285 ± 0.0670 | 0.5212 ± 0.0679 | 0.1824 ± 0.0464 | 1.9252 ± 0.3991 |
| **w/o Reconstruction Loss** | 0.3369 ± 0.1162 | 0.4813 ± 0.0723 | 0.4734 ± 0.0736 | 0.1839 ± 0.0302 | 1.7814 ± 0.2348 |
| **w/o Spatial Regularization** | 0.3991 ± 0.1519 | 0.5223 ± 0.0884 | 0.5150 ± 0.0899 | **0.2434 ± 0.0480** | **1.3610 ± 0.1926** |
