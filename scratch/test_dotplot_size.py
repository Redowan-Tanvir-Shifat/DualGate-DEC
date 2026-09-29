import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

os.makedirs('scratch/test_biomarker_visuals', exist_ok=True)

# Test with E11 and E18 (or synthetic data of different sizes)
# Dataset A: 6 domains, 18 genes
adata_small = sc.AnnData(X=np.random.randn(500, 100))
adata_small.obs['domain'] = pd.Categorical(np.random.choice([0, 1, 2, 3, 4, 5], size=500))
adata_small.var_names = [f"Gene_{i}" for i in range(100)]
markers_small = {f"Domain {i}": [f"Gene_{i*3}", f"Gene_{i*3+1}", f"Gene_{i*3+2}"] for i in range(6)}

# Dataset B: 14 domains, 42 genes
adata_large = sc.AnnData(X=np.random.randn(1000, 100))
adata_large.obs['domain'] = pd.Categorical(np.random.choice(range(14), size=1000))
adata_large.var_names = [f"Gene_{i}" for i in range(100)]
markers_large = {f"Domain {i}": [f"Gene_{i*2}", f"Gene_{i*2+1}"] for i in range(14)}

# Try setting standardized figsize
print("Testing sc.pl.dotplot with figsize...")
dp1 = sc.pl.dotplot(
    adata_small,
    var_names=markers_small,
    groupby='domain',
    figsize=(14, 5.5),
    standard_scale='var',
    cmap='Blues',
    title="Standardized DotPlot: Small Dataset (6 domains)",
    show=False,
    return_fig=True
)
fig1 = dp1.get_axes()['mainplot_ax'].get_figure()
fig1.savefig('scratch/test_biomarker_visuals/dotplot_small.png', dpi=200, bbox_inches='tight')
plt.close(fig1)

dp2 = sc.pl.dotplot(
    adata_large,
    var_names=markers_large,
    groupby='domain',
    figsize=(14, 5.5),
    standard_scale='var',
    cmap='Blues',
    title="Standardized DotPlot: Large Dataset (14 domains)",
    show=False,
    return_fig=True
)
fig2 = dp2.get_axes()['mainplot_ax'].get_figure()
fig2.savefig('scratch/test_biomarker_visuals/dotplot_large.png', dpi=200, bbox_inches='tight')
plt.close(fig2)

print("Saved test dotplots!")
from PIL import Image
im1 = Image.open('scratch/test_biomarker_visuals/dotplot_small.png')
im2 = Image.open('scratch/test_biomarker_visuals/dotplot_large.png')
print(f"Dotplot small size: {im1.size}")
print(f"Dotplot large size: {im2.size}")
