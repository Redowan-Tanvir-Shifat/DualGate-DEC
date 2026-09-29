import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Simulate dataset with:
# 1. Duplicated var_names
# 2. A singleton group (1 spot in group '7')
adata = sc.datasets.blobs(n_variables=30, n_centers=4, n_observations=80)
# Create duplicated var_names
genes = list(adata.var_names)
genes[0] = genes[1] # duplicate gene name!
adata.var_names = genes

# Create a singleton group
domains = [f"Domain_{i}" for i in adata.obs['blobs']]
domains[0] = "Domain_singleton" # only 1 spot!
adata.obs['domain'] = pd.Categorical(domains)

print(f"Initial var_names unique? {adata.var_names.is_unique}")
print(f"Domain counts:\n{adata.obs['domain'].value_counts()}")

# NOW APPLY OUR ROBUST FIX:
# 1. Make var names unique
adata.var_names_make_unique()
print(f"\nAfter make_unique, var_names unique? {adata.var_names.is_unique}")

# 2. Filter tiny groups (< 3 spots)
domain_counts = adata.obs['domain'].value_counts()
valid_domains = domain_counts[domain_counts >= 3].index.tolist()
print(f"Valid domains with >= 3 spots: {valid_domains}")

# 3. Compute Wilcoxon differential expression on valid domains ONLY
sc.tl.rank_genes_groups(
    adata,
    groupby='domain',
    groups=valid_domains,
    method='wilcoxon',
    pts=True
)
marker_df = sc.get.rank_genes_groups_df(adata, group=None)
print(f"Wilcoxon computed successfully! Marker rows: {len(marker_df)}")

# 4. Create formatted DataFrame
summary_rows = []
unique_groups = sorted(marker_df['group'].unique())
top_markers_dict = {}
for grp in unique_groups:
    sub = marker_df[marker_df['group'] == grp].head(5)
    n_spots = int((adata.obs['domain'] == grp).sum())
    pct_spots = (n_spots / adata.n_obs) * 100.0
    row_dict = {
        'Spatial Domain': grp,
        'Spots (Count / %)': f"{n_spots} ({pct_spots:.1f}%)"
    }
    for rank, (_, row) in enumerate(sub.iterrows(), 1):
        row_dict[f"Marker {rank}"] = f"{row['names']} (Z={row['scores']:.1f})"
    summary_rows.append(row_dict)
    top_markers_dict[grp] = sub['names'].head(3).tolist()

df_summary = pd.DataFrame(summary_rows)
print("\nFormatted DataFrame:")
print(df_summary.to_string(index=False))

# 5. Render DotPlot
dp = sc.pl.dotplot(
    adata,
    var_names=top_markers_dict,
    groupby='domain',
    standard_scale='var',
    cmap='Blues',
    title="Test Robust DotPlot",
    show=False,
    return_fig=True
)
fig_dot = dp.get_axes()['mainplot_ax'].get_figure()
fig_dot.savefig('scratch/test_robust_dotplot.png', dpi=150, bbox_inches='tight')
print("\n[SUCCESS] DotPlot rendered and saved without any error!")
