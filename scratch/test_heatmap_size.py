import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PIL import Image

def test_heatmap(n_gt, n_dom, fname):
    gt_names = [f"Layer {i}" for i in range(n_gt)]
    dom_names = sorted(list(range(n_dom))) # numerically sorted!
    
    ct = pd.DataFrame(
        np.random.uniform(0, 100, size=(n_gt, n_dom)),
        index=gt_names,
        columns=dom_names
    )
    
    fig, ax = plt.subplots(figsize=(13, 7))
    im = ax.imshow(ct.values, cmap='YlGnBu', aspect='auto', vmin=0, vmax=100)
    
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels([f"Domain {c}" for c in ct.columns], rotation=35, ha='right', fontsize=10)
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index, fontsize=10)
    ax.set_xlabel("DualGate-DEC Discovered Domains", fontweight='bold', fontsize=11)
    ax.set_ylabel("Ground Truth Manual Annotations", fontweight='bold', fontsize=11)
    ax.set_title(f"Test Dataset ({n_gt} GT x {n_dom} Domains)\nAnatomical Layer Concordance Heatmap (%)", fontweight='bold', fontsize=12)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.08)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Layer Overlap Concordance (%)", fontsize=10)

    for r in range(ct.shape[0]):
        for c in range(ct.shape[1]):
            val = ct.values[r, c]
            if val >= 10.0:
                ax.text(c, r, f"{val:.1f}%", ha='center', va='center',
                        color='white' if val > 55 else 'black',
                        fontsize=8.5 if n_dom > 10 else 9.5, fontweight='bold')

    plt.tight_layout()
    plt.savefig(fname, dpi=200, bbox_inches='tight')
    plt.close()

test_heatmap(7, 8, 'scratch/test_biomarker_visuals/heatmap_small.png')
test_heatmap(14, 14, 'scratch/test_biomarker_visuals/heatmap_large.png')

im1 = Image.open('scratch/test_biomarker_visuals/heatmap_small.png')
im2 = Image.open('scratch/test_biomarker_visuals/heatmap_large.png')
print(f"Heatmap small size: {im1.size}")
print(f"Heatmap large size: {im2.size}")
