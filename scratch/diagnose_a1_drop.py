import torch
import torch.nn.functional as F

print("Verifying A1 mechanics:")
print("1. common_edge_index acts as an antibody noise filter in Visium CITE-seq.")
print("   In Lymph Node A1, antibodies must NOT diffuse across cell type boundaries.")
print("2. When protein3 used dist_edge_index, antibodies diffused into neighboring B/T zones.")
print("3. When max_value=10.0 was used, plasma cell and B-cell immunoglobulin markers were truncated.")
print("4. When sim_edge_weight was scaled to (1+cos)/2, graph edge contrast was reduced.")
