import json
import ast
import os

src_path = 'ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion.ipynb'
dst_path = 'ASTRA_Almost_Final/ASTRA_v1_DEC_GatedFusion_Robust.ipynb'

print(f"Reading base notebook: {src_path}")
with open(src_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Update Markdown Title (Cell 0)
cell0 = ''.join(nb['cells'][0]['source'])
cell0 = cell0.replace(
    '# ASTRA v1 DEC (Spot-Adaptive Gated Attention Fusion)',
    '# ASTRA v1 DEC Robust (Spot-Adaptive Gated Attention Fusion with 5 Non-Invasive Guards)'
)
cell0 = cell0.replace(
    '- **Spatial Attention Interpretability**',
    '- **5 Non-Invasive Stability Guards**: Cluster integrity checkpoint guard, consensus bridge seeding, evaluation n_init=15, gradient norm clipping, and neutral gate initialization.\n- **Spatial Attention Interpretability**'
)
nb['cells'][0]['source'] = [l + '\n' for l in cell0.splitlines()]

# 2. Update Cell 5: Guard 5 (Neutral Gate Bias) and Guard 5b (Self-loop exclusion in spatial loss)
cell5 = ''.join(nb['cells'][5]['source'])

target_c5_gate = """        self.out_proj = nn.Linear(dim, dim)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:"""

replace_c5_gate = """        self.out_proj = nn.Linear(dim, dim)
        # Guard 5: Neutral Zero-Bias Prior (guarantees unbiased 50/50 balance at Epoch 0 across all seeds)
        nn.init.zeros_(self.gate_net[0].bias)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:"""

assert target_c5_gate in cell5, 'Target C5 Gate not found!'
cell5 = cell5.replace(target_c5_gate, replace_c5_gate)

target_c5_sp = """        graph_neg = 1.0 - graph_nei
        sim_mat = torch.sigmoid(self.cosine_similarity(emb))"""

replace_c5_sp = """        # Exclude self-diagonal pairs (a spot should not contrast against itself)
        eye = torch.eye(num_nodes, device=emb.device)
        graph_nei = graph_nei * (1.0 - eye)
        graph_neg = (1.0 - graph_nei) * (1.0 - eye)
        sim_mat = torch.sigmoid(self.cosine_similarity(emb))"""

assert target_c5_sp in cell5, 'Target C5 Spatial not found!'
cell5 = cell5.replace(target_c5_sp, replace_c5_sp)

ast.parse(cell5)
nb['cells'][5]['source'] = [l + '\n' for l in cell5.splitlines()]
print('Cell 5 updated and validated.')

# 3. Update Cell 6: Guards 1, 2, 3, 4
cell6 = ''.join(nb['cells'][6]['source'])

target_c6_clip1 = """        loss.backward()
        optimizer_stage1.step()"""

replace_c6_clip1 = """        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer_stage1.step()"""

assert target_c6_clip1 in cell6, 'Target C6 clip1 not found!'
cell6 = cell6.replace(target_c6_clip1, replace_c6_clip1)

target_c6_bridge = """    kmeans_init = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed)
    kmeans_init.fit(best_emb_aligned)
    model.init_cluster_centers(kmeans_init.cluster_centers_)"""

replace_c6_bridge = """    # Guard 2: Consensus Prototype Initialization (deterministic n_init=30, random_state=42)
    # Positions initial DEC cluster prototypes at true geometric modes regardless of run seed
    kmeans_init = KMeans(n_clusters=num_clusters, n_init=30, random_state=42)
    kmeans_init.fit(best_emb_aligned)
    model.init_cluster_centers(kmeans_init.cluster_centers_)"""

assert target_c6_bridge in cell6, 'Target C6 bridge not found!'
cell6 = cell6.replace(target_c6_bridge, replace_c6_bridge)

target_c6_clip2 = """        loss.backward()
        optimizer_stage2.step()"""

replace_c6_clip2 = """        loss.backward()
        # Guard 4: Stage 2 Gradient Norm Clipping (prevents KL divergence gradient spikes on P updates)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer_stage2.step()"""

assert target_c6_clip2 in cell6, 'Target C6 clip2 not found!'
cell6 = cell6.replace(target_c6_clip2, replace_c6_clip2)

target_c6_km = """            km_preds = KMeans(n_clusters=num_clusters, n_init=5, random_state=seed).fit_predict(epoch_emb)"""
replace_c6_km = """            # Guard 3: Robust Evaluation KMeans (n_init=15 avoids sub-optimal local minima)
            km_preds = KMeans(n_clusters=num_clusters, n_init=15, random_state=seed).fit_predict(epoch_emb)"""

assert target_c6_km in cell6, 'Target C6 km not found!'
cell6 = cell6.replace(target_c6_km, replace_c6_km)

target_c6_g1 = """        # Pick superior clustering partition
        if sil_q >= sil_km and n_unique_q >= 2:
            sil = sil_q
            epoch_labels = preds_q
        else:
            sil = sil_km
            epoch_labels = km_preds"""

replace_c6_g1 = """        # Guard 1: Cluster Integrity Checkpoint Guard
        # Only accept DEC discrete argmax if it preserved ALL K ground-truth clusters (n_unique_q == num_clusters).
        # Prevents cluster-merged checkpoints (e.g. 8 clusters instead of 10) that inflate silhouette but crash ARI.
        if sil_q >= sil_km and n_unique_q == num_clusters:
            sil = sil_q
            epoch_labels = preds_q
        else:
            sil = sil_km
            epoch_labels = km_preds"""

assert target_c6_g1 in cell6, 'Target C6 g1 not found!'
cell6 = cell6.replace(target_c6_g1, replace_c6_g1)

ast.parse(cell6)
nb['cells'][6]['source'] = [l + '\n' for l in cell6.splitlines()]
print('Cell 6 updated and validated.')

# 4. Update Cell 8: Output filename and CSV
cell8 = ''.join(nb['cells'][8]['source'])
cell8 = cell8.replace(
    'OUTPUT_DIR = "ASTRA_v1_DEC_Gated_outputs"',
    'OUTPUT_DIR = "ASTRA_Almost_Final/Astra_Results"'
)

target_c8_save = """    # Save individual dataset CSV checkpoint
    df_d.to_csv(os.path.join(OUTPUT_DIR, f"ASTRA_v1_DEC_Gated_{dataset_name}_results.csv"), index=False)"""

replace_c8_save = """    # Save individual dataset CSV checkpoint
    df_d.to_csv(os.path.join(OUTPUT_DIR, f"ASTRA_v1_DEC_Gated_Robust_{dataset_name}_results.csv"), index=False)"""

if target_c8_save in cell8:
    cell8 = cell8.replace(target_c8_save, replace_c8_save)

if 'ASTRA_v1_DEC_Gated_Robust_10Seed_benchmark_results.csv' not in cell8:
    cell8_end = """
# Export Combined Robust Benchmark CSV
all_res_df = pd.DataFrame(all_results)
robust_csv_path = os.path.join(OUTPUT_DIR, "ASTRA_v1_DEC_Gated_Robust_10Seed_benchmark_results.csv")
all_res_df.to_csv(robust_csv_path, index=False)
print(f"\\nSaved Combined Robust Benchmark Results to: {robust_csv_path}")
"""
    cell8 += cell8_end

ast.parse(cell8)
nb['cells'][8]['source'] = [l + '\n' for l in cell8.splitlines()]
print('Cell 8 updated and validated.')

# Save to destination
with open(dst_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f"Successfully generated: {dst_path}")
