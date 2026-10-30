# Cell 7: Clustering & Two-Stage Training Engine (DualGate-DEC): DualGate-DEC (180 Epochs)
def mclust_R(adata_or_embeddings, num_cluster, modelNames='EEE', use_pca=True, n_comps=20, random_seed=42):
    np.random.seed(random_seed)
    if init_r_mclust():
        try:
            import rpy2.robjects as robjects
            from rpy2.robjects import pandas2ri, default_converter
            from rpy2.robjects.conversion import localconverter
            robjects.r.library("mclust")
            robjects.r["set.seed"](random_seed)
            rmclust = robjects.r["Mclust"]

            X = np.array(adata_or_embeddings, dtype=np.float64)
            if use_pca and X.shape[1] > n_comps:
                comps = min(n_comps, X.shape[1], X.shape[0] - 1)
                pca_model = PCA(n_components=comps, random_state=random_seed)
                X = pca_model.fit_transform(X)

            df = pd.DataFrame(X, columns=[f"PC{i+1}" for i in range(X.shape[1])])
            subset_size = min(300, X.shape[0])
            subset_indices = robjects.IntVector(list(np.random.choice(range(1, X.shape[0] + 1), subset_size, replace=False)))
            init_list = robjects.ListVector({'subset': subset_indices})

            res = None
            with localconverter(default_converter + pandas2ri.converter):
                try:
                    res = rmclust(df, G=num_cluster, modelNames=modelNames, initialization=init_list)
                except Exception:
                    res = rmclust(df, G=num_cluster)

            if res is not None and hasattr(res, 'names') and 'classification' in res.names:
                return np.array(res['classification']).astype(int)
        except Exception as e:
            print(f"[Notice] mclust fallback ({e}). Using KMeans.")
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_cluster, n_init=10, random_state=random_seed).fit_predict(adata_or_embeddings)

def cluster_embeddings(embeddings, num_clusters, method='kmeans', random_seed=42):
    if method == 'mclust':
        return mclust_R(embeddings, num_cluster=num_clusters, random_seed=random_seed)
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=num_clusters, n_init=10, random_state=random_seed).fit_predict(embeddings)

def train_DualGate_DEC(
    model: DualGate_DEC,
    data: DualGraphData,
    spatial_adj_norm: torch.Tensor,
    pretrain_epochs: int = 250,
    finetune_epochs: int = 150,
    lr: float = 1e-3,
    num_clusters: int = 10,
    tool: str = 'kmeans',
    seed: int = 42,
    p_update_interval: int = 5
):
    """
    Calibrated Two-Stage Training Protocol with Gated Attention Fusion: DualGate-DEC (180 Total Epochs: 80 Pre-train + 100 Potts DEC):
      - Stage 1 (Epochs 1-250): Multimodal Representation Pre-training with Gated Fusion
      - Bridge Transition: Restores model weights to peak Stage-1 state_dict and seeds DEC prototypes
      - Stage 2 (Epochs 251-400): Spatial Potts Consensus DEC Fine-Tuning with periodic target freezing
      - Returns overall best checkpoint across ALL 400 epochs along with learned attention gates.
    """
    optimizer_stage1 = torch.optim.Adam(model.parameters(), lr=lr)

    best_sil = -1.0
    best_epoch = -1
    best_stage = "Pre-train"
    best_embeddings = None
    best_labels = None
    best_imputed_rna = None
    best_gates = None
    best_model_state_overall = None

    best_sil_stage1 = -1.0
    best_epoch_stage1 = -1
    best_model_state_stage1 = None
    best_embeddings_stage1 = None

    history = {
        'total_loss': [],
        'recon_loss': [],
        'spatial_loss': [],
        'kl_loss': [],
        'silhouette': []
    }

    # =========================================================================
    # STAGE 1: Representation Pre-training (Epochs 1 to 250)
    # =========================================================================
    print(f"\n{'='*75}\n[Stage 1/2] Gated Fusion Pre-training ({pretrain_epochs} Epochs | {tool})\n{'='*75}")
    for epoch in range(pretrain_epochs):
        model.train()
        optimizer_stage1.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, g_sp, g_mod = model(data, compute_dec=False)
        loss, l_rec, l_sp, _ = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, stage=1)
        loss.backward()
        optimizer_stage1.step()

        # Evaluation mode
        model.eval()
        with torch.no_grad():
            sim_z_eval, dist_z_eval, fused_z_eval, fused_pro_eval, pro_eval, g_sp_eval, g_mod_eval = model(data, compute_dec=False)
            epoch_emb = fused_pro_eval.cpu().numpy()

        epoch_labels = cluster_embeddings(epoch_emb, num_clusters, method=tool, random_seed=seed)
        try:
            sil = float(silhouette_score(epoch_emb, epoch_labels))
        except Exception:
            sil = -1.0

        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['kl_loss'].append(0.0)
        history['silhouette'].append(sil)

        if sil > best_sil:
            best_sil = sil
            best_epoch = epoch + 1
            best_stage = "Pre-train"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()
            best_gates = (g_sp_eval.cpu().numpy(), g_mod_eval.cpu().numpy())
            best_model_state_overall = copy.deepcopy(model.state_dict())
            with torch.no_grad():
                best_imputed_rna = model.gcn.reconstruct_rna(sim_z_eval).cpu().numpy()

        if sil > best_sil_stage1:
            best_sil_stage1 = sil
            best_epoch_stage1 = epoch + 1
            best_model_state_stage1 = copy.deepcopy(model.state_dict())
            best_embeddings_stage1 = epoch_emb.copy()

        if (epoch + 1) % 10 == 0:
            print(f"Pretrain Ep {epoch+1:3d}/{pretrain_epochs} | Loss: {loss.item():.4f} | Recon: {l_rec.item():.4f} | Sil: {sil:.4f} (Best: {best_sil:.4f} @ Ep {best_epoch})")

    # =========================================================================
    # BRIDGE: Restore Peak Stage-1 Weights & Seed Aligned DEC Prototypes
    # =========================================================================
    print(f"\n[Bridge Transition] Restoring peak Stage-1 model weights (Sil = {best_sil_stage1:.4f} @ Ep {best_epoch_stage1})...")
    if best_model_state_stage1 is not None:
        model.load_state_dict(best_model_state_stage1)

    model.eval()
    with torch.no_grad():
        _, _, _, fused_pro_best, _, _, _ = model(data, compute_dec=False)
        best_emb_aligned = fused_pro_best.cpu().numpy()

    kmeans_init = KMeans(n_clusters=num_clusters, n_init=20, random_state=seed)
    kmeans_init.fit(best_emb_aligned)
    model.init_cluster_centers(kmeans_init.cluster_centers_)
    print("DEC Cluster Prototypes successfully initialized in aligned latent space!")

    # =========================================================================
    # STAGE 2: Spatial Potts Consensus DEC Fine-Tuning (Epochs 251 to 400)
    # =========================================================================
    lr_stage2 = lr * 0.1  # Dedicated gentle fine-tuning rate (1e-4)
    optimizer_stage2 = torch.optim.Adam(model.parameters(), lr=lr_stage2)
    p_target = None

    print(f"\n{'='*75}\n[Stage 2/2] Gated Spatial Potts Consensus DEC Fine-Tuning ({finetune_epochs} Epochs | lr={lr_stage2:.1e})\n{'='*75}")
    for epoch in range(finetune_epochs):
        curr_epoch = pretrain_epochs + epoch + 1
        model.train()

        # Periodic target distribution update (T=5)
        if epoch % p_update_interval == 0 or p_target is None:
            with torch.no_grad():
                _, _, _, f_pro_curr, _, _, _ = model(data, compute_dec=False)
                q_curr = model.dec.compute_q(f_pro_curr)
                p_target = model.dec.compute_spatial_target_p(q_curr, spatial_adj_norm)

        optimizer_stage2.zero_grad()
        sim_z, dist_z, fused_z, fused_pro, pro, q, kl_loss, g_sp, g_mod = model(data, compute_dec=True, p_target=p_target)
        loss, l_rec, l_sp, kl_val = model.compute_losses(data, sim_z, dist_z, fused_z, fused_pro, pro, kl_loss=kl_loss, stage=2)
        loss.backward()
        optimizer_stage2.step()

        # Direct GPU DEC Evaluation
        model.eval()
        with torch.no_grad():
            sim_z_eval, dist_z_eval, fused_z_eval, fused_pro_eval, pro_eval, g_sp_eval, g_mod_eval = model(data, compute_dec=False)
            q_eval = model.dec.compute_q(fused_pro_eval)
            epoch_emb = fused_pro_eval.cpu().numpy()
            preds_q = q_eval.argmax(dim=1).cpu().numpy()

        n_unique_q = len(np.unique(preds_q))
        if n_unique_q >= 2:
            try:
                sil_q = float(silhouette_score(epoch_emb, preds_q))
            except Exception:
                sil_q = -1.0
        else:
            sil_q = -1.0

        try:
            km_preds = KMeans(n_clusters=num_clusters, n_init=5, random_state=seed).fit_predict(epoch_emb)
            sil_km = float(silhouette_score(epoch_emb, km_preds))
        except Exception:
            sil_km = -1.0

        # Pick superior clustering partition
        if sil_q >= sil_km and n_unique_q >= 2:
            sil = sil_q
            epoch_labels = preds_q
        else:
            sil = sil_km
            epoch_labels = km_preds

        history['total_loss'].append(loss.item())
        history['recon_loss'].append(l_rec.item())
        history['spatial_loss'].append(l_sp.item())
        history['kl_loss'].append(kl_val)
        history['silhouette'].append(sil)

        if sil > best_sil:
            best_sil = sil
            best_epoch = curr_epoch
            best_stage = "DEC-Potts"
            best_embeddings = epoch_emb.copy()
            best_labels = epoch_labels.copy()
            best_gates = (g_sp_eval.cpu().numpy(), g_mod_eval.cpu().numpy())
            best_model_state_overall = copy.deepcopy(model.state_dict())
            with torch.no_grad():
                best_imputed_rna = model.gcn.reconstruct_rna(sim_z_eval).cpu().numpy()

        if (epoch + 1) % 10 == 0:
            print(f"DEC Ep {epoch+1:3d}/{finetune_epochs} (Total {curr_epoch:3d}) | Loss: {loss.item():.4f} | KL: {kl_val:.4f} | Sil: {sil:.4f} (Peak: {best_sil:.4f} [{best_stage}] @ Ep {best_epoch})")

    if best_model_state_overall is not None:
        model.load_state_dict(best_model_state_overall)

    print(f"\n{'='*75}\n[Best Overall Checkpoint] Highest Silhouette = {best_sil:.4f} achieved in [{best_stage}] at Epoch {best_epoch}.\n{'='*75}")
    return best_embeddings, best_labels, best_imputed_rna, best_gates, best_epoch, best_stage, history
