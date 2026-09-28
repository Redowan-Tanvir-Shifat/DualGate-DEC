import os
import scanpy as sc
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

# Let's test on 10x_human_lymph_node_A1 or D1
p = r'c:\Tanvir Shifat\Research\Research_Study\data\6_Datasets\Mouse_Brain_E11_S1'
if not os.path.exists(p):
    p = r'c:\Tanvir Shifat\Research\Research_Study\data\10x_human_lymph_node_A1'

print("Testing stability concepts...")
