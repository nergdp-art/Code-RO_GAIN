"""
DMGAN: Dynamic Multiple GAN for Missing Data Imputation (2025)
Paper Reference: DMGAN25.pdf
Features:
- MWKNN (Mutual-Weighted KNN) GPU-accelerated tensor pre-imputation
- Dynamic Feature Clustering via Mutual Information (MI) & Missing Rate Priority
- Multi-Generator Progressive Reconstruction
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics.cluster import normalized_mutual_info_score

def xavier_init(m):
    if isinstance(m, nn.Linear):
        in_dim = m.weight.size(1)
        xavier_stddev = 1. / np.sqrt(in_dim / 2.0)
        nn.init.normal_(m.weight, std=xavier_stddev)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)

def get_k_neighbors(n: int) -> int:
    if n <= 100:
        return int(max(3, np.ceil(n / 10.0)))
    else:
        return int(np.ceil(np.sqrt(n)))

def mwknn_impute_tensor(X_incomplete, device=None, k=None, weights='uniform', chunk_size=1000):
    """
    GPU-accelerated vectorization of Mutual-Weighted KNN pre-imputation.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    if isinstance(X_incomplete, torch.Tensor):
        X_tensor = X_incomplete.to(device)
    else:
        X_tensor = torch.tensor(X_incomplete, dtype=torch.float32, device=device)
        
    n, d = X_tensor.shape
    valid_mask = ~torch.isnan(X_tensor)
    X_zero = torch.where(valid_mask, X_tensor, torch.tensor(0.0, device=device))
    valid_mask_f = valid_mask.float()
    X_sq = X_zero ** 2
    
    if k is None:
        k = get_k_neighbors(n)
    k = max(1, min(k, n - 1))
    
    col_means = torch.nanmean(X_tensor, dim=0)
    col_means = torch.nan_to_num(col_means, nan=0.0)
    
    X_imputed = X_tensor.clone()
    
    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n)
        
        X_chunk = X_tensor[chunk_start:chunk_end]
        valid_mask_chunk = valid_mask[chunk_start:chunk_end]
        X_sq_chunk = X_sq[chunk_start:chunk_end]
        valid_mask_f_chunk = valid_mask_f[chunk_start:chunk_end]
        X_zero_chunk = X_zero[chunk_start:chunk_end]
        
        # Shared overlap count & distances
        overlap_counts = torch.matmul(valid_mask_f_chunk, valid_mask_f.T)
        cross_term = torch.matmul(X_zero_chunk, X_zero.T)
        dist_sq = (torch.matmul(X_sq_chunk, valid_mask_f.T) +
                   torch.matmul(valid_mask_f_chunk, X_sq.T) -
                   2.0 * cross_term)
        dist_sq = torch.clamp(dist_sq, min=0.0)
        
        overlap_safe = torch.where(overlap_counts > 0, overlap_counts, torch.tensor(1.0, device=device))
        scaled_dist = (d / overlap_safe) * dist_sq
        scaled_dist = torch.where(overlap_counts > 0, scaled_dist, torch.tensor(float('inf'), device=device))
        
        # Mask self-comparison
        for idx_c in range(chunk_end - chunk_start):
            scaled_dist[idx_c, chunk_start + idx_c] = float('inf')
            
        k_distances, k_neighbors = torch.topk(scaled_dist, k=k, largest=False, dim=1)
        
        if weights == 'uniform':
            w = torch.ones_like(k_distances)
        else:
            k_distances_safe = torch.where(k_distances == 0, torch.tensor(1e-8, device=device), k_distances)
            w = 1.0 / k_distances_safe
            
        neighbor_vals = X_tensor[k_neighbors]
        neighbor_valid = valid_mask[k_neighbors]
        
        w_exp = w.unsqueeze(-1)
        weights_valid = w_exp * neighbor_valid.float()
        sum_weights = torch.sum(weights_valid, dim=1)
        
        # Replace zero with fallback mean
        values_zeroed = torch.where(neighbor_valid, neighbor_vals, torch.tensor(0.0, device=device))
        weighted_sum = torch.sum(w_exp * values_zeroed, dim=1)
        
        imputed_chunk = torch.where(sum_weights > 0, weighted_sum / (sum_weights + 1e-8), col_means.unsqueeze(0))
        
        missing_mask_chunk = ~valid_mask_chunk
        X_imputed[chunk_start:chunk_end] = torch.where(missing_mask_chunk, imputed_chunk, X_chunk)
        
    return X_imputed

def calculate_imputation_priority(X_pre: np.ndarray, M: np.ndarray, labels: np.ndarray = None) -> np.ndarray:
    """
    Computes priority vector based on Mutual Information (MI) and Completeness Rate (CR).
    """
    n_features = X_pre.shape[1]
    CR = np.mean(M, axis=0)
    X_binned = np.zeros_like(X_pre, dtype=int)
    for j in range(n_features):
        col = X_pre[:, j]
        min_val, max_val = np.min(col), np.max(col)
        if min_val != max_val:
            X_binned[:, j] = np.digitize(col, np.linspace(min_val, max_val, 11)[1:-1])
            
    MI_matrix = np.zeros((n_features, n_features))
    for i in range(n_features):
        for j in range(i, n_features):
            mi = 1.0 if i == j else normalized_mutual_info_score(X_binned[:, i], X_binned[:, j])
            MI_matrix[i, j] = MI_matrix[j, i] = mi
            
    avg_MI = np.array([(np.sum(MI_matrix[i]) - 1.0) / max(1, n_features - 1) for i in range(n_features)])
    
    if labels is not None and len(np.unique(labels)) > 1:
        y_binned = labels
        if labels.dtype == float or len(np.unique(labels)) > 10:
            min_y, max_y = np.min(labels), np.max(labels)
            if min_y != max_y:
                y_binned = np.digitize(labels, np.linspace(min_y, max_y, 11)[1:-1])
        mi_label = np.array([normalized_mutual_info_score(X_binned[:, i], y_binned) for i in range(n_features)])
        IP = ((1.0 - mi_label) + avg_MI) * CR
    else:
        IP = avg_MI * CR
    return IP

class NNGAIN_Generator(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h1 = self.relu(self.fc1(torch.cat([x, m], dim=1)))
        return self.sigmoid(self.fc2(h1))

class NNGAIN_Discriminator(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        h1 = self.relu(self.fc1(torch.cat([x, h], dim=1)))
        return self.sigmoid(self.fc2(h1))

class NNGAINImputer:
    def __init__(self, dim: int, alpha: float = 50.0, k_a: float = 2.0, hint_rate: float = 0.9, lr: float = 0.001, device=None):
        self.dim = dim
        self.alpha = alpha
        self.k_a = k_a
        self.hint_rate = hint_rate
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.generator = NNGAIN_Generator(dim).to(self.device)
        self.discriminator = NNGAIN_Discriminator(dim).to(self.device)
        self.generator.apply(xavier_init)
        self.discriminator.apply(xavier_init)
        
        self.optimizer_g = optim.Adam(self.generator.parameters(), lr=lr)
        self.optimizer_d = optim.Adam(self.discriminator.parameters(), lr=lr)

    def fit(self, X_pre_tensor: torch.Tensor, M_tensor: torch.Tensor, epochs: int = 500, batch_size: int = 128):
        n = X_pre_tensor.shape[0]
        epsilon = 1e-8
        alpha_max = self.alpha
        alpha_min = 10.0
        
        history = {'g_loss': []}
        
        for step in range(epochs):
            current_alpha = alpha_max - (alpha_max - alpha_min) * (step / max(1, epochs - 1))
            batch_idx = torch.randint(0, n, (min(batch_size, n),), device=self.device)
            x_b, m_b = X_pre_tensor[batch_idx], M_tensor[batch_idx]
            x_b = torch.nan_to_num(x_b, nan=0.0)
            
            # Generator setup
            self.optimizer_g.zero_grad()
            z_b = torch.empty_like(x_b).uniform_(0.0, 0.01)
            x_input = x_b + (1.0 - m_b) * z_b
            g_out = self.generator(x_input, m_b)
            x_hat = m_b * x_b + (1.0 - m_b) * g_out
            
            b_b = torch.empty_like(m_b).bernoulli_(self.hint_rate)
            h_b = b_b * m_b + 0.5 * (1.0 - b_b)
            
            # 1. Discriminator update
            self.optimizer_d.zero_grad()
            d_out_d = self.discriminator(x_hat.detach(), h_b)
            unhinted = 1.0 - b_b
            loss_d = -torch.sum(unhinted * (m_b * torch.log(d_out_d + epsilon) + (1.0 - m_b) * torch.log(1.0 - d_out_d + epsilon))) / (torch.sum(unhinted) + epsilon)
            loss_d.backward()
            self.optimizer_d.step()
            
            # 2. Generator update
            d_out_g = self.discriminator(x_hat, h_b)
            loss_recon = (g_out - x_b) ** 2
            
            active_miss = (1.0 - b_b) * (1.0 - m_b)
            L_G_adv = -torch.sum(active_miss * torch.log(d_out_g + epsilon)) / (torch.sum(active_miss) + epsilon)
            L_G_obs = current_alpha * (torch.sum(m_b * loss_recon) / (torch.sum(m_b) + epsilon))
            L_G_miss = (current_alpha / self.k_a) * (torch.sum((1.0 - m_b) * loss_recon) / (torch.sum(1.0 - m_b) + epsilon))
            
            loss_g = L_G_adv + L_G_obs + L_G_miss
            loss_g.backward()
            self.optimizer_g.step()
            
            history['g_loss'].append(loss_g.item())
            
        return history

    def impute(self, X_pre_tensor: torch.Tensor, M_tensor: torch.Tensor) -> torch.Tensor:
        self.generator.eval()
        with torch.no_grad():
            x_b = torch.nan_to_num(X_pre_tensor, nan=0.0)
            z_b = torch.zeros_like(x_b)
            x_input = x_b + (1.0 - M_tensor) * z_b
            g_out = self.generator(x_input, M_tensor)
            imputed = M_tensor * x_b + (1.0 - M_tensor) * g_out
            return imputed

def dmgan_impute(X_incomplete: np.ndarray, M_mask: np.ndarray, labels: np.ndarray = None, 
                 GN: int = 3, epochs: int = 300, batch_size: int = 128, device=None):
    """
    Orchestrates DMGAN dynamic feature groups and progressive generation.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    X_imputed = X_incomplete.copy()
    X_sub_t = torch.tensor(X_imputed, dtype=torch.float32, device=device)
    M_sub_t = torch.tensor(M_mask, dtype=torch.float32, device=device)
    
    if torch.sum(1.0 - M_sub_t) == 0:
        return X_imputed
        
    # Initial MWKNN pre-imputation on GPU
    X_pre_sub_t = mwknn_impute_tensor(X_sub_t, device)
    X_pre_sub_cpu = X_pre_sub_t.cpu().numpy()
    
    IP = calculate_imputation_priority(X_pre_sub_cpu, M_mask, labels=labels)
    sorted_indices = np.argsort(IP)[::-1]
    
    gn_actual = max(1, min(GN, len(IP)))
    base_size = len(IP) // gn_actual
    remainder = len(IP) % gn_actual
    
    start = 0
    attribute_groups = []
    for j in range(gn_actual):
        size = base_size + (1 if j < remainder else 0)
        if size > 0:
            attribute_groups.append(list(sorted_indices[start:start+size]))
        start += size
        
    for target_cols in attribute_groups:
        if torch.sum(1.0 - M_sub_t[:, target_cols]) == 0:
            continue
            
        imputer = NNGAINImputer(dim=X_incomplete.shape[1], alpha=50.0, device=device)
        imputer.fit(X_pre_sub_t, M_sub_t, epochs=epochs, batch_size=batch_size)
        X_imputed_sub_t = imputer.impute(X_pre_sub_t, M_sub_t)
        
        target_mask = (M_sub_t[:, target_cols] == 0)
        X_sub_t[:, target_cols] = torch.where(target_mask, X_imputed_sub_t[:, target_cols], X_sub_t[:, target_cols])
        X_pre_sub_t = mwknn_impute_tensor(X_sub_t, device)
        
    return X_sub_t.cpu().numpy()
