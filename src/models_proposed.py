"""
Proposed Architecture: Robust Outlier-Aware Imputation (RO-GAIN & Robust Dynamic Multiple GAN / RO-DMGAN)
Solves the simultaneous challenge of missing data and severe outlier contamination across both pure continuous
and mixed-type tabular datasets.

Key Architectural Components:
1. Adaptive Huber Loss: Quantile-calibrated transition threshold (delta) that curtails outlier-driven quadratic gradients.
2. Robust Inlier-Weighting Mask (MAD-based): Down-weights corrupted continuous observations while preserving categorical validity.
3. Directional Cosine Similarity Constraint: Preserves multivariate angle alignment between reconstructed and observed manifolds.
4. Robust Dynamic Multiple GAN (RO-DMGAN): Hybrid architecture with MWKNN pre-imputation, dynamic MI-based feature clustering,
   and progressive multi-generator training with robust weighting.
5. MixedTypeImputerWrapper: End-to-end handler for mixed continuous-categorical tabular data via One-Hot Encoding and Argmax Decoding.
"""

from typing import List, Optional, Tuple, Dict, Union
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics.cluster import normalized_mutual_info_score

from src.models_gain import GAIN_Generator, GAIN_Discriminator, xavier_init
from src.models_dmgan import mwknn_impute_tensor, calculate_imputation_priority

# ==============================================================================
# 1. ADAPTIVE HUBER LOSS ENGINE
# ==============================================================================
class AdaptiveHuberLoss(nn.Module):
    """
    Adaptive Huber Loss where delta is dynamically computed from residual quantiles.
    Limits quadratic penalty for extreme errors, providing linear gradient boundedness.
    """
    def __init__(self, quantile: float = 0.75, min_delta: float = 0.01, max_delta: float = 0.5):
        super().__init__()
        self.quantile = quantile
        self.min_delta = min_delta
        self.max_delta = max_delta

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor, mask: torch.Tensor):
        residual = torch.abs(y_true - y_pred)
        obs_residuals = residual[mask > 0.5]
        
        if len(obs_residuals) > 0:
            delta = torch.quantile(obs_residuals.detach(), self.quantile)
            delta = torch.clamp(delta, min=self.min_delta, max=self.max_delta)
        else:
            delta = torch.tensor(0.1, device=y_true.device)
            
        huber_sq = residual ** 2
        huber_lin = 2.0 * delta * residual - (delta ** 2)
        loss = torch.where(residual <= delta, huber_sq, huber_lin)
        return loss, float(delta.item())

# ==============================================================================
# 2. INLIER WEIGHT COMPUTATION (MAD-BASED FOR CONTINUOUS FEATURES)
# ==============================================================================
def compute_inlier_weights(
    X_incomplete: np.ndarray, 
    M_mask: np.ndarray, 
    threshold: float = 2.5,
    continuous_cols: Optional[List[int]] = None
) -> np.ndarray:
    """
    Menghitung continuous inlier reliability weights W in [0.05, 1.0] menggunakan MAD.
    - Data bersih / inlier (z <= threshold) diberi bobot 1.0 penuh.
    - Pencilan ekstrem pada fitur kontinu diredam secara lembut (soft-attenuation).
    - Fitur kategorik secara otomatis dipertahankan dengan bobot penuh 1.0.
    """
    n, d = X_incomplete.shape
    W = np.ones_like(X_incomplete, dtype=np.float32)
    
    if continuous_cols is None:
        from src.datasets import get_feature_types
        continuous_cols, _ = get_feature_types(X_incomplete, categorical_threshold=10)
        if len(continuous_cols) == 0:
            continuous_cols = list(range(d))
            
    for j in continuous_cols:
        col_obs = X_incomplete[M_mask[:, j] == 1, j]
        if len(col_obs) < 5:
            continue
        med = np.median(col_obs)
        mad = np.median(np.abs(col_obs - med))
        if mad < 1e-6:
            mad = np.std(col_obs)
            if mad < 1e-6:
                continue
        robust_sigma = 1.4826 * mad
        z_scores = np.abs(X_incomplete[:, j] - med) / (robust_sigma + 1e-6)
        
        col_weights = np.where(
            z_scores <= threshold,
            1.0,
            np.exp(-0.5 * ((z_scores - threshold) ** 2))
        )
        col_weights = np.nan_to_num(col_weights, nan=1.0)
        W[:, j] = np.clip(col_weights, 0.05, 1.0)
        
    W = np.nan_to_num(W, nan=1.0)
    return W

# ==============================================================================
# 3. SINGLE-GENERATOR ROBUST GAIN (RO-GAIN)
# ==============================================================================
class RobustGAINImputer:
    """
    Robust GAIN (RO-GAIN) with Adaptive Huber Loss and Inlier Weighting.
    Capable of handling missing values even when contaminated with up to 10% severe outliers.
    """
    def __init__(
        self, 
        dim: int, 
        alpha: float = 100.0, 
        lambda_cos: float = 0.4, 
        hint_rate: float = 0.9, 
        lr: float = 0.001, 
        use_huber: bool = True, 
        use_inlier_weight: bool = True, 
        device=None
    ):
        self.dim = dim
        self.alpha = alpha
        self.lambda_cos = lambda_cos
        self.hint_rate = hint_rate
        self.use_huber = use_huber
        self.use_inlier_weight = use_inlier_weight
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.generator = GAIN_Generator(dim).to(self.device)
        self.discriminator = GAIN_Discriminator(dim).to(self.device)
        self.generator.apply(xavier_init)
        self.discriminator.apply(xavier_init)
        
        self.optimizer_g = optim.Adam(self.generator.parameters(), lr=lr)
        self.optimizer_d = optim.Adam(self.discriminator.parameters(), lr=lr)
        self.robust_loss = AdaptiveHuberLoss(quantile=0.75)

    def fit(self, X_incomplete: np.ndarray, M_mask: np.ndarray, epochs: int = 200, batch_size: int = 128):
        n, d = X_incomplete.shape
        X_zero = np.nan_to_num(X_incomplete, nan=0.0)
        
        if self.use_inlier_weight:
            W_inlier = compute_inlier_weights(X_incomplete, M_mask)
        else:
            W_inlier = np.ones_like(X_incomplete, dtype=np.float32)
        
        X_tensor = torch.tensor(X_zero, dtype=torch.float32, device=self.device)
        M_tensor = torch.tensor(M_mask, dtype=torch.float32, device=self.device)
        W_tensor = torch.tensor(W_inlier, dtype=torch.float32, device=self.device)
        epsilon = 1e-8
        
        history = {'g_loss': [], 'delta': []}
        
        for epoch in range(epochs):
            epoch_g_loss = 0.0
            num_batches = 0
            indices = torch.randperm(n, device=self.device)
            
            for i in range(0, n, batch_size):
                batch_idx = indices[i:i + batch_size]
                x_b, m_b, w_b = X_tensor[batch_idx], M_tensor[batch_idx], W_tensor[batch_idx]
                
                z_b = torch.empty_like(x_b).uniform_(0.0, 0.01)
                x_input = m_b * x_b + (1.0 - m_b) * z_b
                
                # Generator output
                g_out = self.generator(x_input, m_b)
                x_hat = m_b * x_b + (1.0 - m_b) * g_out
                
                b_b = torch.empty_like(m_b).bernoulli_(self.hint_rate)
                h_b = b_b * m_b + 0.5 * (1.0 - b_b)
                
                # 1. Update Discriminator
                self.optimizer_d.zero_grad()
                d_out_d = self.discriminator(x_hat.detach(), h_b)
                unhinted = 1.0 - b_b
                loss_d = -torch.sum(unhinted * (m_b * torch.log(d_out_d + epsilon) + (1.0 - m_b) * torch.log(1.0 - d_out_d + epsilon))) / (torch.sum(unhinted) + epsilon)
                loss_d.backward()
                self.optimizer_d.step()
                
                # 2. Update Generator
                self.optimizer_g.zero_grad()
                d_out_g = self.discriminator(x_hat, h_b)
                active_miss = (1.0 - b_b) * (1.0 - m_b)
                adv_loss_g = -torch.sum(active_miss * torch.log(d_out_g + epsilon)) / (torch.sum(active_miss) + epsilon)
                
                if self.use_huber:
                    recon_mat, current_delta = self.robust_loss(x_b, g_out, m_b)
                else:
                    recon_mat = (x_b - g_out) ** 2
                    current_delta = 0.0
                    
                effective_weight = m_b * w_b
                recon_loss = torch.sum(effective_weight * recon_mat) / (torch.sum(effective_weight) + epsilon)
                
                if self.lambda_cos > 0:
                    cos_sim = torch.nn.functional.cosine_similarity(m_b * x_b + epsilon, m_b * g_out + epsilon, dim=1)
                    cosine_loss = torch.mean(1.0 - cos_sim)
                else:
                    cosine_loss = 0.0
                
                loss_g = adv_loss_g + self.alpha * recon_loss + self.lambda_cos * cosine_loss
                loss_g.backward()
                self.optimizer_g.step()
                
                epoch_g_loss = epoch_g_loss + loss_g.detach()
                num_batches += 1
                
            if num_batches > 0:
                history['g_loss'].append((epoch_g_loss / num_batches).item())
                history['delta'].append(current_delta)
                
        return history

    def impute(self, X_incomplete: np.ndarray, M_mask: np.ndarray) -> np.ndarray:
        self.generator.eval()
        with torch.no_grad():
            X_zero = np.nan_to_num(X_incomplete, nan=0.0)
            x_b = torch.tensor(X_zero, dtype=torch.float32, device=self.device)
            m_b = torch.tensor(M_mask, dtype=torch.float32, device=self.device)
            z_b = torch.zeros_like(x_b)
            x_input = m_b * x_b + (1.0 - m_b) * z_b
            g_out = self.generator(x_input, m_b)
            imputed = (m_b * x_b + (1.0 - m_b) * g_out).cpu().numpy()
            return imputed

# ==============================================================================
# 4. ROBUST PROGRESSIVE GENERATOR FOR MULTIPLE GAN (RO-NNGAIN)
# ==============================================================================
class RobustNNGAINImputer:
    """
    Sub-generator for Dynamic Multiple GAN incorporating Adaptive Huber Loss,
    Inlier Weighting, and Directional Cosine Penalty.
    """
    def __init__(
        self, 
        dim: int, 
        alpha: float = 100.0, 
        lambda_cos: float = 0.4, 
        k_a: float = 2.0, 
        hint_rate: float = 0.9, 
        lr: float = 0.001, 
        device=None
    ):
        self.dim = dim
        self.alpha = alpha
        self.lambda_cos = lambda_cos
        self.k_a = k_a
        self.hint_rate = hint_rate
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        from src.models_dmgan import NNGAIN_Generator, NNGAIN_Discriminator
        self.generator = NNGAIN_Generator(dim).to(self.device)
        self.discriminator = NNGAIN_Discriminator(dim).to(self.device)
        self.generator.apply(xavier_init)
        self.discriminator.apply(xavier_init)
        
        self.optimizer_g = optim.Adam(self.generator.parameters(), lr=lr)
        self.optimizer_d = optim.Adam(self.discriminator.parameters(), lr=lr)
        self.robust_loss = AdaptiveHuberLoss(quantile=0.75)

    def fit(
        self, 
        X_pre_tensor: torch.Tensor, 
        M_tensor: torch.Tensor, 
        W_tensor: torch.Tensor, 
        epochs: int = 200, 
        batch_size: int = 128
    ):
        n = X_pre_tensor.shape[0]
        epsilon = 1e-8
        alpha_max = self.alpha
        alpha_min = 10.0
        
        for step in range(epochs):
            current_alpha = alpha_max - (alpha_max - alpha_min) * (step / max(1, epochs - 1))
            batch_idx = torch.randint(0, n, (min(batch_size, n),), device=self.device)
            x_b = torch.nan_to_num(X_pre_tensor[batch_idx], nan=0.0)
            m_b = M_tensor[batch_idx]
            w_b = W_tensor[batch_idx]
            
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
            
            # 2. Generator update with Adaptive Huber Loss + Inlier Weighting
            d_out_g = self.discriminator(x_hat, h_b)
            recon_mat, _ = self.robust_loss(x_b, g_out, m_b)
            
            active_miss = (1.0 - b_b) * (1.0 - m_b)
            L_G_adv = -torch.sum(active_miss * torch.log(d_out_g + epsilon)) / (torch.sum(active_miss) + epsilon)
            
            effective_w = m_b * w_b
            L_G_obs = current_alpha * (torch.sum(effective_w * recon_mat) / (torch.sum(effective_w) + epsilon))
            L_G_miss = (current_alpha / self.k_a) * (torch.sum((1.0 - m_b) * recon_mat) / (torch.sum(1.0 - m_b) + epsilon))
            
            if self.lambda_cos > 0:
                cos_sim = torch.nn.functional.cosine_similarity(m_b * x_b + epsilon, m_b * g_out + epsilon, dim=1)
                cosine_loss = torch.mean(1.0 - cos_sim)
            else:
                cosine_loss = 0.0
                
            loss_g = L_G_adv + L_G_obs + L_G_miss + self.lambda_cos * cosine_loss
            loss_g.backward()
            self.optimizer_g.step()

    def impute(self, X_pre_tensor: torch.Tensor, M_tensor: torch.Tensor) -> torch.Tensor:
        self.generator.eval()
        with torch.no_grad():
            x_b = torch.nan_to_num(X_pre_tensor, nan=0.0)
            z_b = torch.zeros_like(x_b)
            x_input = x_b + (1.0 - M_tensor) * z_b
            g_out = self.generator(x_input, M_tensor)
            imputed = M_tensor * x_b + (1.0 - M_tensor) * g_out
            return imputed

# ==============================================================================
# 5. ROBUST DYNAMIC MULTIPLE GAN (RO-DMGAN)
# ==============================================================================
class RobustDynamicMultipleGAN:
    """
    Arsitektur Imputasi Hibrida Dynamic Multiple GAN dengan Integrasi Missing Weight:
    - Pre-imputasi tensor MWKNN (Mutual-Weighted KNN)
    - Partisi atribut dinamis (Dynamic Feature Clustering via MI & Completeness Rate)
    - Rekonstruksi multi-generator progresif dengan Adaptive Huber Loss dan MAD Inlier Weighting
    """
    def __init__(
        self, 
        dim: int, 
        GN: int = 2, 
        alpha: float = 100.0, 
        lambda_cos: float = 0.4, 
        hint_rate: float = 0.9, 
        epochs: int = 150, 
        batch_size: int = 128, 
        device=None
    ):
        self.dim = dim
        self.GN = GN
        self.alpha = alpha
        self.lambda_cos = lambda_cos
        self.hint_rate = hint_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def fit_impute(
        self, 
        X_incomplete: np.ndarray, 
        M_mask: np.ndarray, 
        labels: Optional[np.ndarray] = None
    ) -> np.ndarray:
        X_imputed = X_incomplete.copy()
        X_sub_t = torch.tensor(X_imputed, dtype=torch.float32, device=self.device)
        M_sub_t = torch.tensor(M_mask, dtype=torch.float32, device=self.device)
        
        if torch.sum(1.0 - M_sub_t) == 0:
            return X_imputed
            
        # 1. Pre-imputasi cerdas MWKNN (Missing Weight Initialization)
        X_pre_sub_t = mwknn_impute_tensor(X_sub_t, self.device)
        X_pre_sub_cpu = X_pre_sub_t.cpu().numpy()
        
        # 2. Inlier Weighting Mask (MAD-based)
        W_inlier = compute_inlier_weights(X_incomplete, M_mask)
        W_tensor = torch.tensor(W_inlier, dtype=torch.float32, device=self.device)
        
        # 3. Dynamic Feature Clustering via Imputation Priority (IP)
        IP = calculate_imputation_priority(X_pre_sub_cpu, M_mask, labels=labels)
        sorted_indices = np.argsort(IP)[::-1]
        
        gn_actual = max(1, min(self.GN, len(IP)))
        base_size = len(IP) // gn_actual
        remainder = len(IP) % gn_actual
        
        start = 0
        attribute_groups = []
        for j in range(gn_actual):
            size = base_size + (1 if j < remainder else 0)
            if size > 0:
                attribute_groups.append(list(sorted_indices[start:start + size]))
            start += size
            
        # 4. Pelatihan Multi-Generator Progresif dengan Robust Loss
        for target_cols in attribute_groups:
            if torch.sum(1.0 - M_sub_t[:, target_cols]) == 0:
                continue
                
            imputer = RobustNNGAINImputer(
                dim=self.dim, 
                alpha=self.alpha, 
                lambda_cos=self.lambda_cos, 
                hint_rate=self.hint_rate, 
                device=self.device
            )
            imputer.fit(X_pre_sub_t, M_sub_t, W_tensor, epochs=self.epochs, batch_size=self.batch_size)
            X_imputed_sub_t = imputer.impute(X_pre_sub_t, M_sub_t)
            
            target_mask = (M_sub_t[:, target_cols] == 0)
            X_sub_t[:, target_cols] = torch.where(target_mask, X_imputed_sub_t[:, target_cols], X_sub_t[:, target_cols])
            X_pre_sub_t = mwknn_impute_tensor(X_sub_t, self.device)
            
        return X_sub_t.cpu().numpy()

# ==============================================================================
# 6. MIXED-TYPE IMPUTER WRAPPER (ONE-HOT ENCODING + ARGMAX DECODING PIPELINE)
# ==============================================================================
class MixedTypeImputerWrapper:
    """
    Wrapper cerdas untuk dataset tabular campuran (kontinu & kategorik):
    - Mengidentifikasi tipe fitur secara otomatis atau berdasarkan konfigurasi.
    - Mengonversi fitur kategorik ke representasi One-Hot dummy.
    - Menskalakan fitur kontinu ke [0, 1].
    - Menjalankan model imputasi generatif robust (RO-GAIN atau RO-DMGAN).
    - Mendekodekan kembali fitur kategorik menggunakan Argmax Decoding (mencegah mode collapse).
    - Mengembalikan fitur kontinu ke skala nilai aslinya.
    """
    def __init__(
        self, 
        base_imputer: str = 'RO_GAIN', 
        categorical_threshold: int = 10,
        alpha: float = 100.0, 
        lambda_cos: float = 0.4, 
        hint_rate: float = 0.9, 
        epochs: int = 150, 
        batch_size: int = 128, 
        device=None
    ):
        self.base_imputer = base_imputer
        self.categorical_threshold = categorical_threshold
        self.alpha = alpha
        self.lambda_cos = lambda_cos
        self.hint_rate = hint_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def fit_impute(
        self, 
        X_incomplete: np.ndarray, 
        M_mask: np.ndarray,
        categorical_cols: Optional[List[int]] = None
    ) -> np.ndarray:
        n_samples, n_features = X_incomplete.shape
        df_orig = pd.DataFrame(X_incomplete)
        
        # 1. Identifikasi kolom kontinu vs kategorik
        if categorical_cols is None:
            cat_cols = []
            for j in range(n_features):
                valid_vals = X_incomplete[M_mask[:, j] == 1, j]
                unique_vals = np.unique(valid_vals)
                if len(unique_vals) <= self.categorical_threshold:
                    cat_cols.append(j)
        else:
            cat_cols = list(categorical_cols)
            
        cont_cols = [j for j in range(n_features) if j not in cat_cols]
        
        # Jika dataset murni kontinu, jalankan langsung tanpa overhead one-hot
        if len(cat_cols) == 0:
            if self.base_imputer in ['RO_GAIN', 'RO-GAIN']:
                model = RobustGAINImputer(
                    dim=n_features, alpha=self.alpha, lambda_cos=self.lambda_cos,
                    hint_rate=self.hint_rate, device=self.device
                )
                model.fit(X_incomplete, M_mask, epochs=self.epochs, batch_size=self.batch_size)
                return model.impute(X_incomplete, M_mask)
            else:
                model = RobustDynamicMultipleGAN(
                    dim=n_features, alpha=self.alpha, lambda_cos=self.lambda_cos,
                    hint_rate=self.hint_rate, epochs=self.epochs, batch_size=self.batch_size, device=self.device
                )
                return model.fit_impute(X_incomplete, M_mask)

        # 2. One-Hot Encoding untuk variabel kategorik
        # Simpan pemetaan level kategori
        cat_levels_map = {}
        for c in cat_cols:
            valid_vals = df_orig.loc[M_mask[:, c] == 1, c].values
            cat_levels_map[c] = np.sort(np.unique(valid_vals))
            
        df_enc = pd.get_dummies(df_orig, columns=cat_cols, dummy_na=False)
        enc_cols = list(df_enc.columns)
        
        # Petakan kembali indeks dummy untuk tiap kategori
        dummy_slices = {}
        for c in cat_cols:
            dummy_slices[c] = [i for i, col_name in enumerate(enc_cols) if str(col_name).startswith(f"{c}_")]
            
        dummy_indices = [idx for indices in dummy_slices.values() for idx in indices]
        cont_enc_indices = [i for i in range(len(enc_cols)) if i not in dummy_indices]
        
        # Perluas mask observasi ke dimensi encoded
        M_enc = np.ones((n_samples, len(enc_cols)), dtype=np.float32)
        for orig_c in range(n_features):
            if orig_c in cat_cols:
                for d_idx in dummy_slices[orig_c]:
                    M_enc[:, d_idx] = M_mask[:, orig_c]
            else:
                enc_idx = enc_cols.index(orig_c)
                M_enc[:, enc_idx] = M_mask[:, orig_c]
                
        # 3. Min-Max Scaling pada kolom kontinu (dummy tetap {0, 1})
        X_mat = df_enc.values.astype(np.float32)
        X_norm = X_mat.copy()
        cont_scales = {}
        
        for c in cont_enc_indices:
            c_min = np.nanmin(X_mat[M_enc[:, c] == 1, c]) if np.any(M_enc[:, c] == 1) else 0.0
            c_max = np.nanmax(X_mat[M_enc[:, c] == 1, c]) if np.any(M_enc[:, c] == 1) else 1.0
            c_rng = max(1e-6, c_max - c_min)
            cont_scales[c] = (c_min, c_rng)
            X_norm[:, c] = (X_mat[:, c] - c_min) / c_rng
            
        X_incomp_norm = X_norm.copy()
        X_incomp_norm[M_enc == 0] = np.nan
        
        # 4. Jalankan Model Imputasi pada Representasi Normal
        encoded_dim = len(enc_cols)
        if self.base_imputer in ['RO_GAIN', 'RO-GAIN']:
            model = RobustGAINImputer(
                dim=encoded_dim, alpha=self.alpha, lambda_cos=self.lambda_cos,
                hint_rate=self.hint_rate, device=self.device
            )
            model.fit(X_incomp_norm, M_enc, epochs=self.epochs, batch_size=self.batch_size)
            X_imp_norm = model.impute(X_incomp_norm, M_enc)
        else:
            model = RobustDynamicMultipleGAN(
                dim=encoded_dim, alpha=self.alpha, lambda_cos=self.lambda_cos,
                hint_rate=self.hint_rate, epochs=self.epochs, batch_size=self.batch_size, device=self.device
            )
            X_imp_norm = model.fit_impute(X_incomp_norm, M_enc)
            
        # 5. Rekonstruksi Kembali ke Skala & Kategori Asli
        X_final = X_incomplete.copy()
        
        # A. Fitur Kontinu: Unscale
        for orig_c in cont_cols:
            enc_idx = enc_cols.index(orig_c)
            c_min, c_rng = cont_scales[enc_idx]
            unscaled = X_imp_norm[:, enc_idx] * c_rng + c_min
            miss_idx = (M_mask[:, orig_c] == 0)
            X_final[miss_idx, orig_c] = unscaled[miss_idx]
            
        # B. Fitur Kategorik: Argmax Decoding
        for orig_c in cat_cols:
            d_indices = dummy_slices[orig_c]
            levels = cat_levels_map[orig_c]
            logits = X_imp_norm[:, d_indices]
            pred_classes = np.argmax(logits, axis=1)
            mapped_classes = np.array([levels[p] for p in pred_classes])
            miss_idx = (M_mask[:, orig_c] == 0)
            X_final[miss_idx, orig_c] = mapped_classes[miss_idx]
            
        return X_final
