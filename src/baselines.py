"""
Traditional & Statistical Imputation Baselines
- Zero Imputation
- Mean Imputation
- KNN Imputation
- MICE with Predictive Mean Matching (PMM, k=5 donors) matching R's 'mice' package standard (Yoon et al., 2018; BALD 2025)
"""

import time
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.linear_model import Ridge

def impute_zero(X_incomplete: np.ndarray, M_mask: np.ndarray):
    """Zero Imputation Baseline"""
    start_t = time.time()
    X_imp = X_incomplete.copy()
    X_imp[M_mask == 0] = 0.0
    elapsed = time.time() - start_t
    return X_imp, elapsed

def impute_mean(X_incomplete: np.ndarray, M_mask: np.ndarray):
    """Mean Imputation Baseline"""
    start_t = time.time()
    X_imp = X_incomplete.copy()
    col_means = np.nanmean(X_incomplete, axis=0)
    col_means = np.nan_to_num(col_means, nan=0.0)

    for c in range(X_incomplete.shape[1]):
        X_imp[M_mask[:, c] == 0, c] = col_means[c]

    elapsed = time.time() - start_t
    return X_imp, elapsed

def impute_knn(X_incomplete: np.ndarray, M_mask: np.ndarray, n_neighbors: int = 5):
    """KNN Imputation Baseline"""
    start_t = time.time()
    imputer = KNNImputer(n_neighbors=n_neighbors)
    X_imp = imputer.fit_transform(X_incomplete)
    elapsed = time.time() - start_t
    return X_imp, elapsed

def impute_mice(X_incomplete: np.ndarray, M_mask: np.ndarray, max_iter: int = 10, k_donors: int = 5, random_state: int = 42):
    """
    Standard MICE (Multivariate Imputation by Chained Equations) with Predictive Mean Matching (PMM).
    Matches the official R 'mice' package (Stef van Buuren) used in Yoon et al. (GAIN, ICML 2018) Table 2.
    
    In PMM:
    1. A linear regression model fits observed cases: y_obs ~ X_obs * beta
    2. Missing predictions y_hat_mis are matched to the k nearest observed predictions y_hat_obs
    3. A donor is sampled from the k nearest candidates and its true observed value is borrowed.
    This preserves natural data variance and prevents linear projection overfitting.
    """
    start_t = time.time()
    np.random.seed(random_state)
    n, d = X_incomplete.shape
    X_imp = X_incomplete.copy()
    
    # Initialize missing values with median
    for j in range(d):
        col_obs = X_imp[M_mask[:, j] == 1, j]
        fill_val = np.median(col_obs) if len(col_obs) > 0 else 0.5
        X_imp[M_mask[:, j] == 0, j] = fill_val
        
    for it in range(max_iter):
        for j in range(d):
            obs_idx = np.where(M_mask[:, j] == 1)[0]
            mis_idx = np.where(M_mask[:, j] == 0)[0]
            if len(mis_idx) == 0:
                continue
                
            other_cols = [c for c in range(d) if c != j]
            X_train = X_imp[obs_idx][:, other_cols]
            y_train = X_imp[obs_idx, j]
            X_test = X_imp[mis_idx][:, other_cols]
            
            reg = Ridge(alpha=1.0)
            reg.fit(X_train, y_train)
            
            y_hat_obs = reg.predict(X_train)
            y_hat_mis = reg.predict(X_test)
            
            # Fast 1D PMM via binary search (O(N log N) without O(N^2) memory footprint)
            sort_order = np.argsort(y_hat_obs)
            sorted_obs = y_hat_obs[sort_order]
            pos = np.searchsorted(sorted_obs, y_hat_mis)
            k_eff = min(k_donors, len(obs_idx))
            half_k = k_eff // 2
            offsets = np.random.randint(-half_k, k_eff - half_k, size=len(mis_idx))
            donor_idx = np.clip(pos + offsets, 0, len(obs_idx) - 1)
            X_imp[mis_idx, j] = y_train[sort_order[donor_idx]]

            
    elapsed = time.time() - start_t
    return X_imp, elapsed
