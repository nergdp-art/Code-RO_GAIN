"""
Datasets and Contamination Module
Supports:
- Loading benchmark datasets (UCI repository & local cache)
- Generating controlled missingness (MCAR, MAR)
- Injecting controlled outliers with varying rates and magnitude
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional

# Cache directory strictly inside Sept
LOCAL_CACHE_DIR = r'D:\Experiment\Sept\data\processed'

UCI_DATASET_MAP = {
    'credit': {'id': 350, 'task': 'classification'},
    'spam': {'id': 94, 'task': 'classification'},
    'breast': {'id': 17, 'task': 'classification'},
    'wine': {'id': 186, 'task': 'classification'},
    'concrete': {'id': 165, 'task': 'regression'},
    'real_estate': {'id': 477, 'task': 'regression'},
    'bupa': {'id': 60, 'task': 'regression'},
    'npha': {'id': 936, 'task': 'classification'},
}

def get_available_datasets():
    return list(UCI_DATASET_MAP.keys())

def get_feature_types(X: np.ndarray, categorical_threshold: int = 15, dataset_name: Optional[str] = None) -> Tuple[list, list]:
    """
    Membedakan fitur numerik (kontinu) dan kategorik/diskrit.
    Dataset numerik murni ('concrete', 'real_estate', 'bupa', 'spam', 'breast') 
    seluruh fiturnya diklasifikasikan sebagai numerik.
    Dataset campuran ('credit') memiliki 9 fitur kategorik.
    """
    if dataset_name is not None:
        name_clean = dataset_name.lower()
        if name_clean in {'concrete', 'real_estate', 'bupa', 'spam', 'breast', 'wine'}:
            return list(range(X.shape[1])), []
        if name_clean == 'credit':
            cat_idx = [1, 2, 3, 5, 6, 7, 8, 9, 10]
            num_idx = [i for i in range(X.shape[1]) if i not in cat_idx]
            return num_idx, cat_idx

    n_features = X.shape[1]
    numeric_indices = []
    categorical_indices = []
    for j in range(n_features):
        col_vals = X[~np.isnan(X[:, j]), j]
        n_uniques = len(np.unique(col_vals))
        if n_uniques <= categorical_threshold:
            categorical_indices.append(j)
        else:
            numeric_indices.append(j)
    return numeric_indices, categorical_indices

def load_benchmark_dataset(name: str, task_type: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads benchmark dataset with caching strictly inside Sept/data/processed.
    """
    name = name.lower()
    if name not in UCI_DATASET_MAP:
        raise ValueError(f"Unknown dataset '{name}'. Available: {get_available_datasets()}")
    
    if task_type is None:
        task_type = UCI_DATASET_MAP[name]['task']
        
    os.makedirs(LOCAL_CACHE_DIR, exist_ok=True)
    local_file = os.path.join(LOCAL_CACHE_DIR, f"{name}_{task_type}.npz")
    
    # 1. Check local cache inside Sept
    if os.path.exists(local_file):
        data = np.load(local_file)
        return data['X'], data['y']
        
    # 2. Fetch from UCI repository
    from ucimlrepo import fetch_ucirepo
    dataset_info = UCI_DATASET_MAP[name]
    dataset = fetch_ucirepo(id=dataset_info['id'])
    
    if name == 'bupa':
        df = dataset.data.original.dropna(subset=['mcv', 'alkphos', 'sgpt', 'sgot', 'gammagt', 'drinks'])
        X_df = df[['mcv', 'alkphos', 'sgpt', 'sgot', 'gammagt']]
        y_df = df[['drinks']]
    else:
        X_df = dataset.data.features
        y_df = dataset.data.targets
        
        if y_df is not None:
            valid_idx = ~y_df.isna().any(axis=1)
            X_df = X_df[valid_idx]
            y_df = y_df[valid_idx]
            
    X = X_df.select_dtypes(include=[np.number]).values.astype(np.float32)
    
    if task_type == 'classification':
        from sklearn.preprocessing import LabelEncoder
        y_raw = y_df.values.flatten()
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
    else:
        y = y_df.values.flatten().astype(np.float32)
        
    np.savez_compressed(local_file, X=X, y=y)
    return X, y

def introduce_missingness(X: np.ndarray, missing_rate: float, mode: str = 'MCAR', seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates missing data matrix and binary mask M.
    - M[i, j] = 1 indicates OBSERVED data
    - M[i, j] = 0 indicates MISSING data
    """
    np.random.seed(seed)
    X_incomplete = X.copy()
    M = np.ones_like(X, dtype=np.float32)
    
    if mode == 'MCAR':
        mask = np.random.rand(*X.shape) < missing_rate
        X_incomplete[mask] = np.nan
        M[mask] = 0.0
    else:
        raise NotImplementedError(f"Missingness mode '{mode}' is not implemented yet. Use 'MCAR'.")
        
    return X_incomplete, M

def inject_outliers(X: np.ndarray, outlier_rate: float = 0.05, factor: float = 5.0, seed: int = 42,
                    continuous_cols: Optional[list] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Injects synthetic outliers strictly into continuous/numerical features.
    Categorical features are strictly preserved to maintain valid discrete states.
    Returns:
    - X_outlier: Data matrix containing injected outliers
    - outlier_mask: Binary matrix where 1 indicates an injected outlier position
    """
    if outlier_rate <= 0.0:
        return X.copy(), np.zeros_like(X, dtype=bool)
        
    np.random.seed(seed)
    X_outlier = X.copy()
    n_samples, n_features = X.shape
    
    if continuous_cols is None:
        continuous_cols, _ = get_feature_types(X, categorical_threshold=10)
        if len(continuous_cols) == 0:
            continuous_cols = list(range(n_features))
            
    n_cont_features = len(continuous_cols)
    n_outliers = int(n_samples * n_cont_features * outlier_rate)
    
    if n_outliers == 0:
        return X.copy(), np.zeros_like(X, dtype=bool)
        
    row_idx = np.random.randint(0, n_samples, n_outliers)
    col_idx = np.random.choice(continuous_cols, size=n_outliers)
    outlier_mask = np.zeros_like(X, dtype=bool)
    
    for r, c in zip(row_idx, col_idx):
        mean_val = np.nanmean(X[:, c])
        std_val = np.nanstd(X[:, c])
        if std_val == 0 or np.isnan(std_val):
            continue
        direction = np.random.choice([-1, 1])
        X_outlier[r, c] = mean_val + direction * factor * std_val
        outlier_mask[r, c] = True
        
    return X_outlier, outlier_mask
