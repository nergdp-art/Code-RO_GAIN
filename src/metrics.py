"""
Evaluation Metrics Module
Implements standard metrics matching Yoon et al. (GAIN 2018) & DMGAN (2025):
- RMSE_missing (primary paper reconstruction target)
- RMSE_all
- MAE_missing
- Downstream utility evaluation (Classification AUC / Regression R2 / F1)
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, r2_score, f1_score
import xgboost as xgb

def rmse_loss(X_true: np.ndarray, X_imputed: np.ndarray, M_mask: np.ndarray) -> float:
    """
    Computes RMSE specifically on missing components (where M_mask == 0),
    directly matching the evaluation standard of GAIN (2018) and DMGAN (2025).
    """
    missing_mask = (M_mask == 0)
    if np.sum(missing_mask) == 0:
        return 0.0
    return float(np.sqrt(mean_squared_error(X_true[missing_mask], X_imputed[missing_mask])))

def rmse_all(X_true: np.ndarray, X_imputed: np.ndarray) -> float:
    """
    Computes overall RMSE on the entire matrix.
    """
    return float(np.sqrt(mean_squared_error(X_true, X_imputed)))

def mae_loss(X_true: np.ndarray, X_imputed: np.ndarray, M_mask: np.ndarray) -> float:
    """
    Computes Mean Absolute Error specifically on missing components.
    """
    missing_mask = (M_mask == 0)
    if np.sum(missing_mask) == 0:
        return 0.0
    return float(mean_absolute_error(X_true[missing_mask], X_imputed[missing_mask]))

def min_max_scale(X: np.ndarray):
    """
    Min-max scaling into [0, 1] range with safeguard against zero-variance columns.
    Returns: X_scaled, X_min, X_range
    """
    X_min = np.nanmin(X, axis=0)
    X_max = np.nanmax(X, axis=0)
    X_range = X_max - X_min
    X_range_safe = np.where(X_range == 0, 1.0, X_range)
    X_scaled = (X - X_min) / (X_range_safe + 1e-6)
    return X_scaled, X_min, X_range_safe

def evaluate_downstream(X_train: np.ndarray, y_train: np.ndarray, 
                        X_test: np.ndarray, y_test: np.ndarray, 
                        task_type: str = 'classification'):
    """
    Evaluates downstream utility on imputed data.
    - Classification: XGBoost with AUC
    - Regression: XGBoost with R2 & F1
    """
    try:
        if task_type == 'classification':
            clf = xgb.XGBClassifier(
                n_estimators=100, 
                random_state=42, 
                tree_method='hist',
                eval_metric='logloss'
            )
            clf.fit(X_train, y_train)
            probs = clf.predict_proba(X_test)
            preds = clf.predict(X_test)
            
            n_classes = len(np.unique(y_train))
            if n_classes == 2:
                auc_score = float(roc_auc_score(y_test, probs[:, 1]))
            else:
                auc_score = float(roc_auc_score(y_test, probs, multi_class='ovr'))
            return auc_score
        else:
            reg = xgb.XGBRegressor(
                n_estimators=100, 
                random_state=42, 
                tree_method='hist'
            )
            reg.fit(X_train, y_train)
            preds = reg.predict(X_test)
            score = float(r2_score(y_test, preds))
            return score
    except Exception as e:
        # Fallback if downstream evaluation fails
        return 0.0

def evaluate_downstream_cv(X: np.ndarray, y: np.ndarray, task_type: str = 'classification', n_splits: int = 5, seed: int = 42) -> float:
    """
    Evaluates downstream predictive utility using 5-Fold Cross-Validation on imputed data.
    Ensures zero data leakage: XGBoost is trained strictly on 80% train fold and tested on 20% validation fold.
    """
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in kf.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        s = evaluate_downstream(X_tr, y_tr, X_val, y_val, task_type=task_type)
        scores.append(s)
    return float(np.mean(scores)) if len(scores) > 0 else 0.0


from scipy.stats import wasserstein_distance

def compute_wasserstein_distance(X_true: np.ndarray, X_imputed: np.ndarray) -> float:
    """
    Menghitung rata-rata 1D Wasserstein Distance (Earth Mover's Distance)
    antar fitur antara ground truth dan data terimputasi.
    Mengukur pelestarian distribusi marjinal.
    """
    n_features = X_true.shape[1]
    wd_list = []
    for j in range(n_features):
        col_true = X_true[:, j]
        col_imp = X_imputed[:, j]
        valid_idx = ~np.isnan(col_true) & ~np.isnan(col_imp)
        if np.sum(valid_idx) < 2:
            continue
        wd = wasserstein_distance(col_true[valid_idx], col_imp[valid_idx])
        wd_list.append(wd)
    return float(np.mean(wd_list)) if len(wd_list) > 0 else 0.0

def compute_correlation_matrix_shift(X_true: np.ndarray, X_imputed: np.ndarray) -> float:
    """
    Menghitung pergeseran matriks korelasi Pearson menggunakan Frobenius Norm:
    || Corr(X_true) - Corr(X_imputed) ||_F
    Mengukur seberapa setia model mempertahankan hubungan multivariat dan kovariansi data.
    """
    corr_true = np.corrcoef(X_true, rowvar=False)
    corr_imp = np.corrcoef(X_imputed, rowvar=False)
    
    corr_true = np.nan_to_num(corr_true, nan=0.0)
    corr_imp = np.nan_to_num(corr_imp, nan=0.0)
    
    diff = corr_true - corr_imp
    frobenius_dist = np.linalg.norm(diff, ord='fro')
    return float(frobenius_dist)

def evaluate_all_imputation_metrics(
    X_true: np.ndarray, 
    X_imputed: np.ndarray, 
    M_mask: np.ndarray,
    X_train_scaled: np.ndarray = None,
    y_train: np.ndarray = None,
    y_test: np.ndarray = None,
    task_type: str = 'classification'
) -> dict:
    """
    Blok Evaluasi Terpadu (Unified Evaluation Suite):
    Menghitung seluruh metrik komprehensif dalam satu pemanggilan terisolasi:
    1. Pointwise error: RMSE_missing, RMSE_all, MAE_missing
    2. Distribution preservation: Wasserstein Distance (EMD)
    3. Covariance structure: Correlation Matrix Shift (Frobenius Norm)
    4. Downstream predictive utility: XGBoost AUC (Klasifikasi) / R2 (Regresi)
    """
    rmse_m = rmse_loss(X_true, X_imputed, M_mask)
    rmse_a = rmse_all(X_true, X_imputed)
    mae_m = mae_loss(X_true, X_imputed, M_mask)
    w_dist = compute_wasserstein_distance(X_true, X_imputed)
    c_shift = compute_correlation_matrix_shift(X_true, X_imputed)
    
    downstream = 0.0
    if X_train_scaled is not None and y_train is not None and y_test is not None:
        downstream = evaluate_downstream(X_train_scaled, y_train, X_imputed, y_test, task_type)
        
    return {
        'rmse_missing': float(rmse_m),
        'rmse_all': float(rmse_a),
        'mae_missing': float(mae_m),
        'wasserstein_dist': float(w_dist),
        'corr_shift': float(c_shift),
        'downstream_score': float(downstream)
    }


