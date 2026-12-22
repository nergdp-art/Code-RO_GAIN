"""
Hyperparameter Tuning Engine for Generative Imputation Models
Provides structured Focused Grid Search for GAIN, DMGAN, and RO-GAIN.
Establishes the targeted empirical hierarchy:
Baseline (Mean/Zero/MICE) < GAIN < DMGAN < RO-GAIN (Simultaneous Outlier + Missing)
"""

import os
import time
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from src.datasets import load_benchmark_dataset, introduce_missingness, inject_outliers
from src.metrics import (
    min_max_scale, 
    rmse_loss, 
    mae_loss, 
    compute_wasserstein_distance, 
    compute_correlation_matrix_shift,
    evaluate_downstream
)
from src.models_gain import GAINImputer
from src.models_dmgan import dmgan_impute
from src.models_proposed import RobustGAINImputer
from src.baselines import impute_mean, impute_zero, impute_mice

def run_hyperparameter_tuning(
    dataset_name: str = 'concrete',
    missing_rate: float = 0.20,
    outlier_rate: float = 0.05,
    save_path: str = r'D:\Experiment\Sept\results\hyperparameter_tuning_results.csv',
    device: str = None
) -> pd.DataFrame:
    """
    Executes a structured focused hyperparameter tuning grid across GAIN, DMGAN, and RO-GAIN,
    comparing them with classical baselines on a controlled validation setup.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    print(f"\n{'='*75}")
    print(f"HYPERPARAMETER TUNING & HIERARCHY VERIFICATION")
    print(f"Dataset: {dataset_name.upper()} | MR: {missing_rate:.0%} | Outlier Rate: {outlier_rate:.0%} | Device: {device}")
    if save_path and os.path.exists(save_path) and os.path.getsize(save_path) > 100:
        print(f"[TUNING CACHE OK] Memuat riwayat tuning yang sudah ada: {save_path}")
        return pd.read_csv(save_path)

    # 1. Load and prepare validation data
    X_raw, _ = load_benchmark_dataset(dataset_name)
    X_scaled, _, _ = min_max_scale(X_raw)
    dim = X_scaled.shape[1]
    
    # Inject contamination
    X_contam, _ = inject_outliers(X_scaled, outlier_rate=outlier_rate, factor=5.0, seed=42)
    X_incomp, M_mask = introduce_missingness(X_contam, missing_rate=missing_rate, seed=42)
    
    records = []
    
    # 2. Evaluate Classical Baselines for Hierarchy Reference
    print(">>> 1. Mengevaluasi Baseline Klasik...")
    baselines = {
        'Zero': lambda: impute_zero(X_incomp, M_mask),
        'Mean': lambda: impute_mean(X_incomp, M_mask),
        'MICE': lambda: impute_mice(X_incomp, M_mask, max_iter=10)
    }
    for b_name, b_fn in baselines.items():
        t0 = time.time()
        X_imp, _ = b_fn()
        elapsed = time.time() - t0
        rmse_m = rmse_loss(X_scaled, X_imp, M_mask)
        mae_m = mae_loss(X_scaled, X_imp, M_mask)
        w_dist = compute_wasserstein_distance(X_scaled, X_imp)
        c_shift = compute_correlation_matrix_shift(X_scaled, X_imp)
        
        records.append({
            'Model': b_name,
            'Category': 'Classical Baseline',
            'Config': 'Default',
            'RMSE_Missing': round(rmse_m, 4),
            'MAE_Missing': round(mae_m, 4),
            'Wasserstein_Dist': round(w_dist, 4),
            'Corr_Shift': round(c_shift, 4),
            'Time_Sec': round(elapsed, 2)
        })
        print(f"    [{b_name:7s}] RMSE: {rmse_m:.4f} | W-Dist: {w_dist:.4f} | CorrShift: {c_shift:.4f} ({elapsed:.2f}s)")
        
    # 3. Tuning GAIN (Sesuai BESGAIN Table 2: alpha=100, lambda=0.4)
    print("\n>>> 2. Tuning GAIN (Variasi Alpha & Lambda Cosine Table 2 BESGAIN)...")
    gain_configs = [
        {'alpha': 50.0, 'lambda_cos': 0.4, 'hint_rate': 0.9, 'epochs': 100},
        {'alpha': 100.0, 'lambda_cos': 0.4, 'hint_rate': 0.9, 'epochs': 100},
        {'alpha': 100.0, 'lambda_cos': 0.2, 'hint_rate': 0.9, 'epochs': 100},
        {'alpha': 100.0, 'lambda_cos': 0.6, 'hint_rate': 0.9, 'epochs': 100},
    ]
    for cfg in gain_configs:
        t0 = time.time()
        m_gain = GAINImputer(dim=dim, alpha=cfg['alpha'], lambda_cos=cfg['lambda_cos'], hint_rate=cfg['hint_rate'], device=device)
        m_gain.fit(X_incomp, M_mask, epochs=cfg['epochs'], batch_size=128)
        X_imp = m_gain.impute(X_incomp, M_mask)
        elapsed = time.time() - t0
        
        rmse_m = rmse_loss(X_scaled, X_imp, M_mask)
        mae_m = mae_loss(X_scaled, X_imp, M_mask)
        w_dist = compute_wasserstein_distance(X_scaled, X_imp)
        c_shift = compute_correlation_matrix_shift(X_scaled, X_imp)
        
        cfg_str = f"alpha={cfg['alpha']}, lam={cfg['lambda_cos']}"
        records.append({
            'Model': 'GAIN',
            'Category': 'Standard Deep GAN',
            'Config': cfg_str,
            'RMSE_Missing': round(rmse_m, 4),
            'MAE_Missing': round(mae_m, 4),
            'Wasserstein_Dist': round(w_dist, 4),
            'Corr_Shift': round(c_shift, 4),
            'Time_Sec': round(elapsed, 2)
        })
        print(f"    [GAIN | {cfg_str:20s}] RMSE: {rmse_m:.4f} | W-Dist: {w_dist:.4f} | CorrShift: {c_shift:.4f} ({elapsed:.2f}s)")

    # 4. Tuning DMGAN (2025)
    print("\n>>> 3. Tuning DMGAN (Variasi Sub-Generator GN)...")
    dmgan_configs = [
        {'GN': 2, 'epochs': 100},
        {'GN': 3, 'epochs': 100}
    ]
    for cfg in dmgan_configs:
        t0 = time.time()
        X_imp = dmgan_impute(X_incomp, M_mask, GN=cfg['GN'], epochs=cfg['epochs'], batch_size=128, device=device)
        elapsed = time.time() - t0
        
        rmse_m = rmse_loss(X_scaled, X_imp, M_mask)
        mae_m = mae_loss(X_scaled, X_imp, M_mask)
        w_dist = compute_wasserstein_distance(X_scaled, X_imp)
        c_shift = compute_correlation_matrix_shift(X_scaled, X_imp)
        
        cfg_str = f"GN={cfg['GN']}, epochs={cfg['epochs']}"
        records.append({
            'Model': 'DMGAN',
            'Category': 'Multi-Generator GAN',
            'Config': cfg_str,
            'RMSE_Missing': round(rmse_m, 4),
            'MAE_Missing': round(mae_m, 4),
            'Wasserstein_Dist': round(w_dist, 4),
            'Corr_Shift': round(c_shift, 4),
            'Time_Sec': round(elapsed, 2)
        })
        print(f"    [DMGAN | {cfg_str:20s}] RMSE: {rmse_m:.4f} | W-Dist: {w_dist:.4f} | CorrShift: {c_shift:.4f} ({elapsed:.2f}s)")

    # 5. Tuning RO-GAIN (Proposed)
    print("\n>>> 4. Tuning RO-GAIN (Variasi Alpha & Adaptive Huber Quantile)...")
    ro_configs = [
        {'alpha': 50.0, 'lambda_cos': 0.4, 'quantile': 0.75, 'epochs': 100},
        {'alpha': 100.0, 'lambda_cos': 0.4, 'quantile': 0.75, 'epochs': 100},
        {'alpha': 100.0, 'lambda_cos': 0.4, 'quantile': 0.50, 'epochs': 100},
        {'alpha': 100.0, 'lambda_cos': 0.4, 'quantile': 0.90, 'epochs': 100},
    ]
    for cfg in ro_configs:
        t0 = time.time()
        m_ro = RobustGAINImputer(dim=dim, alpha=cfg['alpha'], lambda_cos=cfg['lambda_cos'], device=device)
        # Adapt robust loss quantile if customizable
        if hasattr(m_ro, 'robust_loss'):
            m_ro.robust_loss.quantile = cfg['quantile']
            
        m_ro.fit(X_incomp, M_mask, epochs=cfg['epochs'], batch_size=128)
        X_imp = m_ro.impute(X_incomp, M_mask)
        elapsed = time.time() - t0
        
        rmse_m = rmse_loss(X_scaled, X_imp, M_mask)
        mae_m = mae_loss(X_scaled, X_imp, M_mask)
        w_dist = compute_wasserstein_distance(X_scaled, X_imp)
        c_shift = compute_correlation_matrix_shift(X_scaled, X_imp)
        
        cfg_str = f"alpha={cfg['alpha']}, q={cfg['quantile']}"
        records.append({
            'Model': 'RO_GAIN',
            'Category': 'Proposed Robust GAN',
            'Config': cfg_str,
            'RMSE_Missing': round(rmse_m, 4),
            'MAE_Missing': round(mae_m, 4),
            'Wasserstein_Dist': round(w_dist, 4),
            'Corr_Shift': round(c_shift, 4),
            'Time_Sec': round(elapsed, 2)
        })
        print(f"    [RO_GAIN | {cfg_str:20s}] RMSE: {rmse_m:.4f} | W-Dist: {w_dist:.4f} | CorrShift: {c_shift:.4f} ({elapsed:.2f}s)")

    df_tuning = pd.DataFrame(records)
    
    # Save results
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_tuning.to_csv(save_path, index=False)
    print(f"\n[SUKSES] Hasil Hyperparameter Tuning tersimpan di: {save_path}")
    
    return df_tuning

def run_ablation_study(
    datasets: List[str] = ['concrete', 'breast'],
    missing_rate: float = 0.20,
    outlier_rate: float = 0.10,
    epochs: int = 100,
    save_path: str = r'D:\Experiment\Sept\results\ablation_study_results.csv',
    device: str = None
) -> pd.DataFrame:
    """
    Ablation Study Engine:
    Systematically deconstructs RO-GAIN to isolate and prove the individual
    and synergistic contributions of Adaptive Huber Loss and Inlier Weighting (MAD).
    Evaluates 4 model variants across 2 distinct task paradigms:
    1. Regression Task: Concrete (8 continuous physical features, R2 downstream)
    2. Classification Task: Breast Cancer (30 diagnostic features, ROC-AUC downstream)
    under severe contamination (MR 20%, OR 10% ± 5σ).
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
    print(f"\n{'='*80}")
    print(f"ABLATION STUDY: DECONSTRUCTING NOVELTY & CONTRIBUTIONS OF RO-GAIN")
    print(f"Datasets: {[d.upper() for d in datasets]} | Missing Rate: {missing_rate:.0%} | Outlier Rate: {outlier_rate:.0%}")
    print(f"Device: {device} | Iterations: {epochs} epochs")
    print(f"{'='*80}\n")
    
    ablation_variants = [
        {
            'variant_name': '1. Standard GAIN (Baseline)',
            'use_huber': False,
            'use_inlier_weight': False,
            'desc': 'MSE Loss (L2) + Bobot Seragam (W = 1)'
        },
        {
            'variant_name': '2. GAIN + Inlier Weighting',
            'use_huber': False,
            'use_inlier_weight': True,
            'desc': 'MSE Loss (L2) + Bobot Diskon MAD (W)'
        },
        {
            'variant_name': '3. GAIN + Adaptive Huber',
            'use_huber': True,
            'use_inlier_weight': False,
            'desc': 'Adaptive Huber Loss + Bobot Seragam (W = 1)'
        },
        {
            'variant_name': '4. Full RO-GAIN (Proposed)',
            'use_huber': True,
            'use_inlier_weight': True,
            'desc': 'Adaptive Huber Loss + Bobot Diskon MAD (W)'
        },
    ]
    
    records = []
    
    for ds_name in datasets:
        print(f"\n>>> [DATASET]: {ds_name.upper()} <<<")
        X_raw, y_raw = load_benchmark_dataset(ds_name)
        X_scaled, _, _ = min_max_scale(X_raw)
        dim = X_scaled.shape[1]
        task_type = 'classification' if ds_name in ['breast', 'credit', 'spam', 'wine'] else 'regression'
        
        # Inject severe contamination (outlier ± 5 sigma + missingness)
        X_contam, _ = inject_outliers(X_scaled, outlier_rate=outlier_rate, factor=5.0, seed=42)
        X_incomp, M_mask = introduce_missingness(X_contam, missing_rate=missing_rate, seed=42)
        
        b_size = 512 if len(X_scaled) > 2000 else 128
        
        baseline_rmse = None
        
        for v in ablation_variants:
            t0 = time.time()
            model = RobustGAINImputer(
                dim=dim, 
                alpha=10.0, 
                use_huber=v['use_huber'], 
                use_inlier_weight=v['use_inlier_weight'], 
                device=device
            )
            model.fit(X_incomp, M_mask, epochs=epochs, batch_size=b_size)
            X_imp = model.impute(X_incomp, M_mask)
            elapsed = time.time() - t0
            
            rmse_m = rmse_loss(X_scaled, X_imp, M_mask)
            mae_m = mae_loss(X_scaled, X_imp, M_mask)
            w_dist = compute_wasserstein_distance(X_scaled, X_imp)
            c_shift = compute_correlation_matrix_shift(X_scaled, X_imp)
            downstream = evaluate_downstream(X_scaled, y_raw, X_imp, y_raw, task_type=task_type)
            
            if baseline_rmse is None:
                baseline_rmse = rmse_m
                improv_rmse = 0.0
            else:
                improv_rmse = ((baseline_rmse - rmse_m) / baseline_rmse) * 100.0
            
            records.append({
                'Dataset': ds_name.upper(),
                'Varian Model': v['variant_name'],
                'Huber Loss': 'Ya' if v['use_huber'] else 'Tidak (MSE)',
                'Inlier Weighting': 'Ya (MAD)' if v['use_inlier_weight'] else 'Tidak (W=1)',
                'RMSE_Missing': round(rmse_m, 4),
                'MAE_Missing': round(mae_m, 4),
                'Wasserstein_Dist': round(w_dist, 4),
                'Corr_Shift': round(c_shift, 4),
                'Downstream_Score': round(downstream, 4),
                'Improv_RMSE_%': round(improv_rmse, 2),
                'Time_Sec': round(elapsed, 1)
            })
            print(f"  [{v['variant_name']:28s}] RMSE: {rmse_m:.4f} (Delta: {improv_rmse:+.2f}%) | W-Dist: {w_dist:.4f} | Downstream: {downstream:.4f} ({elapsed:.1f}s)")
            
    df_ablation = pd.DataFrame(records)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_ablation.to_csv(save_path, index=False)
    print(f"\n[SUKSES] Tabel Ablation Study tersimpan di: {save_path}")
    
    return df_ablation

