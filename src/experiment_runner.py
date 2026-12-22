"""
Experiment Runner Engine
Handles multi-dataset, multi-scenario, multi-fold imputation experiments with:
1. Table 2 BESGAIN (Qin et al., 2025) standardized parameters.
2. Atomic resume and checkpoint verification via ExperimentTracker.
3. Real-time rich tqdm progress bar and formatted summary outputs.
"""

import os
import sys

# Tambahkan root path proyek (d:\Experiment\Sept) ke sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import time
import threading
import torch
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.model_selection import KFold
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor

from src.datasets import load_benchmark_dataset, introduce_missingness, inject_outliers
from src.metrics import (
    min_max_scale,
    rmse_loss,
    rmse_all,
    mae_loss,
    compute_wasserstein_distance,
    compute_correlation_matrix_shift,
    evaluate_downstream
)
from src.tracker import ExperimentTracker
from src.baselines import impute_zero, impute_mean, impute_mice
from src.models_gain import GAINImputer
from src.models_dmgan import dmgan_impute
from src.models_proposed import RobustGAINImputer, RobustDynamicMultipleGAN, MixedTypeImputerWrapper

DEFAULT_SCENARIOS = [
    (0.10, 0.00, 'Replikasi MR 10%'),
    (0.20, 0.00, 'Baseline Bersih MR 20%'),
    (0.30, 0.00, 'Replikasi MR 30%'),
    (0.40, 0.00, 'Replikasi MR 40%'),
    (0.50, 0.00, 'Replikasi MR 50%'),
    (0.20, 0.02, 'Outlier Stress 2%'),
    (0.20, 0.04, 'Outlier Stress 4%'),
    (0.20, 0.06, 'Outlier Stress 6%'),
    (0.20, 0.08, 'Outlier Stress 8%'),
    (0.20, 0.10, 'Outlier Stress 10%'),
]

DEFAULT_METHODS = ['Zero', 'Mean', 'MICE', 'GAIN', 'DMGAN', 'RO_GAIN']

DATASET_OPTIMAL_PARAMS = {
    'concrete': {
        'alpha': 175.0,
        'lambda_cos': 0.45,
        'hint_rate': 0.50,
        'batch_size': 16,
        'epochs': 100
    },
    'breast': {
        'alpha': 100.0,
        'lambda_cos': 0.40,
        'hint_rate': 0.90,
        'batch_size': 32,
        'epochs': 100
    },
    'credit': {
        'alpha': 100.0,
        'lambda_cos': 0.40,
        'hint_rate': 0.90,
        'batch_size': 512,
        'epochs': 100
    },
    'spam': {
        'alpha': 100.0,
        'lambda_cos': 0.40,
        'hint_rate': 0.90,
        'batch_size': 128,
        'epochs': 150
    },
    'real_estate': {
        'alpha': 100.0,
        'lambda_cos': 0.40,
        'hint_rate': 0.90,
        'batch_size': 32,
        'epochs': 100
    },
    'bupa': {
        'alpha': 100.0,
        'lambda_cos': 0.40,
        'hint_rate': 0.90,
        'batch_size': 32,
        'epochs': 100
    }
}

def execute_imputation(
    method: str,
    X_incomp: np.ndarray,
    M_mask: np.ndarray,
    device: torch.device,
    dataset_name: str = 'concrete',
    n_epochs: int = 150
) -> Tuple[np.ndarray, float]:
    """
    Menjalankan algoritma imputasi dengan parameter adaptif hasil optimasi BES (Qin et al., 2025).
    """
    dim = X_incomp.shape[1]
    
    cfg = DATASET_OPTIMAL_PARAMS.get(dataset_name, {
        'alpha': 100.0, 'lambda_cos': 0.4, 'hint_rate': 0.9, 'batch_size': 128, 'epochs': n_epochs
    })
    b_size = cfg['batch_size']
    alpha_val = cfg['alpha']
    lambda_val = cfg['lambda_cos']
    hint_val = cfg['hint_rate']
    epochs_val = cfg.get('epochs', n_epochs)
    
    t0 = time.time()
    if method == 'Zero':
        X_imp, _ = impute_zero(X_incomp, M_mask)
    elif method == 'Mean':
        X_imp, _ = impute_mean(X_incomp, M_mask)
    elif method == 'MICE':
        X_imp, _ = impute_mice(X_incomp, M_mask, max_iter=10)
    elif method == 'GAIN':
        # Arsitektur & parameter teroptimasi BES
        model = GAINImputer(dim=dim, alpha=alpha_val, lambda_cos=lambda_val, hint_rate=hint_val, device=device)
        model.fit(X_incomp, M_mask, epochs=epochs_val, batch_size=b_size)
        X_imp = model.impute(X_incomp, M_mask)
    elif method == 'DMGAN':
        X_imp = dmgan_impute(X_incomp, M_mask, GN=2, epochs=epochs_val, batch_size=b_size, device=device)
    elif method == 'RO_GAIN':
        # Usulan RO-GAIN: Parameter BES + Dual Shield (Adaptive Huber + MAD Inlier Weighting)
        model = RobustGAINImputer(dim=dim, alpha=alpha_val, lambda_cos=lambda_val, hint_rate=hint_val, device=device)
        model.fit(X_incomp, M_mask, epochs=epochs_val, batch_size=b_size)
        X_imp = model.impute(X_incomp, M_mask)
    elif method in ['RO_DMGAN', 'RO-DMGAN']:
        # Usulan Hibrida Penuh: Dynamic Multiple GAN + Missing Weight (MAD Inlier Weighting + Huber)
        model = RobustDynamicMultipleGAN(dim=dim, GN=2, alpha=alpha_val, lambda_cos=lambda_val, hint_rate=hint_val, epochs=epochs_val, batch_size=b_size, device=device)
        X_imp = model.fit_impute(X_incomp, M_mask)
    else:
        raise ValueError(f"Metode tidak dikenal: {method}")
        
    elapsed = time.time() - t0
    return X_imp, elapsed

def get_feature_types(X: np.ndarray, categorical_threshold: int = 15) -> Tuple[List[int], List[int]]:
    """
    Mengidentifikasi indeks fitur numerik dan kategorik/diskrit berdasarkan jumlah unique values.
    """
    num_idx = []
    cat_idx = []
    for j in range(X.shape[1]):
        unique_vals = np.unique(X[:, j])
        if len(unique_vals) <= categorical_threshold:
            cat_idx.append(j)
        else:
            num_idx.append(j)
    return num_idx, cat_idx

def project_discrete_features(X_imputed: np.ndarray, M_mask: np.ndarray, cat_indices: list, cat_levels: dict) -> np.ndarray:
    """
    Memproyeksikan imputasi fitur diskrit/kategorik ke level kategori yang valid (sesuai standar GAIN).
    """
    X_proj = X_imputed.copy()
    for j in cat_indices:
        levels = cat_levels.get(j)
        if levels is not None and len(levels) > 0:
            missing_idx = (M_mask[:, j] == 0)
            if np.any(missing_idx):
                vals = X_proj[missing_idx, j]
                nearest_idx = np.argmin(np.abs(vals[:, None] - levels[None, :]), axis=1)
                X_proj[missing_idx, j] = levels[nearest_idx]
    return X_proj

def run_experiment_stage(
    target_datasets: List[str],
    scenarios: List[Tuple[float, float, str]] = DEFAULT_SCENARIOS,
    methods: List[str] = DEFAULT_METHODS,
    n_splits: int = 5,
    n_epochs: int = 150,
    max_workers: int = 3,
    force_recompute: bool = False,
    device_str: Optional[str] = None
) -> pd.DataFrame:
    """
    Eksekusi Eksperimen Sesuai Metodologi Paper GAIN/BALD:
    1. Task Imputasi: Dijalankan pada FULL DATA (seluruh sampel N) dengan n_splits repetisi acak.
    2. Discrete Feature Handling: Proyeksi kategori sesuai standar GAIN.
    3. Task Prediksi Hilir: Menggunakan 5-Fold Cross Validation bebas data leakage.
    4. Resume cerdas (checkpointing) atomic ke disk.
    """
    if device_str is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)
        
    tracker = ExperimentTracker()
    
    # Jika force_recompute diminta untuk dataset ini, bersihkan baris sebelumnya di memori
    if force_recompute:
        for ds in target_datasets:
            before_len = len(tracker.df)
            tracker.df = tracker.df[tracker.df['dataset'] != ds]
            after_len = len(tracker.df)
            tracker.save()
            print(f"[CHECKPOINT RESET] {before_len - after_len} data lama '{ds}' dihapus untuk komputasi nyata dari awal.")
            
    total_runs = len(target_datasets) * len(scenarios) * len(methods) * n_splits
    print(f"\n{'='*80}")
    print(f"EXPERIMENT RUNNER (FULL DATA IMPUTATION + 5-FOLD DOWNSTREAM CV)")
    print(f"Datasets: {[d.upper() for d in target_datasets]} | Metode: {methods}")
    print(f"Device  : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Total Target Run: {total_runs} Run ({n_splits} Repetisi / Skenario)")
    print(f"{'='*80}\n")
    
    pbar = tqdm(total=total_runs, desc="Staged Progress", unit="run")
    pbar_lock = threading.Lock()
    sample_lock = threading.Lock()
    
    runs_executed = 0
    runs_skipped = 0
    
    for dataset_name in target_datasets:
        X_raw, y_raw = load_benchmark_dataset(dataset_name)
        task_type = 'regression' if dataset_name in ['concrete', 'real_estate'] else 'classification'
        
        # 1. Normalisasi Min-Max pada Full Dataset
        X_scaled, col_min, col_max = min_max_scale(X_raw)
        
        # 2. Identifikasi Fitur Diskrit / Kategorik (sesuai GAIN standard)
        num_idx, cat_idx = get_feature_types(X_scaled, categorical_threshold=15)
        cat_levels = {}
        for j in cat_idx:
            cat_levels[j] = np.unique(X_scaled[:, j])
            
        for mr, or_rate, scen_name in scenarios:
            for rep in range(1, n_splits + 1):
                seed_run = 42 + rep
                
                # Injeksi Outlier (eksklusif fitur kontinu) & Missingness pada FULL DATA
                X_contam, _ = inject_outliers(X_scaled, outlier_rate=or_rate, factor=5.0, seed=seed_run, continuous_cols=num_idx)
                X_incomp, M_mask = introduce_missingness(X_contam, missing_rate=mr, seed=seed_run)
                
                # Simpan sampel matriks representatif (OR 10% Rep 1)
                save_matrix = (dataset_name in ['concrete', 'spam', 'breast']) and np.isclose(or_rate, 0.10) and (rep == 1)
                samples_dict = {'X_true': X_scaled, 'X_incomp': X_incomp, 'M_mask': M_mask} if save_matrix else None
                
                def _run_single_method(method):
                    nonlocal runs_executed, runs_skipped
                    # 1. VERIFIKASI CHECKPOINT CERDAS
                    if tracker.is_completed(dataset_name, mr, or_rate, method, rep, require_metrics=True):
                        res = tracker.get_result(dataset_name, mr, or_rate, method, rep)
                        with pbar_lock:
                            runs_skipped += 1
                            pbar.update(1)
                            pbar.set_postfix({
                                'DS': dataset_name[:4],
                                'M': method[:6],
                                'Rep': rep,
                                'Status': 'SKIP (CP OK)',
                                'RMSE': f"{res.get('rmse_missing', 0.0):.4f}"
                            })
                        return
                        
                    # 2. EKSEKUSI NYATA MODEL PADA FULL DATA
                    try:
                        X_imputed, elapsed = execute_imputation(method, X_incomp, M_mask, device, dataset_name=dataset_name, n_epochs=n_epochs)
                        
                        # Proyeksi Diskrit jika ada kolom kategorik (standar GAIN)
                        if len(cat_idx) > 0:
                            X_imputed = project_discrete_features(X_imputed, M_mask, cat_idx, cat_levels)
                            
                        # Metrik Error Rekonstruksi (pada missing entries)
                        rmse_m = rmse_loss(X_scaled, X_imputed, M_mask)
                        rmse_a = rmse_all(X_scaled, X_imputed)
                        mae_m = mae_loss(X_scaled, X_imputed, M_mask)
                        
                        # Metrik Pelestarian Distribusi & Kovariansi
                        w_dist = compute_wasserstein_distance(X_scaled, X_imputed)
                        c_shift = compute_correlation_matrix_shift(X_scaled, X_imputed)
                        
                        # Utilitas Hilir dengan 5-Fold Cross Validation (Bebas Data Leakage)
                        from src.metrics import evaluate_downstream_cv
                        downstream_score = evaluate_downstream_cv(X_imputed, y_raw, task_type=task_type, n_splits=5, seed=seed_run)
                        
                        # Rekam ke Checkpoint secara Atomic (Langsung Tulis Disk, Thread-Safe)
                        tracker.record_result(
                            dataset=dataset_name,
                            task_type=task_type,
                            missing_rate=mr,
                            outlier_rate=or_rate,
                            method=method,
                            fold=rep,
                            rmse_missing=rmse_m,
                            rmse_all=rmse_a,
                            mae_missing=mae_m,
                            execution_time_sec=elapsed,
                            downstream_score=downstream_score,
                            wasserstein_dist=w_dist,
                            corr_shift=c_shift
                        )
                        
                        if samples_dict is not None:
                            with sample_lock:
                                samples_dict[f'X_imp_{method}'] = X_imputed
                                tracker.save_imputed_sample(dataset_name, mr, or_rate, rep, samples_dict)
                                
                        with pbar_lock:
                            runs_executed += 1
                            pbar.update(1)
                            pbar.set_postfix({
                                'DS': dataset_name[:4],
                                'M': method[:6],
                                'Rep': rep,
                                'MR': f"{int(mr*100)}%",
                                'OR': f"{int(or_rate*100)}%",
                                'RMSE': f"{rmse_m:.4f}",
                                'EMD': f"{w_dist:.4f}",
                                'Sec': f"{elapsed:.1f}s"
                            })
                            tqdm.write(
                                f"[{dataset_name.upper():8s} | MR {int(mr*100):2d}% | OR {int(or_rate*100):2d}% | Rep {rep}] "
                                f"{method:7s} -> RMSE: {rmse_m:.4f} | EMD: {w_dist:.4f} | Shift: {c_shift:.2f} | "
                                f"Score: {downstream_score:.4f} ({elapsed:.1f}s) [CHECKPOINT OK]"
                            )
                            
                    except Exception as e:
                        with pbar_lock:
                            tqdm.write(f"[ERROR] Gagal pada {dataset_name} {method} Rep {rep}: {e}")
                            pbar.update(1)

                if max_workers > 1:
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        list(executor.map(_run_single_method, methods))
                else:
                    for method in methods:
                        _run_single_method(method)

    pbar.close()
    print(f"\n{'='*80}")
    print(f"[SELESAI] Tahap Eksperimen Selesai!")
    print(f"Total Dieksekusi Baru : {runs_executed} run")
    print(f"Total Di-Skip via CP  : {runs_skipped} run")
    print(f"File Checkpoint Aktif : {tracker.filepath_csv} ({len(tracker.get_master_df())} baris tersimpan)")
    print(f"{'='*80}\n")
    
    return tracker.get_master_df()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run staged experiments")
    parser.add_argument('--dataset', type=str, default='breast', help="Dataset name to run")
    parser.add_argument('--force-recompute', action='store_true', help="Force recompute dataset from scratch")
    parser.add_argument('--epochs', type=int, default=150, help="Number of training epochs")
    args = parser.parse_args()
    
    run_experiment_stage([args.dataset], force_recompute=args.force_recompute, n_epochs=args.epochs)
