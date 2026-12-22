"""
Progress Tracker & Checkpoint Engine
Manages experiment progress atomically to allow seamless pause-and-resume.
"""

import os
import pickle
import pandas as pd
import numpy as np
import threading
import shutil
from datetime import datetime

class ExperimentTracker:
    def __init__(self, filepath_pkl: str = r'D:\Experiment\Sept\results\master_experiment_results.pkl', auto_backup: bool = True):
        self.filepath_pkl = filepath_pkl
        self.filepath_csv = filepath_pkl.replace('.pkl', '.csv')
        self.backup_dir = os.path.join(os.path.dirname(self.filepath_pkl), 'backups')
        self.samples_dir = os.path.join(os.path.dirname(self.filepath_pkl), 'imputed_samples')
        
        os.makedirs(os.path.dirname(self.filepath_pkl), exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)
        os.makedirs(self.samples_dir, exist_ok=True)
        
        if auto_backup:
            self._create_timestamped_backup()
            
        self._lock = threading.Lock()
        self.df = self._load()

    def _create_timestamped_backup(self):
        """Creates a timestamped backup of the existing checkpoint files (Option A)."""
        if os.path.exists(self.filepath_csv) and os.path.getsize(self.filepath_csv) > 100:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_csv = os.path.join(self.backup_dir, f'master_results_backup_{timestamp}.csv')
            backup_pkl = os.path.join(self.backup_dir, f'master_results_backup_{timestamp}.pkl')
            try:
                shutil.copy2(self.filepath_csv, backup_csv)
                if os.path.exists(self.filepath_pkl):
                    shutil.copy2(self.filepath_pkl, backup_pkl)
                print(f"[TRACKER BACKUP] Cadangan checkpoint berhasil dibuat: {os.path.basename(backup_csv)}")
            except Exception as e:
                print(f"[TRACKER BACKUP WARNING] Gagal membuat cadangan: {e}")

    def _enforce_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enforces strict floating/integer types on all numeric columns to prevent object dtype bugs."""
        if df.empty:
            return df
            
        if 'fold' in df.columns and 'Rep' not in df.columns:
            df['Rep'] = df['fold']
        elif 'Rep' in df.columns and 'fold' not in df.columns:
            df['fold'] = df['Rep']
            
        num_cols = [
            'missing_rate', 'outlier_rate', 'Rep', 'fold', 'rmse_missing', 
            'rmse_all', 'mae_missing', 'execution_time_sec', 'downstream_score',
            'wasserstein_dist', 'corr_shift'
        ]
        for col in num_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
            else:
                df[col] = 0.0

        str_cols = ['dataset', 'task_type', 'method']
        for col in str_cols:
            if col in df.columns:
                df[col] = df[col].astype(str)
                
        return df

    def _load(self) -> pd.DataFrame:
        df = None
        if os.path.exists(self.filepath_pkl):
            try:
                with open(self.filepath_pkl, 'rb') as f:
                    df = pickle.load(f)
            except Exception:
                pass
        if df is None and os.path.exists(self.filepath_csv):
            try:
                df = pd.read_csv(self.filepath_csv)
            except Exception:
                pass
                
        if df is None:
            df = pd.DataFrame(columns=[
                'dataset', 'task_type', 'missing_rate', 'outlier_rate',
                'method', 'Rep', 'fold', 'rmse_missing', 'rmse_all', 'mae_missing',
                'execution_time_sec', 'downstream_score', 'wasserstein_dist', 'corr_shift'
            ])
        else:
            if 'fold' in df.columns and 'Rep' not in df.columns:
                df['Rep'] = df['fold']
            df = self._enforce_types(df)
            
        return df

    def is_completed(self, dataset: str, missing_rate: float, outlier_rate: float, 
                     method: str, fold: int, require_metrics: bool = True) -> bool:
        """
        Checks if a run is completed.
        If require_metrics=True, it also verifies that 'corr_shift' and 'wasserstein_dist'
        are present and > 0, ensuring incomplete legacy rows get seamlessly recomputed.
        """
        with self._lock:
            if self.df.empty:
                return False
                
            rep_col = 'Rep' if 'Rep' in self.df.columns else 'fold'
            cond = (
                (self.df['dataset'] == dataset) &
                (np.isclose(self.df['missing_rate'], missing_rate)) &
                (np.isclose(self.df['outlier_rate'], outlier_rate)) &
                (self.df['method'] == method) &
                (self.df[rep_col] == fold)
            )
            
            sub = self.df[cond]
            if sub.empty:
                return False
                
            if require_metrics:
                row = sub.iloc[0]
                # Check if metrics are recorded and non-zero
                w_val = float(row.get('wasserstein_dist', 0.0))
                c_val = float(row.get('corr_shift', 0.0))
                if w_val <= 1e-6 or c_val <= 1e-6:
                    return False  # Incomplete, needs recomputation
                    
            return True

    def record_result(self, dataset: str, task_type: str, missing_rate: float, outlier_rate: float, 
                      method: str, fold: int, rmse_missing: float, rmse_all: float, 
                      mae_missing: float, execution_time_sec: float, downstream_score: float,
                      wasserstein_dist: float = 0.0, corr_shift: float = 0.0):
        with self._lock:
            rep_col = 'Rep' if 'Rep' in self.df.columns else 'fold'
            # Remove previous row if recalculating/updating
            if not self.df.empty:
                cond = (
                    (self.df['dataset'] == dataset) &
                    (np.isclose(self.df['missing_rate'], missing_rate)) &
                    (np.isclose(self.df['outlier_rate'], outlier_rate)) &
                    (self.df['method'] == method) &
                    (self.df[rep_col] == fold)
                )
                self.df = self.df[~cond]

            new_row = pd.DataFrame([{
                'dataset': str(dataset),
                'task_type': str(task_type),
                'missing_rate': float(missing_rate),
                'outlier_rate': float(outlier_rate),
                'method': str(method),
                'Rep': int(fold),
                'fold': int(fold),
                'rmse_missing': float(rmse_missing),
                'rmse_all': float(rmse_all),
                'mae_missing': float(mae_missing),
                'execution_time_sec': float(execution_time_sec),
                'downstream_score': float(downstream_score),
                'wasserstein_dist': float(wasserstein_dist),
                'corr_shift': float(corr_shift)
            }])

            self.df = pd.concat([self.df, new_row], ignore_index=True)
            self.df = self._enforce_types(self.df)
            self._save_unlocked()

    def save_imputed_sample(self, dataset: str, missing_rate: float, outlier_rate: float, 
                            fold: int, sample_dict: dict):
        """
        Saves reconstructed arrays (e.g. for Concrete and Spam under extreme stress)
        as compressed .npz files for future scatter plots or feature-level visualization.
        """
        fname = f"{dataset}_mr{int(missing_rate*100)}_or{int(outlier_rate*100)}_f{fold}.npz"
        out_path = os.path.join(self.samples_dir, fname)
        np.savez_compressed(out_path, **sample_dict)

    def get_result(self, dataset: str, missing_rate: float, outlier_rate: float, method: str, fold: int):
        with self._lock:
            rep_col = 'Rep' if 'Rep' in self.df.columns else 'fold'
            cond = (
                (self.df['dataset'] == dataset) &
                (np.isclose(self.df['missing_rate'], missing_rate)) &
                (np.isclose(self.df['outlier_rate'], outlier_rate)) &
                (self.df['method'] == method) &
                (self.df[rep_col] == fold)
            )
            sub = self.df[cond]
            if not sub.empty:
                return sub.iloc[0].to_dict()
            return None

    def _save_unlocked(self):
        self.df = self._enforce_types(self.df)
        with open(self.filepath_pkl, 'wb') as f:
            pickle.dump(self.df, f)
        self.df.to_csv(self.filepath_csv, index=False)

    def save(self):
        with self._lock:
            self._save_unlocked()

    def get_master_df(self) -> pd.DataFrame:
        with self._lock:
            df = self._enforce_types(self.df.copy())
            if 'fold' in df.columns:
                df['Rep'] = df['fold']
            return df

class TaskImputationTracker:
    """
    Dedicated checkpoint tracker for Notebook 02 (Task Imputation)
    Tracking variations across missing rates (10% to 50%) and methods.
    """
    def __init__(self, filepath_pkl: str = r'D:\Experiment\Sept\results\task_imputation_checkpoint.pkl'):
        self.filepath_pkl = filepath_pkl
        self.filepath_csv = filepath_pkl.replace('.pkl', '.csv')
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.filepath_pkl), exist_ok=True)
        self.df = self._load()

    def _load(self) -> pd.DataFrame:
        df = None
        if os.path.exists(self.filepath_pkl):
            try:
                with open(self.filepath_pkl, 'rb') as f:
                    df = pickle.load(f)
            except Exception:
                pass
        if df is None and os.path.exists(self.filepath_csv):
            try:
                df = pd.read_csv(self.filepath_csv)
            except Exception:
                pass
        if df is None:
            return pd.DataFrame(columns=[
                'dataset', 'missing_rate', 'outlier_rate', 'method',
                'rmse_missing', 'rmse_all', 'mae_missing', 'execution_time_sec',
                'wasserstein_dist', 'corr_shift'
            ])
        if 'method' in df.columns:
            df['method'] = df['method'].replace({'RO-GAIN': 'RO_GAIN'})
            df = df.drop_duplicates(subset=['dataset', 'missing_rate', 'outlier_rate', 'method'], keep='last')
        return df

    def is_completed(self, dataset: str, missing_rate: float, outlier_rate: float, method: str) -> bool:
        method = 'RO_GAIN' if method in ['RO-GAIN', 'RO_GAIN'] else method
        with self._lock:
            if self.df.empty:
                return False
            cond = (
                (self.df['dataset'] == dataset) &
                (np.isclose(self.df['missing_rate'], missing_rate)) &
                (np.isclose(self.df['outlier_rate'], outlier_rate)) &
                (self.df['method'] == method)
            )
            return bool(cond.any())

    def record_result(self, dataset: str, missing_rate: float, outlier_rate: float, method: str,
                      rmse_missing: float, rmse_all: float, mae_missing: float, execution_time_sec: float,
                      wasserstein_dist: float = 0.0, corr_shift: float = 0.0):
        method = 'RO_GAIN' if method in ['RO-GAIN', 'RO_GAIN'] else method
        with self._lock:
            if not self.df.empty:
                cond = (
                    (self.df['dataset'] == dataset) &
                    (np.isclose(self.df['missing_rate'], missing_rate)) &
                    (np.isclose(self.df['outlier_rate'], outlier_rate)) &
                    (self.df['method'] == method)
                )
                self.df = self.df[~cond]

            new_row = pd.DataFrame([{
                'dataset': dataset,
                'missing_rate': float(missing_rate),
                'outlier_rate': float(outlier_rate),
                'method': method,
                'rmse_missing': float(rmse_missing),
                'rmse_all': float(rmse_all),
                'mae_missing': float(mae_missing),
                'execution_time_sec': float(execution_time_sec),
                'wasserstein_dist': float(wasserstein_dist),
                'corr_shift': float(corr_shift)
            }])

            self.df = pd.concat([self.df, new_row], ignore_index=True)
            self.save()

    def get_result(self, dataset: str, missing_rate: float, outlier_rate: float, method: str):
        method = 'RO_GAIN' if method in ['RO-GAIN', 'RO_GAIN'] else method
        with self._lock:
            cond = (
                (self.df['dataset'] == dataset) &
                (np.isclose(self.df['missing_rate'], missing_rate)) &
                (np.isclose(self.df['outlier_rate'], outlier_rate)) &
                (self.df['method'] == method)
            )
            sub = self.df[cond]
            if not sub.empty:
                return sub.iloc[0].to_dict()
            return None

    def save(self):
        with open(self.filepath_pkl, 'wb') as f:
            pickle.dump(self.df, f)
        self.df.to_csv(self.filepath_csv, index=False)

    def get_master_df(self) -> pd.DataFrame:
        return self.df.copy()

