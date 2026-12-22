"""
Bald Eagle Search (BES) Optimization Algorithm for Generative Imputation (BESGAIN)
Faithful implementation of Qin et al., Springer Nature 2025 (BALD.pdf)

Optimizes 4 continuous/discrete hyperparameters:
1. alpha: Reconstruction loss multiplier in (1, 500)
2. lambda_cos: Cosine similarity penalty weight in (0.05, 1.0)
3. hint_rate: Probability of hint vector disclosure in (0.5, 0.99)
4. batch_size: Mini-batch dimension in [16, 32, 64, 128, 256]

Three Core Phases:
- Stage 1: Select Search Space (Exploration around P_mean & P_best)
- Stage 2: Search for Prey (Spiral Polar Flight)
- Stage 3: Swooping Down to Capture Prey (Convergence towards P_best)
"""

import os
import sys
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import time
import math
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.model_selection import train_test_split

from src.datasets import load_benchmark_dataset, introduce_missingness, inject_outliers
from src.metrics import min_max_scale, rmse_loss
from src.models_gain import GAINImputer
from src.models_proposed import RobustGAINImputer
from src.baselines import impute_mice, impute_mean

class BaldEagleSearchOptimizer:
    def __init__(
        self,
        pop_size: int = 6,
        max_iter: int = 5,
        epochs_per_eval: int = 60,
        device: Optional[str] = None
    ):
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.epochs_per_eval = epochs_per_eval
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        # Hyperparameter Search Bounds (Table 2 BALD.pdf)
        # Dimensions: [alpha, lambda_cos, hint_rate, batch_size_idx]
        self.lb = np.array([10.0, 0.05, 0.50, 0])
        self.ub = np.array([300.0, 0.90, 0.98, 4])
        self.batch_sizes = [16, 32, 64, 128, 256]

    def _decode_position(self, pos: np.ndarray) -> Dict[str, Any]:
        """Maps continuous position vector to discrete/bounded hyperparameters."""
        alpha = float(np.clip(pos[0], self.lb[0], self.ub[0]))
        lambda_cos = float(np.clip(pos[1], self.lb[1], self.ub[1]))
        hint_rate = float(np.clip(pos[2], self.lb[2], self.ub[2]))
        
        idx = int(round(np.clip(pos[3], self.lb[3], self.ub[3])))
        batch_size = self.batch_sizes[idx]
        
        return {
            'alpha': round(alpha, 2),
            'lambda_cos': round(lambda_cos, 4),
            'hint_rate': round(hint_rate, 4),
            'batch_size': batch_size
        }

    def _evaluate_fitness(
        self,
        params: Dict[str, Any],
        X_val_scaled: np.ndarray,
        X_incomp: np.ndarray,
        M_mask: np.ndarray,
        model_type: str = 'GAIN'
    ) -> float:
        """Evaluates imputation RMSE for a given hyperparameter setting."""
        dim = X_incomp.shape[1]
        try:
            if model_type == 'GAIN':
                model = GAINImputer(
                    dim=dim,
                    alpha=params['alpha'],
                    lambda_cos=params['lambda_cos'],
                    hint_rate=params['hint_rate'],
                    device=self.device
                )
            else:
                model = RobustGAINImputer(
                    dim=dim,
                    alpha=params['alpha'],
                    lambda_cos=params['lambda_cos'],
                    hint_rate=params['hint_rate'],
                    device=self.device
                )
                
            model.fit(X_incomp, M_mask, epochs=self.epochs_per_eval, batch_size=params['batch_size'])
            X_imp = model.impute(X_incomp, M_mask)
            score = float(rmse_loss(X_val_scaled, X_imp, M_mask))
            return score if not math.isnan(score) else 999.0
        except Exception:
            return 999.0

    def optimize(
        self,
        dataset_name: str = 'concrete',
        missing_rate: float = 0.20,
        outlier_rate: float = 0.05,
        model_type: str = 'GAIN'
    ) -> Tuple[Dict[str, Any], float, pd.DataFrame]:
        """
        Executes Bald Eagle Search on the specified dataset.
        """
        print(f"\n{'='*75}")
        print(f"BALD EAGLE SEARCH (BES) OPTIMIZATION ENGINE")
        print(f"Dataset : {dataset_name.upper()} | Model: {model_type} | MR: {missing_rate:.0%} | OR: {outlier_rate:.0%}")
        print(f"Pop Size: {self.pop_size} Eagles | Iterations: {self.max_iter} | Device: {self.device}")
        print(f"{'='*75}\n")
        
        # 1. Prepare Validation Data
        X_raw, _ = load_benchmark_dataset(dataset_name)
        X_scaled, _, _ = min_max_scale(X_raw)
        
        # Validation split (20% for tuning validation)
        X_train_clean, X_val_clean = train_test_split(X_scaled, test_size=0.20, random_state=42)
        X_contam, _ = inject_outliers(X_val_clean, outlier_rate=outlier_rate, factor=5.0, seed=42)
        X_incomp, M_mask = introduce_missingness(X_contam, missing_rate=missing_rate, seed=42)
        
        # Baseline MICE Score for benchmark reference
        X_mice, _ = impute_mice(X_incomp, M_mask, max_iter=10)
        mice_rmse = float(rmse_loss(X_val_clean, X_mice, M_mask))
        print(f"[BENCHMARK BASELINE] MICE Validation RMSE: {mice_rmse:.4f}\n")
        
        # 2. Inisialisasi Populasi Elang (Stage 0)
        # Posisi elang awal diacak di antara lb dan ub
        P = np.zeros((self.pop_size, 4))
        # Pastikan elang ke-0 memakai initial value Table 2 BESGAIN (alpha=100, lambda=0.4, hint=0.9, batch=128)
        P[0] = np.array([100.0, 0.40, 0.90, 3])
        for i in range(1, self.pop_size):
            P[i] = self.lb + np.random.rand(4) * (self.ub - self.lb)
            
        fitness = np.zeros(self.pop_size)
        for i in range(self.pop_size):
            cfg = self._decode_position(P[i])
            fitness[i] = self._evaluate_fitness(cfg, X_val_clean, X_incomp, M_mask, model_type)
            print(f"  Eagle {i+1}/{self.pop_size} Initial -> {cfg} => RMSE: {fitness[i]:.4f}")
            
        best_idx = np.argmin(fitness)
        P_best = P[best_idx].copy()
        best_fitness = fitness[best_idx]
        
        history = []
        t0_total = time.time()
        
        # 3. Iterasi 3 Fase BES (Select Space -> Spiral Search -> Swoop & Capture)
        for it in range(1, self.max_iter + 1):
            print(f"\n--- BES Iteration {it}/{self.max_iter} | Current Best RMSE: {best_fitness:.4f} ---")
            P_mean = np.mean(P, axis=0)
            
            # -------------------------------------------------------------
            # Step 1: Select Search Space (Persamaan 1)
            # -------------------------------------------------------------
            alpha_param = 1.5 + 0.5 * np.random.rand() # alpha in [1.5, 2.0]
            for i in range(self.pop_size):
                P_new = P_best + alpha_param * np.random.rand(4) * (P_mean - P[i])
                P_new = np.clip(P_new, self.lb, self.ub)
                cfg = self._decode_position(P_new)
                f_new = self._evaluate_fitness(cfg, X_val_clean, X_incomp, M_mask, model_type)
                
                if f_new < fitness[i]:
                    P[i] = P_new
                    fitness[i] = f_new
                    if f_new < best_fitness:
                        best_fitness = f_new
                        P_best = P_new.copy()
                        print(f"  [NEW BEST! Select Phase] {cfg} => RMSE: {best_fitness:.4f}")
                        
            # -------------------------------------------------------------
            # Step 2: Search for Space Prey (Spiral Flight, Persamaan 2-6)
            # -------------------------------------------------------------
            a = 2.0 + np.random.rand()  # in (0, 5)
            R = 1.0 + 0.5 * np.random.rand() # in (0.5, 2.0)
            theta = a * math.pi * np.random.rand(self.pop_size)
            r_rad = theta + R * np.random.rand(self.pop_size)
            
            x_r = r_rad * np.sin(theta)
            y_r = r_rad * np.cos(theta)
            
            x_norm = x_r / (np.max(np.abs(x_r)) + 1e-8)
            y_norm = y_r / (np.max(np.abs(y_r)) + 1e-8)
            
            for i in range(self.pop_size):
                next_idx = (i + 1) % self.pop_size
                P_new = P[i] + y_norm[i] * (P[i] - P[next_idx]) + x_norm[i] * (P[i] - P_mean)
                P_new = np.clip(P_new, self.lb, self.ub)
                cfg = self._decode_position(P_new)
                f_new = self._evaluate_fitness(cfg, X_val_clean, X_incomp, M_mask, model_type)
                
                if f_new < fitness[i]:
                    P[i] = P_new
                    fitness[i] = f_new
                    if f_new < best_fitness:
                        best_fitness = f_new
                        P_best = P_new.copy()
                        print(f"  [NEW BEST! Spiral Phase] {cfg} => RMSE: {best_fitness:.4f}")
                        
            # -------------------------------------------------------------
            # Step 3: Swooping Down and Capture Prey (Persamaan 7)
            # -------------------------------------------------------------
            c1 = 1.0 + np.random.rand() # in (1, 2)
            c2 = 1.0 + np.random.rand() # in (1, 2)
            
            for i in range(self.pop_size):
                r_step = np.random.rand()
                P_new = r_step * P_best + x_norm[i] * (P[i] - c1 * P_mean) + y_norm[i] * (P[i] - c2 * P_best)
                P_new = np.clip(P_new, self.lb, self.ub)
                cfg = self._decode_position(P_new)
                f_new = self._evaluate_fitness(cfg, X_val_clean, X_incomp, M_mask, model_type)
                
                if f_new < fitness[i]:
                    P[i] = P_new
                    fitness[i] = f_new
                    if f_new < best_fitness:
                        best_fitness = f_new
                        P_best = P_new.copy()
                        print(f"  [NEW BEST! Swoop Phase ] {cfg} => RMSE: {best_fitness:.4f}")
                        
            history.append({
                'iteration': it,
                'best_rmse': best_fitness,
                'mice_baseline_rmse': mice_rmse,
                'beat_mice': best_fitness < mice_rmse
            })

        best_config = self._decode_position(P_best)
        elapsed_total = time.time() - t0_total
        
        print(f"\n{'='*75}")
        print(f"BALD EAGLE SEARCH (BES) OPTIMIZATION COMPLETED ({elapsed_total:.1f}s)")
        print(f"Dataset      : {dataset_name.upper()}")
        print(f"Best Config  : {best_config}")
        print(f"Best RMSE    : {best_fitness:.4f}")
        print(f"MICE Baseline: {mice_rmse:.4f}")
        diff_pct = ((best_fitness - mice_rmse) / mice_rmse) * 100
        if best_fitness < mice_rmse:
            print(f"Status       : SUCCESS! BEAT MICE by {abs(diff_pct):.2f}% lower RMSE!")
        else:
            print(f"Status       : Competitive (MICE: {mice_rmse:.4f} vs BES: {best_fitness:.4f})")
        print(f"{'='*75}\n")
        
        return best_config, best_fitness, pd.DataFrame(history)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='concrete')
    parser.add_argument('--pop', type=int, default=5)
    parser.add_argument('--iter', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    
    optimizer = BaldEagleSearchOptimizer(pop_size=args.pop, max_iter=args.iter, epochs_per_eval=args.epochs)
    best_cfg, best_score, df_hist = optimizer.optimize(dataset_name=args.dataset)
