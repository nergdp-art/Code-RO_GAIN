"""
Sept Imputation & Outlier Robustness Research Suite
Replication and Extension of GAIN (2018) and DMGAN (2025)
Robust Hybrid Imputation: Dynamic Multiple GAN with Missing Weight Integration
"""

__version__ = "1.1.0"

from src.models_gain import GAINImputer
from src.models_dmgan import dmgan_impute
from src.models_proposed import (
    AdaptiveHuberLoss,
    compute_inlier_weights,
    RobustGAINImputer,
    RobustNNGAINImputer,
    RobustDynamicMultipleGAN,
    MixedTypeImputerWrapper
)
from src.datasets import (
    load_benchmark_dataset,
    introduce_missingness,
    inject_outliers,
    get_feature_types
)
from src.metrics import (
    min_max_scale,
    rmse_loss,
    rmse_all,
    mae_loss,
    compute_wasserstein_distance,
    compute_correlation_matrix_shift
)
