"""
GAIN: Generative Adversarial Imputation Nets (Yoon et al., ICML 2018)
Paper Reference: GAIN18.pdf
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

def xavier_init(m):
    if isinstance(m, nn.Linear):
        in_dim = m.weight.size(1)
        xavier_stddev = 1. / np.sqrt(in_dim / 2.0)
        nn.init.normal_(m.weight, std=xavier_stddev)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)

class GAIN_Generator(nn.Module):
    """
    Generator architecture from GAIN (Yoon et al., 2018)
    Input: Concatenation of masked data X and binary mask M (2 * dim)
    Output: Imputed vector (dim) in [0, 1] range
    """
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.fc3 = nn.Linear(dim, dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([x, m], dim=1)
        h1 = self.relu(self.fc1(inputs))
        h2 = self.relu(self.fc2(h1))
        return self.sigmoid(self.fc3(h2))

class GAIN_Discriminator(nn.Module):
    """
    Discriminator architecture from GAIN (Yoon et al., 2018)
    Input: Concatenation of reconstructed data X_hat and hint matrix H (2 * dim)
    Output: Probability vector (dim) that each component is observed
    """
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim * 2, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.fc3 = nn.Linear(dim, dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([x, h], dim=1)
        h1 = self.relu(self.fc1(inputs))
        h2 = self.relu(self.fc2(h1))
        return self.sigmoid(self.fc3(h2))

class GAINImputer:
    """
    Standard GAIN Imputer Pipeline matching original ICML 2018 specification.
    """
    def __init__(self, dim: int, alpha: float = 100.0, lambda_cos: float = 0.4, hint_rate: float = 0.9, lr: float = 0.001, device=None):
        self.dim = dim
        self.alpha = alpha
        self.lambda_cos = lambda_cos
        self.hint_rate = hint_rate
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.generator = GAIN_Generator(dim).to(self.device)
        self.discriminator = GAIN_Discriminator(dim).to(self.device)
        
        self.generator.apply(xavier_init)
        self.discriminator.apply(xavier_init)
        
        self.optimizer_g = optim.Adam(self.generator.parameters(), lr=lr)
        self.optimizer_d = optim.Adam(self.discriminator.parameters(), lr=lr)

    def fit(self, X_incomplete: np.ndarray, M_mask: np.ndarray, epochs: int = 200, batch_size: int = 128):
        n, d = X_incomplete.shape
        X_zero = np.nan_to_num(X_incomplete, nan=0.0)
        X_zero_tensor = torch.tensor(X_zero, dtype=torch.float32).to(self.device)
        M_tensor = torch.tensor(M_mask, dtype=torch.float32).to(self.device)
        epsilon = 1e-8
        
        history = {'g_loss': [], 'd_loss': []}
        
        for epoch in range(epochs):
            epoch_g_loss = 0.0
            epoch_d_loss = 0.0
            num_batches = 0
            
            indices = torch.randperm(n, device=self.device)
            for i in range(0, n, batch_size):
                batch_idx = indices[i:i + batch_size]
                x_b, m_b = X_zero_tensor[batch_idx], M_tensor[batch_idx]
                
                # Noise vector Z in [0, 0.01]
                z_b = torch.empty_like(x_b).uniform_(0.0, 0.01)
                x_input = m_b * x_b + (1.0 - m_b) * z_b
                
                # Generator output
                g_out = self.generator(x_input, m_b)
                x_hat = m_b * x_b + (1.0 - m_b) * g_out
                
                # Hint vector H with probability hint_rate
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
                mse_loss_g = torch.sum(m_b * (x_b - g_out) ** 2) / (torch.sum(m_b) + epsilon)
                
                # Cosine Similarity Penalty from BESGAIN (BALD.pdf)
                if self.lambda_cos > 0:
                    cos_sim = torch.nn.functional.cosine_similarity(m_b * x_b + epsilon, m_b * g_out + epsilon, dim=1)
                    loss_cos = torch.mean(1.0 - cos_sim)
                else:
                    loss_cos = 0.0
                
                loss_g = adv_loss_g + self.alpha * mse_loss_g + self.lambda_cos * loss_cos
                loss_g.backward()
                self.optimizer_g.step()
                
                epoch_g_loss = epoch_g_loss + loss_g.detach()
                epoch_d_loss = epoch_d_loss + loss_d.detach()
                num_batches += 1
            
            if num_batches > 0:
                history['g_loss'].append((epoch_g_loss / num_batches).item())
                history['d_loss'].append((epoch_d_loss / num_batches).item())
                
        return history

    def impute(self, X_incomplete: np.ndarray, M_mask: np.ndarray) -> np.ndarray:
        self.generator.eval()
        with torch.no_grad():
            X_zero = np.nan_to_num(X_incomplete, nan=0.0)
            x_b = torch.tensor(X_zero, dtype=torch.float32).to(self.device)
            m_b = torch.tensor(M_mask, dtype=torch.float32).to(self.device)
            z_b = torch.zeros_like(x_b)
            x_input = m_b * x_b + (1.0 - m_b) * z_b
            g_out = self.generator(x_input, m_b)
            imputed = (m_b * x_b + (1.0 - m_b) * g_out).cpu().numpy()
            return imputed
