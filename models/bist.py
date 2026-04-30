import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --- 1. Basic component: time series decomposition ---
class MovingAvg(nn.Module):
    def __init__(self, kernel_size, stride=1):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: (B, T, N)
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x

class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

# --- 2. Spatial and temporal prompt enhancement ---
class ST_Prompt(nn.Module):
    def __init__(self, num_nodes, model_dim, in_dim):
        super().__init__()
        # Spatial embedding
        self.node_emb = nn.Parameter(torch.empty(num_nodes, model_dim))
        nn.init.xavier_uniform_(self.node_emb)

        # Temporal embedding (Hour: 24, Day: 7)
        self.hour_emb = nn.Embedding(24, model_dim)
        self.day_emb = nn.Embedding(7, model_dim)
        self.in_dim = in_dim

    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        # Use the last time step as feature reference, with out-of-range protection
        hour_idx = (x[:, -1, :, 1] * 23).long().clamp(0, 23)
        day_idx = (x[:, -1, :, 2] * 6).long().clamp(0, 6)
        
        prompt = self.hour_emb(hour_idx) + self.day_emb(day_idx) + self.node_emb
        return prompt # (B, N, D)

# --- 3. Core BiST model ---
class BiST(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, hidden_dim=64, kernel_size=25):
        super(BiST, self).__init__()
        self.num_nodes = num_nodes
        self.seq_out = seq_out
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim

        # A. Series decomposition
        self.decomposition = SeriesDecomp(kernel_size)

        # B. Encoder and feature enhancement
        self.enc_seasonal = nn.Linear(seq_in, hidden_dim)
        self.enc_trend = nn.Linear(seq_in, hidden_dim)
        self.prompt_layer = ST_Prompt(num_nodes, hidden_dim, in_dim)

        # C. Forecast path
        self.forecast_linear = nn.Linear(hidden_dim, seq_out * out_dim)

        # D. Backcast path (for residual computation)
        self.backcast_linear = nn.Linear(hidden_dim, hidden_dim)

        # E. Residual Information Propagation (RIP - optimized for 3720 nodes)
        # Memory optimization: low-rank factorization (N, d) * (d, N)
        self.adaptive_dim = 16
        self.E1 = nn.Parameter(torch.randn(num_nodes, self.adaptive_dim))
        self.E2 = nn.Parameter(torch.randn(num_nodes, self.adaptive_dim))
        self.alpha = nn.Parameter(torch.ones(1))  # learnable propagation strength

        self.residual_decoder = nn.Linear(hidden_dim, seq_out * out_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape

        # 1. Series decomposition (based on target, usually the first dimension)
        seasonal_init, trend_init = self.decomposition(x[..., 0])  # (B, T, N)

        # 2. Feature extraction and mapping
        # (B, T, N) -> (B, N, T) -> (B, N, D)
        seasonal_feat = self.enc_seasonal(seasonal_init.transpose(1, 2))
        trend_feat = self.enc_trend(trend_init.transpose(1, 2))

        # Fuse spatiotemporal prompt
        prompt = self.prompt_layer(x)
        z = self.norm(seasonal_feat + trend_feat + prompt)  # (B, N, D)

        # 3. Base forecast path
        y_base = self.forecast_linear(z)  # (B, N, T_out * C_out)

        # 4. Residual Information Propagation
        # h_res serves as backcast, z_rip propagates in residual space
        h_res = self.backcast_linear(z)  # (B, N, D)

        # --- Low-rank graph convolution: avoid generating (3720, 3720) matrix ---
        # Logic: z_rip = (E1 @ E2.T) @ h_res  =>  E1 @ (E2.T @ h_res)
        # (B, N, D) -> (B, D, N)
        h_res_t = h_res.transpose(1, 2)
        # (B, D, N) @ (N, 16) -> (B, D, 16)
        low_rank_temp = torch.matmul(h_res_t, self.E2)
        # (B, D, 16) @ (16, N) -> (B, D, N)
        z_rip = torch.matmul(low_rank_temp, self.E1.transpose(0, 1))
        z_rip = z_rip.transpose(1, 2)  # (B, N, D)

        # 5. Residual path prediction
        y_res = self.residual_decoder(z_rip)  # (B, N, T_out * C_out)

        # 6. Bilateral sum
        y_final = y_base + self.alpha * y_res

        # 7. Restore dimensions: (B, N, T_out * C_out) -> (B, T_out, N, C_out)
        out = y_final.view(B, N, self.seq_out, self.out_dim)
        out = out.transpose(1, 2).contiguous()

        return out

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return self.scale * (x / rms)