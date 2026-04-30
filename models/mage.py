import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MAGE(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, hidden_dim=64, num_heads=4, num_layers=2):
        """MAGE model for large-scale spatiotemporal prediction (supports 3720 nodes)."""
        super(MAGE, self).__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.seq_in = seq_in
        self.seq_out = seq_out
        self.hidden_dim = hidden_dim
        
        # Mixture-of-experts configuration
        self.recur_num = 8
        self.topk = 2

        # 1. Encoder: compress temporal dimension (B, N, T_in * C_in) -> (B, N, D)
        self.encoder = nn.Linear(seq_in * in_dim, hidden_dim)

        # 2. Spatiotemporal prompt pool (with out-of-range protection)
        self.prompt = Prompt_Pool(num_nodes, hidden_dim, in_dim - 1)

        # 3. Three-stage MoE backbone
        self.backbone1 = Pre_Norm_Transformer(hidden_dim, self.recur_num, num_nodes, blocknum=1, topk=self.topk)
        self.backbone2 = Pre_Norm_Transformer(hidden_dim, self.recur_num, num_nodes, blocknum=2, topk=self.topk)
        self.backbone3 = Pre_Norm_Transformer(hidden_dim, self.recur_num, num_nodes, blocknum=3, topk=self.topk)

        # 4. Decoder: map to (T_out * C_out)
        self.decoder = nn.Linear(hidden_dim, seq_out * out_dim)
        self.decoder2 = nn.Linear(hidden_dim, seq_out * out_dim)

    def forward(self, x, label=None, bias=[0, 0, 0]):
        # x shape: (B, T_in, N, C_in)
        batch_size = x.size(0)

        # A. Generate prompt and compress input dimensions
        prompt = self.prompt(x)
        x_comp = x.transpose(1, 2).reshape(batch_size, self.num_nodes, -1)

        # Initial feature mapping
        h = x_feat = self.encoder(x_comp) + prompt

        # B. Three-stage expert evolution (low-rank GCN saves memory)
        z, _ = self.backbone1(x_feat, 0)
        x_feat, _ = self.backbone2(z, 0)
        x_feat, _ = self.backbone3(h - x_feat, 0)

        # C. Decode and restore dimensions
        x_out = self.decoder(x_feat) + self.decoder2(z)

        # Explicitly split T_out and C_out to avoid dimension errors
        out = x_out.view(batch_size, self.num_nodes, self.seq_out, self.out_dim)

        # Transpose back to standard format: (B, T_out, N, C_out)
        out = out.transpose(1, 2).contiguous()

        # Always return a Tensor (not a tuple)
        return out

class Pre_Norm_Transformer(nn.Module):
    def __init__(self, dim, expert_num, node_num, blocknum, topk):
        super().__init__()
        self.attn = MAGE_Block(dim, expert_num, node_num, depth=blocknum, topk=topk)
        self.attn_norm = RMSNorm(dim)
        self.ffn = SwiGLU_FFN(dim, dim)
        self.ffn_norm = RMSNorm(dim)

    def forward(self, x, bias):
        x_res = x
        x_attn, topk_indices = self.attn(self.attn_norm(x), bias)
        x = x_attn + x_res
        x = self.ffn(self.ffn_norm(x)) + x
        return x, topk_indices

class MAGE_Block(nn.Module):
    def __init__(self, dim, expert_num, node_num, depth, topk, graph_dim=32):
        super().__init__()
        # Memory optimization: low-rank matrices (N, 32) and (32, N)
        self.E1 = nn.Parameter(torch.empty(2, expert_num, node_num, graph_dim).normal_(std=0.01))
        self.E2 = nn.Parameter(torch.empty(2, expert_num, graph_dim, node_num).normal_(std=0.01))
        
        self.router = nn.Linear(dim, expert_num)
        self.outer_weight = nn.Parameter(torch.empty(dim, dim).normal_(std=0.01))
        
        self.topk = topk
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)

    def forward(self, x, bias):
        B, N, D = x.shape
        
        # Routing
        route_prob = torch.sigmoid(self.router(x))
        _, topk_indices = torch.topk(route_prob + bias, self.topk, dim=-1)
        mask = torch.zeros_like(route_prob).scatter_(-1, topk_indices, 1)
        route = (route_prob * mask)
        route = route / (route.sum(dim=-1, keepdim=True) + 1e-6)

        # Low-rank decomposition to avoid N*N memory explosion
        E1_s = torch.softmax(self.E1, dim=-2)
        E2_s = torch.softmax(self.E2, dim=-1)

        # Chained multiplication: (E1 * E2) * X => E1 * (E2 * X)
        low_rank_x = torch.einsum('ekdn, bnf -> bekdf', E2_s, x)
        high_rank_x = torch.einsum('eknd, bekdf -> beknf', E1_s, low_rank_x)
        
        coeffs = torch.tensor([1.0, -self.lambda_init], device=x.device, dtype=x.dtype)
        fused_experts = torch.einsum('e, beknf -> bknf', coeffs, high_rank_x)
        
        out = torch.einsum('bnk, bknf -> bnf', route, fused_experts)
        out = torch.matmul(out, self.outer_weight)
        
        return out, topk_indices

class SwiGLU_FFN(nn.Module):
    def __init__(self, dim_in, dim_out, expand_ratio=4):
        super().__init__()
        hidden_dim = int(expand_ratio * dim_in)
        self.W1 = nn.Linear(dim_in, hidden_dim)
        self.W2 = nn.Linear(dim_in, hidden_dim)
        self.W3 = nn.Linear(hidden_dim, dim_out)
        
    def forward(self, x):
        return self.W3(F.silu(self.W1(x)) * self.W2(x))

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return self.scale * (x / rms)

class Prompt_Pool(nn.Module):
    def __init__(self, node_num, hidden_dim, time_feat_dim):
        super().__init__()
        self.spatial_prompt = nn.Parameter(torch.empty(node_num, hidden_dim))
        nn.init.xavier_uniform_(self.spatial_prompt)
        
        self.denorm = [24, 31, 12, 7, 53] 
        self.pool = nn.ModuleList([nn.Embedding(d, hidden_dim) for d in self.denorm[:time_feat_dim]])

    def forward(self, x):
        prompt = 0
        for i in range(len(self.pool)):
            t_feat = x[:, -1, :, i + 1] 
            t_idx = torch.clamp((t_feat * self.denorm[i]).long(), 0, self.denorm[i] - 1)
            prompt += self.pool[i](t_idx)
            
        return prompt + self.spatial_prompt