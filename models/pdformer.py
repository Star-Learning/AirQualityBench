import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatioTemporalEmbedding(nn.Module):
    def __init__(self, n_nodes, in_dim, embed_dim):
        super().__init__()
        self.node_emb = nn.Parameter(torch.empty(n_nodes, embed_dim))
        self.feature_proj = nn.Linear(in_dim, embed_dim)
        nn.init.xavier_uniform_(self.node_emb)

    def forward(self, x):
        # x: [B, T, N, C]
        batch_size, T, N, _ = x.shape
        x_emb = self.feature_proj(x)  # [B, T, N, D]
        return x_emb + self.node_emb.unsqueeze(0).unsqueeze(0)

class SparseSpatialAttention(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout=0.1, k_neighbors=10):
        super().__init__()
        self.n_heads = n_heads
        self.k_neighbors = k_neighbors
        self.d_k = embed_dim // n_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, neighbor_indices=None):
        # x: [B*T, N, D]
        BT, N, D = x.shape
        
        q = self.q_proj(x).view(BT, N, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(BT, N, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(BT, N, self.n_heads, self.d_k).transpose(1, 2)

        if neighbor_indices is not None:
            out = self._sparse_attention(q, k, v, neighbor_indices)
        else:
            out = self._full_attention(q, k, v)
        
        out = out.transpose(1, 2).reshape(BT, N, D)
        return self.out_proj(out)
    
    def _sparse_attention(self, q, k, v, neighbor_indices):
        # q, k, v: [BT, n_heads, N, d_k]
        # neighbor_indices: [N, k] - indices of k nearest neighbors per node
        BT, n_heads, N, d_k = q.shape
        k_neighbors = neighbor_indices.shape[1]
        
        # Only compute attention over k neighbors
        # k_selected: [N, k] -> [BT, n_heads, N, k, d_k]
        k_selected = k[:, :, neighbor_indices, :]  # [BT, n_heads, N, k, d_k]
        v_selected = v[:, :, neighbor_indices, :]  # [BT, n_heads, N, k, d_k]
        
        # q: [BT, n_heads, N, d_k] -> [BT, n_heads, N, 1, d_k]
        q_expanded = q.unsqueeze(3)
        
        # Attention scores: [BT, n_heads, N, k]
        attn = torch.matmul(q_expanded, k_selected.transpose(-2, -1)).squeeze(3) / (d_k ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # [BT, n_heads, N, k] @ [BT, n_heads, N, k, d_k] -> [BT, n_heads, N, d_k]
        out = torch.matmul(attn.unsqueeze(3), v_selected).squeeze(3)
        return out
    
    def _full_attention(self, q, k, v):
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn, v)

class PDFormerBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, dropout=0.1, k_neighbors=10):
        super().__init__()
        self.t_attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.s_attn = SparseSpatialAttention(embed_dim, n_heads, dropout, k_neighbors)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ln3 = nn.LayerNorm(embed_dim)

    def forward(self, x, neighbor_indices):
        B, T, N, D = x.shape
        
        # 1. Temporal Attention
        x_t = x.transpose(1, 2).reshape(B * N, T, D)
        x_t2, _ = self.t_attn(x_t, x_t, x_t)
        x = self.ln1(x + x_t2.reshape(B, N, T, D).transpose(1, 2))

        # 2. Sparse Spatial Attention
        x_s = x.reshape(B * T, N, D)
        x_s2 = self.s_attn(x_s, neighbor_indices)
        x = self.ln2(x + x_s2.reshape(B, T, N, D))

        # 3. Feed Forward
        x = self.ln3(x + self.ffn(x))
        return x


class PDFormer(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, 
                 embed_dim=64, n_blocks=2, n_heads=4, p_dropout=0.1, k_neighbors=10):
        super().__init__()
        self.num_nodes = num_nodes
        self.seq_out = seq_out
        self.out_dim = out_dim
        self.k_neighbors = k_neighbors
        
        self.embedding = SpatioTemporalEmbedding(num_nodes, in_dim, embed_dim)
        self.blocks = nn.ModuleList([
            PDFormerBlock(embed_dim, n_heads, p_dropout, k_neighbors) for _ in range(n_blocks)
        ])
        
        self.regression = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Dropout(p_dropout),
            nn.Linear(32, out_dim)
        )
        
        if adj_mx is not None:
            neighbor_indices = self._build_neighbor_indices(adj_mx, k_neighbors)
            self.register_buffer('neighbor_indices', neighbor_indices)
        else:
            self.register_buffer('neighbor_indices', None)

    def _build_neighbor_indices(self, adj_mx, k):
        with torch.no_grad():
            adj_mx = torch.tensor(adj_mx) if not isinstance(adj_mx, torch.Tensor) else adj_mx
            N = adj_mx.shape[0]
            # Larger values in adj_mx indicate closer proximity; take top-k
            _, indices = torch.topk(adj_mx, min(k, N), dim=1)
            return indices  # [N, k]

    def forward(self, x):
        # x: [B, T_in, N, C]
        B, T_in, N, C = x.shape
        
        # 1. Embedding
        x = self.embedding(x)
        
        # 2. PDFormer Layers
        for block in self.blocks:
            x = block(x, self.neighbor_indices)
        
        # 3. Output Projection
        if T_in >= self.seq_out:
            x_out = x[:, -self.seq_out:, :, :]
        else:
            x_out = x[:, -1:, :, :].repeat(1, self.seq_out, 1, 1)
        
        out = self.regression(x_out)
        return out
