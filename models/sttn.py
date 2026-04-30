import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.checkpoint import checkpoint  # enables gradient checkpointing

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, T, N, C) or (B, T, C)
        return x + self.pe[:, :x.size(1)]


class SpatialAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, adj=None):
        B, T, N, C = x.shape
        # Avoid full B,T,N,N tensor ops for large N (e.g. 3720 nodes).
        # Merge B and T and use Flash Attention (PyTorch 2.0+).
        x = x.view(B * T, N, C)
        
        qkv = self.qkv(x).view(B * T, N, 3, self.num_heads, self.d_k).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Use flash attention — O(N) memory for spatial dim
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False):
            # SDPA greatly reduces VRAM when adj is dense or absent
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1 if self.training else 0)

        out = out.transpose(1, 2).reshape(B, T, N, C)
        return self.W_o(out)


class TemporalAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(TemporalAttention, self).__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        
        # Treat each node independently for temporal attention
        x = x.transpose(1, 2).contiguous()  # (B, N, T, C)
        
        # Reshape for multi-head attention
        q = self.W_q(x).view(B, N, T, self.num_heads, self.d_k).transpose(2, 3)  # (B, N, H, T, d_k)
        k = self.W_k(x).view(B, N, T, self.num_heads, self.d_k).transpose(2, 3)  # (B, N, H, T, d_k)
        v = self.W_v(x).view(B, N, T, self.num_heads, self.d_k).transpose(2, 3)  # (B, N, H, T, d_k)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, N, H, T, T)
        
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Output
        out = torch.matmul(attn, v)  # (B, N, H, T, d_k)
        out = out.transpose(2, 3).contiguous().view(B, N, T, C)  # (B, N, T, C)
        out = self.W_o(out)
        out = out.transpose(1, 2).contiguous()  # (B, T, N, C)
        
        return out


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class STTransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=2048, dropout=0.1):
        super(STTransformerBlock, self).__init__()
        self.spatial_attn = SpatialAttention(d_model, num_heads, dropout)
        self.temporal_attn = TemporalAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, adj=None):
        # Gradient checkpointing reduces VRAM usage significantly.
        # Only enabled during training when gradients are required.
        def custom_forward(data):
            # Block forward logic
            res = data + self.spatial_attn(self.norm1(data), adj)
            res = res + self.temporal_attn(self.norm2(res))
            res = res + self.feed_forward(self.norm3(res))
            return res

        if self.training and x.requires_grad:
            return checkpoint(custom_forward, x, use_reentrant=False)
        else:
            return custom_forward(x)


class STTN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, hidden_dim=64, num_layers=2, num_heads=4, d_ff=256, dropout=0.1):
        super(STTN, self).__init__()
        self.num_nodes = num_nodes
        self.seq_out = seq_out
        self.out_dim = out_dim
        
        # Input projection
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(hidden_dim)
        
        # ST Transformer blocks
        self.st_blocks = nn.ModuleList([
            STTransformerBlock(hidden_dim, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Output layers
        self.output_proj1 = nn.Linear(hidden_dim * seq_in, hidden_dim * seq_out)
        self.output_proj2 = nn.Linear(hidden_dim, out_dim)
        
        # Store adjacency matrix
        self.register_buffer('adj', self._normalize_adj(adj_mx))

    def _normalize_adj(self, adj):
        d = torch.sum(adj, dim=1)
        d_inv = torch.pow(d, -0.5)
        d_inv[torch.isinf(d_inv)] = 0.0
        d_mat_inv = torch.diag(d_inv)
        return d_mat_inv @ adj @ d_mat_inv

    def forward(self, x):
        # x: (B, T_in, N, C_in)
        B, T_in, N, C_in = x.shape
        
        # Input projection
        x = self.input_proj(x)  # (B, T_in, N, hidden_dim)
        
        # Positional encoding (applied per node)
        x = x.transpose(1, 2).contiguous()  # (B, N, T_in, hidden_dim)
        x = x.view(B * N, T_in, -1)
        x = self.pos_encoder(x)
        x = x.view(B, N, T_in, -1).transpose(1, 2).contiguous()  # (B, T_in, N, hidden_dim)
        
        # ST Transformer blocks
        for block in self.st_blocks:
            x = block(x, self.adj)
        
        # Flatten time dimension
        x = x.transpose(1, 2).contiguous()  # (B, N, T_in, hidden_dim)
        x = x.view(B, N, -1)  # (B, N, T_in * hidden_dim)
        
        # Project to output sequence length
        x = self.output_proj1(x)  # (B, N, T_out * hidden_dim)
        x = x.view(B, N, self.seq_out, -1)  # (B, N, T_out, hidden_dim)
        x = x.transpose(1, 2).contiguous()  # (B, T_out, N, hidden_dim)
        
        # Final projection to output dimension
        x = self.output_proj2(x)  # (B, T_out, N, out_dim)
        
        return x


if __name__ == '__main__':
    # Test case
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Hyperparameters
    num_nodes = 10
    in_dim = 3
    out_dim = 1
    seq_in = 12
    seq_out = 12
    batch_size = 4
    
    # Random adjacency matrix
    adj_mx = torch.rand(num_nodes, num_nodes)
    adj_mx = adj_mx + adj_mx.t()
    adj_mx[torch.eye(num_nodes).bool()] = 1.0
    adj_mx = adj_mx.to(device)
    
    # Create model
    model = STTN(num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx).to(device)
    
    # Random input
    X = torch.randn(batch_size, seq_in, num_nodes, in_dim).to(device)
    
    # Forward pass
    with torch.no_grad():
        output = model(X)
    
    # Check output dimensions
    print(f'Input shape: {X.shape}')
    print(f'Output shape: {output.shape}')
    assert output.shape == (batch_size, seq_out, num_nodes, out_dim), \
        f'Expected output shape { (batch_size, seq_out, num_nodes, out_dim)}, got {output.shape}'
    print('Test passed!')
