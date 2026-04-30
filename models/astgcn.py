import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalAttention(nn.Module):
    """Compute temporal attention weights (B, T, T)."""
    def __init__(self, in_channels, num_nodes, seq_length):
        super(TemporalAttention, self).__init__()
        self.U1 = nn.Parameter(torch.randn(num_nodes))
        self.U2 = nn.Parameter(torch.randn(in_channels, num_nodes))
        self.U3 = nn.Parameter(torch.randn(in_channels))
        self.be = nn.Parameter(torch.zeros(1, seq_length, seq_length))
        self.Ve = nn.Parameter(torch.randn(seq_length, seq_length))

    def forward(self, X):
        # X: (B, T, N, C)
        # lhs: (B, T, N, C) * (N) -> (B, T, C) @ (C, N) -> (B, T, N)
        lhs = torch.matmul(torch.einsum('btnc,n->btc', X, self.U1), self.U2)
        # rhs: (C) * (B, T, N, C) -> (B, T, N) -> (B, N, T)
        rhs = torch.einsum('c,btnc->btn', self.U3, X).transpose(1, 2)
        
        # product: (B, T, N) @ (B, N, T) -> (B, T, T)
        product = torch.matmul(lhs, rhs)
        E = torch.matmul(self.Ve, torch.sigmoid(product + self.be))
        return F.softmax(E, dim=-1)

class SpatialAttention(nn.Module):
    """Compute spatial attention weights (B, N, N)."""
    def __init__(self, in_channels, num_nodes, seq_length):
        super(SpatialAttention, self).__init__()
        self.W1 = nn.Parameter(torch.randn(seq_length))
        self.W2 = nn.Parameter(torch.randn(in_channels, seq_length))
        self.W3 = nn.Parameter(torch.randn(in_channels))
        self.bs = nn.Parameter(torch.zeros(1, num_nodes, num_nodes))
        self.Vs = nn.Parameter(torch.randn(num_nodes, num_nodes))

    def forward(self, X):
        # X: (B, T, N, C)
        # lhs: (B, T, N, C) * (T) -> (B, N, C) @ (C, T) -> (B, N, T)
        lhs = torch.matmul(torch.einsum('btnc,t->bnc', X, self.W1), self.W2)
        # rhs: (C) * (B, T, N, C) -> (B, T, N)
        rhs = torch.einsum('c,btnc->btn', self.W3, X)
        
        # product: (B, N, T) @ (B, T, N) -> (B, N, N)
        product = torch.matmul(lhs, rhs)
        S = torch.matmul(self.Vs, torch.sigmoid(product + self.bs))
        return F.softmax(S, dim=-1)

class ChebConv(nn.Module):
    """Chebyshev graph convolution with spatial attention fusion."""
    def __init__(self, in_channels, out_channels, K, adj_mx):
        super(ChebConv, self).__init__()
        self.K = K
        self.register_buffer('L', self._calculate_laplacian(adj_mx))
        self.theta = nn.Parameter(torch.randn(K, in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.xavier_normal_(self.theta)

    def _calculate_laplacian(self, adj):
        d = torch.sum(adj, dim=1)
        d_inv_sqrt = torch.pow(d, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
        return torch.eye(adj.shape[0], device=adj.device) - d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt

    def forward(self, x, spatial_attention):
        # x: (B, T, N, C_in), spatial_attention: (B, N, N)
        B, T, N, C = x.shape
        
        # Apply dynamic spatial attention to the Laplacian matrix
        L_hat = spatial_attention.unsqueeze(1) * self.L.unsqueeze(0).unsqueeze(0) # (B, 1, N, N)
        
        X_0 = x
        out = torch.matmul(X_0, self.theta[0])

        if self.K > 1:
            X_1 = torch.matmul(L_hat, X_0)
            out = out + torch.matmul(X_1, self.theta[1])

        for k in range(2, self.K):
            X_k = 2 * torch.matmul(L_hat, X_1) - X_0
            out = out + torch.matmul(X_k, self.theta[k])
            X_0, X_1 = X_1, X_k

        return out + self.bias

class STAttentionBlock(nn.Module):
    def __init__(self, num_nodes, in_channels, out_channels, seq_length, K, adj_mx):
        super(STAttentionBlock, self).__init__()
        self.temporal_attention = TemporalAttention(in_channels, num_nodes, seq_length)
        self.spatial_attention = SpatialAttention(in_channels, num_nodes, seq_length)
        self.cheb_conv = ChebConv(in_channels, out_channels, K, adj_mx)
        
        self.temporal_conv = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0))
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        self.layer_norm = nn.LayerNorm(out_channels)

    def forward(self, X):
        # X: (B, T, N, C)
        B, T, N, C = X.shape

        # 1. Temporal Attention: (B, T, T) @ (B, T, N*C) -> (B, T, N, C)
        T_attn = self.temporal_attention(X)
        X_t = torch.matmul(T_attn, X.reshape(B, T, -1)).reshape(B, T, N, C)

        # 2. Spatial Attention: (B, N, N)
        S_attn = self.spatial_attention(X_t)

        # 3. Spatial-Temporal Graph Conv
        X_g = self.cheb_conv(X_t, S_attn) # (B, T, N, C_out)

        # 4. Temporal Convolution (Capturing temporal dependencies)
        X_conv = X_g.permute(0, 3, 1, 2) # (B, C_out, T, N)
        X_tc = self.temporal_conv(X_conv).permute(0, 2, 3, 1) # (B, T, N, C_out)

        # 5. Residual Connection
        X_res = self.residual_conv(X.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

        return self.layer_norm(F.relu(X_tc + X_res))

class ASTGCN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, hidden_dim=64, K=3):
        super(ASTGCN, self).__init__()
        self.st_block1 = STAttentionBlock(num_nodes, in_dim, hidden_dim, seq_in, K, adj_mx)
        self.st_block2 = STAttentionBlock(num_nodes, hidden_dim, hidden_dim, seq_in, K, adj_mx)
        
        # Final projection: map T_in to T_out and project to target dimension
        self.final_conv = nn.Conv2d(seq_in, seq_out, kernel_size=(1, hidden_dim))
        self.out_proj = nn.Linear(1, out_dim)

    def forward(self, X):
        # X: (B, T_in, N, C_in)
        X = self.st_block1(X) # (B, T_in, N, hidden_dim)
        X = self.st_block2(X) # (B, T_in, N, hidden_dim)

        # Use Conv2d for temporal dimension transform: (B, T_in, N, H) -> (B, T_out, N, 1)
        out = self.final_conv(X) 
        out = self.out_proj(out) # (B, T_out, N, out_dim)

        return out

if __name__ == '__main__':
    # Test script
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Hyperparameters
    num_nodes, in_dim, out_dim, seq_in, seq_out, batch_size = 10, 3, 1, 12, 12, 4

    # Random adjacency matrix
    adj_mx = torch.eye(num_nodes).to(device)

    # Instantiate model
    model = ASTGCN(num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx).to(device)

    # Simulated input (Batch, Time, Nodes, Channels)
    X = torch.randn(batch_size, seq_in, num_nodes, in_dim).to(device)

    # Forward pass
    with torch.no_grad():
        output = model(X)

    print(f'Input shape:  {X.shape}')      # [4, 12, 10, 3]
    print(f'Output shape: {output.shape}') # [4, 12, 10, 1]

    assert output.shape == (batch_size, seq_out, num_nodes, out_dim)
    print('Check Passed: dimension match!')