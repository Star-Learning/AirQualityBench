import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, adj_mx):
        super(GraphConv, self).__init__()
        # Normalize adjacency matrix and register as buffer
        self.register_buffer('adj_norm', self._normalize_adj(adj_mx))
        self.linear = nn.Linear(in_channels, out_channels)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.xavier_normal_(self.linear.weight)

    def _normalize_adj(self, adj):
        n = adj.shape[0]
        # A_hat = A + I
        adj = adj + torch.eye(n, device=adj.device)
        d = torch.sum(adj, dim=1)
        d_inv = torch.pow(d, -0.5)
        d_inv[torch.isinf(d_inv)] = 0.0
        d_mat_inv = torch.diag(d_inv)
        # L = D^-1/2 * A_hat * D^-1/2
        return d_mat_inv @ adj @ d_mat_inv

    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        x_reshaped = x.reshape(B * T, N, C)
        # Spatial aggregation
        x_g = torch.matmul(self.adj_norm, x_reshaped)
        # Linear transformation
        x_out = self.linear(x_g) + self.bias
        return x_out.reshape(B, T, N, -1)

class TemporalAttention(nn.Module):
    def __init__(self, in_channels, seq_length):
        super(TemporalAttention, self).__init__()
        self.W = nn.Parameter(torch.randn(in_channels, in_channels))
        self.U = nn.Parameter(torch.randn(in_channels, seq_length))
        self.V = nn.Parameter(torch.randn(seq_length, seq_length))
        self.b = nn.Parameter(torch.zeros(seq_length))
        
        nn.init.xavier_normal_(self.W)
        nn.init.xavier_normal_(self.U)
        nn.init.xavier_normal_(self.V)

    def forward(self, x):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        
        # 1. Feature transformation
        x_w = torch.matmul(x, self.W) # (B, T, N, C)

        # 2. Compute attention scores (B, T, N, S) where S is seq_length
        # einsum notation: c -> channel, s -> sequence length
        score = torch.einsum('btnc,cs->btns', torch.tanh(x_w), self.U)

        # 3. Map to timestep weights (B, T, N)
        # Fix: explicitly reshape bias b to (1, T, 1) for correct broadcast to (B, T, N)
        score = torch.einsum('btns,st->btn', score, self.V) + self.b.view(1, -1, 1)

        # 4. Softmax over temporal dimension
        alpha = F.softmax(score, dim=1) # (B, T, N)

        # 5. Weighted temporal aggregation: (B, T, N) * (B, T, N, C) -> (B, N, C)
        out = torch.einsum('btn,btnc->bnc', alpha, x)
        return out

class SpatialAttention(nn.Module):
    def __init__(self, in_channels, num_nodes):
        super(SpatialAttention, self).__init__()
        self.W = nn.Parameter(torch.randn(in_channels, in_channels))
        self.b = nn.Parameter(torch.zeros(num_nodes, num_nodes))
        nn.init.xavier_normal_(self.W)

    def forward(self, x, adj):
        # x: (B, N, C), adj: (N, N)
        B, N, C = x.shape
        
        x_w = torch.matmul(x, self.W) # (B, N, C)
        # Compute correlation (B, N, C) @ (B, C, N) -> (B, N, N)
        scores = torch.matmul(x_w, x.transpose(1, 2))
        scores = torch.tanh(scores + self.b)

        # Combine with prior / learned adjacency matrix
        # Ensure adj dims broadcast correctly
        if adj.dim() == 2:
            adj = adj.unsqueeze(0)
        scores = scores * adj
        
        alpha = F.softmax(scores, dim=-1)
        return torch.matmul(alpha, x)

class LocalStream(nn.Module):
    def __init__(self, num_nodes, in_channels, hidden_channels, seq_length, adj_mx):
        super(LocalStream, self).__init__()
        self.graph_conv1 = GraphConv(in_channels, hidden_channels, adj_mx)
        self.graph_conv2 = GraphConv(hidden_channels, hidden_channels, adj_mx)
        self.temporal_attn = TemporalAttention(hidden_channels, seq_length)
        self.spatial_attn = SpatialAttention(hidden_channels, num_nodes)
        self.register_buffer('adj', adj_mx)

    def forward(self, x):
        x = F.relu(self.graph_conv1(x))
        x = F.relu(self.graph_conv2(x))
        x_t = self.temporal_attn(x)
        x_s = self.spatial_attn(x_t, self.adj)
        return x_s

class GlobalStream(nn.Module):
    def __init__(self, num_nodes, in_channels, hidden_channels, seq_length):
        super(GlobalStream, self).__init__()
        # Simplified with Sequential
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU()
        )
        self.temporal_attn = TemporalAttention(hidden_channels, seq_length)
        self.global_adj = nn.Parameter(torch.randn(num_nodes, num_nodes))
        self.spatial_attn = SpatialAttention(hidden_channels, num_nodes)
        nn.init.xavier_normal_(self.global_adj)

    def forward(self, x):
        # x: (B, T, N, C) -> (B, C, T, N)
        x_in = x.permute(0, 3, 1, 2)
        x_conv = self.temporal_conv(x_in)
        # -> (B, T, N, C)
        x_conv = x_conv.permute(0, 2, 3, 1)
        
        x_t = self.temporal_attn(x_conv)
        adj = torch.sigmoid(self.global_adj)
        x_s = self.spatial_attn(x_t, adj)
        return x_s

class DSTAGNN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, hidden_dim=64):
        super(DSTAGNN, self).__init__()
        self.num_nodes = num_nodes
        self.seq_out = seq_out
        self.out_dim = out_dim
        
        self.local_stream = LocalStream(num_nodes, in_dim, hidden_dim, seq_in, adj_mx)
        self.global_stream = GlobalStream(num_nodes, in_dim, hidden_dim, seq_in)
        
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, seq_out * out_dim)
        )

    def forward(self, x):
        # 1. Dual-stream processing
        local_out = self.local_stream(x)   # (B, N, hidden)
        global_out = self.global_stream(x) # (B, N, hidden)

        # 2. Feature fusion
        fused = torch.cat([local_out, global_out], dim=-1)
        fused = F.relu(self.fusion(fused))

        # 3. Prediction head
        # (B, N, hidden) -> (B, N, seq_out * out_dim)
        out = self.pred_head(fused)
        # Reshape to restore nodes and steps, then transpose to (B, T, N, C)
        out = out.reshape(-1, self.num_nodes, self.seq_out, self.out_dim)
        return out.transpose(1, 2)

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    num_nodes, in_dim, out_dim, seq_in, seq_out, batch_size = 10, 3, 1, 12, 12, 4
    
    adj_mx = torch.eye(num_nodes).to(device)
    model = DSTAGNN(num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx).to(device)
    X = torch.randn(batch_size, seq_in, num_nodes, in_dim).to(device)
    
    output = model(X)
    print(f'Input:  {X.shape}')
    print(f'Output: {output.shape}')
    
    assert output.shape == (batch_size, seq_out, num_nodes, out_dim)
    print('Test passed!')