import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveGraphLearner(nn.Module):
    def __init__(self, num_nodes, embedding_dim, hidden_dim):
        super(AdaptiveGraphLearner, self).__init__()
        self.num_nodes = num_nodes
        self.embedding_dim = embedding_dim
        
        # Node embeddings for dynamic graph learning
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embedding_dim))
        
        # MLP to generate edge weights
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        nn.init.xavier_normal_(self.node_embeddings)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)

    def forward(self):
        # Generate all pairs of node embeddings
        n = self.num_nodes
        emb_i = self.node_embeddings.unsqueeze(1).repeat(1, n, 1)  # (N, N, d)
        emb_j = self.node_embeddings.unsqueeze(0).repeat(n, 1, 1)  # (N, N, d)
        
        # Concatenate and pass through MLP
        emb_cat = torch.cat([emb_i, emb_j], dim=-1)  # (N, N, 2d)
        edge_weights = self.mlp(emb_cat).squeeze(-1)  # (N, N)
        
        # Apply softmax to get adjacency matrix
        adj = F.softmax(edge_weights, dim=-1)
        
        # Make it symmetric
        adj = (adj + adj.t()) / 2
        
        return adj


class DynamicGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes, embedding_dim, hidden_dim):
        super(DynamicGraphConv, self).__init__()
        self.graph_learner = AdaptiveGraphLearner(num_nodes, embedding_dim, hidden_dim)
        self.linear = nn.Linear(in_channels, out_channels)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
        nn.init.xavier_normal_(self.linear.weight)

    def forward(self, x):
        # x: (B, T, N, C) or (B, N, C)
        adj = self.graph_learner()
        
        if len(x.shape) == 4:
            B, T, N, C = x.shape
            x = x.reshape(B * T, N, C)
            x = torch.matmul(adj, x)
            x = self.linear(x) + self.bias
            x = x.reshape(B, T, N, -1)
        else:
            x = torch.matmul(adj, x)
            x = self.linear(x) + self.bias
        return x


class TemporalConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super(TemporalConvLayer, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            padding=((kernel_size - 1) * dilation // 2, 0),
            dilation=(dilation, 1)
        )
        self.gated_conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(kernel_size, 1),
            padding=((kernel_size - 1) * dilation // 2, 0),
            dilation=(dilation, 1)
        )
        
        nn.init.xavier_normal_(self.conv.weight)
        nn.init.xavier_normal_(self.gated_conv.weight)

    def forward(self, x):
        # x: (B, C, T, N)
        conv_out = self.conv(x)
        gated_out = torch.sigmoid(self.gated_conv(x))
        return conv_out * gated_out


class STBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes, embedding_dim, hidden_dim, kernel_size=3, dilation=1):
        super(STBlock, self).__init__()
        self.temporal_conv1 = TemporalConvLayer(in_channels, out_channels, kernel_size, dilation)
        self.dynamic_graph_conv = DynamicGraphConv(out_channels, out_channels, num_nodes, embedding_dim, hidden_dim)
        self.temporal_conv2 = TemporalConvLayer(out_channels, out_channels, kernel_size, dilation)
        
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        self.layer_norm = nn.LayerNorm([out_channels])

    def forward(self, x):
        # x: (B, T, N, C)
        residual = x
        
        # First temporal convolution
        x_t1 = x.permute(0, 3, 1, 2)  # (B, C, T, N)
        x_t1 = self.temporal_conv1(x_t1)
        x_t1 = x_t1.permute(0, 2, 3, 1)  # (B, T, N, C)
        
        # Dynamic graph convolution
        x_g = F.relu(self.dynamic_graph_conv(x_t1))
        
        # Second temporal convolution
        x_t2 = x_g.permute(0, 3, 1, 2)
        x_t2 = self.temporal_conv2(x_t2)
        x_t2 = x_t2.permute(0, 2, 3, 1)
        
        # Residual connection
        residual = residual.permute(0, 3, 1, 2)
        residual = self.residual_conv(residual).permute(0, 2, 3, 1)
        
        out = F.relu(x_t2 + residual)
        
        # Layer norm
        out = self.layer_norm(out)
        
        return out


class StaticGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, adj_mx):
        super(StaticGraphConv, self).__init__()
        self.register_buffer('adj_norm', self._normalize_adj(adj_mx))
        self.linear = nn.Linear(in_channels, out_channels)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        
        nn.init.xavier_normal_(self.linear.weight)

    def _normalize_adj(self, adj):
        n = adj.shape[0]
        adj = adj + torch.eye(n, device=adj.device)
        d = torch.sum(adj, dim=1)
        d_inv = torch.pow(d, -0.5)
        d_inv[torch.isinf(d_inv)] = 0.0
        d_mat_inv = torch.diag(d_inv)
        return d_mat_inv @ adj @ d_mat_inv

    def forward(self, x):
        if len(x.shape) == 4:
            B, T, N, C = x.shape
            x = x.reshape(B * T, N, C)
            x = torch.matmul(self.adj_norm, x)
            x = self.linear(x) + self.bias
            x = x.reshape(B, T, N, -1)
        else:
            x = torch.matmul(self.adj_norm, x)
            x = self.linear(x) + self.bias
        return x


class StaticSTBlock(nn.Module):
    def __init__(self, in_channels, out_channels, adj_mx, kernel_size=3, dilation=1):
        super(StaticSTBlock, self).__init__()
        self.temporal_conv1 = TemporalConvLayer(in_channels, out_channels, kernel_size, dilation)
        self.static_graph_conv = StaticGraphConv(out_channels, out_channels, adj_mx)
        self.temporal_conv2 = TemporalConvLayer(out_channels, out_channels, kernel_size, dilation)
        
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        self.layer_norm = nn.LayerNorm([out_channels])

    def forward(self, x):
        residual = x
        
        x_t1 = x.permute(0, 3, 1, 2)
        x_t1 = self.temporal_conv1(x_t1)
        x_t1 = x_t1.permute(0, 2, 3, 1)
        
        x_g = F.relu(self.static_graph_conv(x_t1))
        
        x_t2 = x_g.permute(0, 3, 1, 2)
        x_t2 = self.temporal_conv2(x_t2)
        x_t2 = x_t2.permute(0, 2, 3, 1)
        
        residual = residual.permute(0, 3, 1, 2)
        residual = self.residual_conv(residual).permute(0, 2, 3, 1)
        
        out = F.relu(x_t2 + residual)
        out = self.layer_norm(out)
        
        return out


class D2STGNN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, hidden_dim=64, embedding_dim=10, num_layers=2):
        super(D2STGNN, self).__init__()
        self.num_nodes = num_nodes
        self.seq_out = seq_out
        self.out_dim = out_dim
        
        # Static and Dynamic ST blocks
        self.static_blocks = nn.ModuleList()
        self.dynamic_blocks = nn.ModuleList()
        
        # Input projection
        self.input_proj_static = nn.Linear(in_dim, hidden_dim)
        self.input_proj_dynamic = nn.Linear(in_dim, hidden_dim)
        
        # First layer
        self.static_blocks.append(StaticSTBlock(hidden_dim, hidden_dim, adj_mx))
        self.dynamic_blocks.append(STBlock(hidden_dim, hidden_dim, num_nodes, embedding_dim, hidden_dim))
        
        # Additional layers
        for _ in range(num_layers - 1):
            self.static_blocks.append(StaticSTBlock(hidden_dim, hidden_dim, adj_mx))
            self.dynamic_blocks.append(STBlock(hidden_dim, hidden_dim, num_nodes, embedding_dim, hidden_dim))
        
        # Fusion
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # Output projection
        self.output_conv = nn.Conv2d(hidden_dim, seq_out * out_dim, kernel_size=(seq_in, 1))

    def forward(self, x):
        # x: (B, T_in, N, C_in)
        
        # Input projections
        x_static = self.input_proj_static(x)
        x_dynamic = self.input_proj_dynamic(x)
        
        # Process through static and dynamic blocks
        for static_block, dynamic_block in zip(self.static_blocks, self.dynamic_blocks):
            x_static = static_block(x_static)
            x_dynamic = dynamic_block(x_dynamic)
        
        # Fusion
        fused = torch.cat([x_static, x_dynamic], dim=-1)
        fused = F.relu(self.fusion(fused))
        
        # Output
        fused = fused.permute(0, 3, 1, 2)  # (B, C, T, N)
        out = self.output_conv(fused)  # (B, seq_out*out_dim, 1, N)
        out = out.view(-1, self.seq_out, self.out_dim, self.num_nodes)
        out = out.permute(0, 1, 3, 2)
        
        return out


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
    model = D2STGNN(num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx).to(device)
    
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
