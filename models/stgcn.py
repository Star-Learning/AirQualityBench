import torch
import torch.nn as nn
import torch.nn.functional as F

class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        # x: (batch, c, t, nodes), A: (nodes, nodes)
        x = torch.einsum('bctn,nm->bctm', x, A)
        return x.contiguous()

class gcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=1, order=2):
        super(gcn, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        # x: (B, C, T, N)
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h

class STGCN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, dropout=0.3):
        super(STGCN, self).__init__()
        self.num_nodes = num_nodes
        # Preprocess adjacency matrix (simple symmetric normalization)
        self.register_buffer('adj', self._calculate_laplacian(adj_mx))

        # 'channels' here defines the internal dimension of the ST-Block.
        # We use two ST-Blocks.
        self.st_block1 = ST_Block(in_dim, 32, 64, num_nodes, dropout)
        self.st_block2 = ST_Block(64, 32, 128, num_nodes, dropout)

        # Output layer: map time from T_in to T_out, channels to C_out
        self.end_conv = nn.Conv2d(128, seq_out * out_dim, kernel_size=(seq_in, 1), bias=True)

        self.seq_out = seq_out
        self.out_dim = out_dim

    def _calculate_laplacian(self, adj):
        # Symmetric normalized adjacency matrix for graph convolution
        d = torch.sum(adj, dim=1)
        d_inv = torch.pow(d, -0.5)
        d_inv[torch.isinf(d_inv)] = 0.
        d_mat_inv = torch.diag(d_inv)
        return d_mat_inv @ adj @ d_mat_inv

    def forward(self, x):
        # Input x shape: (B, T_in, N, C) -> transpose to (B, C, T_in, N) for Conv2d
        x = x.permute(0, 3, 1, 2)

        x = self.st_block1(x, [self.adj])
        x = self.st_block2(x, [self.adj])

        # x shape now: (B, 128, T_in, N)
        x = self.end_conv(x)  # (B, T_out*C_out, 1, N)

        # Reshape to output: (B, T_out, N, C_out)
        x = x.view(-1, self.seq_out, self.out_dim, self.num_nodes)
        x = x.permute(0, 1, 3, 2)
        return x

class ST_Block(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_nodes, dropout):
        super(ST_Block, self).__init__()
        # Temporal layer 1
        self.tmp_conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=(3, 1), padding=(1, 0))
        # Spatial layer
        self.sdp_gcn = gcn(hidden_channels, hidden_channels, dropout)
        # Temporal layer 2
        self.tmp_conv2 = nn.Conv2d(hidden_channels, out_channels, kernel_size=(3, 1), padding=(1, 0))
        self.ln = nn.LayerNorm([num_nodes, out_channels])

    def forward(self, x, support):
        x = F.relu(self.tmp_conv1(x))
        x = self.sdp_gcn(x, support)
        x = F.relu(self.tmp_conv2(x))
        # LayerNorm requires permute
        x = x.permute(0, 2, 3, 1)
        x = self.ln(x)
        x = x.permute(0, 3, 1, 2)
        return x
