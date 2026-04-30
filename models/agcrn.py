import torch
import torch.nn as nn
import torch.nn.functional as F

class AVWGCN(nn.Module):
    def __init__(self, in_channels, out_channels, num_nodes, embedding_dim):
        super(AVWGCN, self).__init__()
        self.num_nodes = num_nodes
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.embedding_dim = embedding_dim

        # Node embedding matrix E: (N, d)
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embedding_dim), requires_grad=True)

        # Weight pool W: (d, in, out)
        self.weights_pool = nn.Parameter(torch.randn(embedding_dim, in_channels, out_channels), requires_grad=True)
        self.bias_pool = nn.Parameter(torch.randn(embedding_dim, out_channels), requires_grad=True)

        nn.init.xavier_normal_(self.weights_pool)
        nn.init.xavier_normal_(self.bias_pool)

    def forward(self, x):
        # x: (B, N, C_in)
        batch_size = x.shape[0]

        # 1. Adaptively generate adjacency matrix A = Softmax(ReLU(E * E^T))
        # shape: (N, N)
        adp_adj = F.softmax(F.relu(torch.mm(self.node_embeddings, self.node_embeddings.transpose(0, 1))), dim=1)

        # 2. Graph convolution: (I + A) * X
        # Simplified: directly use the adaptive matrix for message passing
        x_g = torch.einsum('nn,bnc->bnc', adp_adj, x)  # (B, N, C_in)

        # 3. Node-Adaptive Parameter Learning
        # Generate per-node weights W_n = E * W_pool from node embeddings
        # shape: (N, C_in, C_out)
        weights = torch.einsum('nd,dic->nic', self.node_embeddings, self.weights_pool)
        bias = torch.matmul(self.node_embeddings, self.bias_pool)  # (N, C_out)

        # 4. Final projection
        # (B, N, C_in) * (N, C_in, C_out) -> (B, N, C_out)
        out = torch.einsum('bnc,nco->bno', x_g, weights) + bias
        return out

class AGCRUCell(nn.Module):
    def __init__(self, num_nodes, in_dim, hidden_dim, embedding_dim):
        super(AGCRUCell, self).__init__()
        self.hidden_dim = hidden_dim
        # Gate computations use adaptive graph convolution
        self.gate = AVWGCN(in_dim + hidden_dim, hidden_dim * 2, num_nodes, embedding_dim)
        self.update = AVWGCN(in_dim + hidden_dim, hidden_dim, num_nodes, embedding_dim)

    def forward(self, x, h):
        # x: (B, N, in_dim), h: (B, N, hidden_dim)
        combined = torch.cat([x, h], dim=-1)

        gates = torch.sigmoid(self.gate(combined))
        r, u = torch.split(gates, self.hidden_dim, dim=-1)

        c = torch.tanh(self.update(torch.cat([x, r * h], dim=-1)))
        h_new = u * h + (1 - u) * c
        return h_new

class AGCRN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx_unused, hidden_dim=32, embedding_dim=10):
        super(AGCRN, self).__init__()
        self.num_nodes = num_nodes
        self.seq_out = seq_out
        self.hidden_dim = hidden_dim

        # Encoder cell
        self.encoder = AGCRUCell(num_nodes, in_dim, hidden_dim, embedding_dim)

        # Simple and efficient regression head (streamlined for large numbers of stations)
        self.end_conv = nn.Linear(hidden_dim, out_dim * seq_out)

    def forward(self, x):
        # x: (B, T_in, N, C_in)
        batch_size = x.size(0)

        # Initialize hidden state
        h = torch.zeros(batch_size, self.num_nodes, self.hidden_dim, device=x.device)

        # 1. Encoding stage: process the input sequence
        for t in range(x.size(1)):
            h = self.encoder(x[:, t, :, :], h)

        # 2. Prediction stage: project to all future steps in one shot (key to AGCRN speed)
        # h: (B, N, hidden_dim) -> (B, N, out_dim * seq_out)
        out = self.end_conv(h)

        # Reshape to (B, T_out, N, C_out)
        out = out.view(batch_size, self.num_nodes, self.seq_out, -1)
        out = out.transpose(1, 2)

        return out
