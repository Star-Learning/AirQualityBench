import torch
import torch.nn as nn

class DiffusionGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, k, adj_mx):
        super(DiffusionGraphConv, self).__init__()
        self.k = k
        self.out_channels = out_channels

        # --- Pure Torch adjacency matrix normalization ---
        # Compute out-degree matrix D_out and in-degree matrix D_in
        d_out = torch.sum(adj_mx, dim=1)
        d_inv_out = torch.reciprocal(d_out)
        d_inv_out[torch.isinf(d_inv_out)] = 0.
        p_forward = adj_mx * d_inv_out.view(-1, 1)

        d_in = torch.sum(adj_mx, dim=0)
        d_inv_in = torch.reciprocal(d_in)
        d_inv_in[torch.isinf(d_inv_in)] = 0.
        p_backward = adj_mx.t() * d_inv_in.view(-1, 1)

        # Use register_buffer so matrices move to GPU with model and are excluded from gradients
        self.register_buffer('p_forward', p_forward)
        self.register_buffer('p_backward', p_backward)

        # Diffusion convolution weight dims: in * (directions * k + 1) -> includes 0th order term
        input_size = in_channels * (2 * k + 1)
        self.weight = nn.Parameter(torch.empty(input_size, out_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))

        nn.init.xavier_normal_(self.weight)
        nn.init.constant_(self.bias, 0)

    def forward(self, x):
        # x: (batch, num_nodes, in_channels)
        batch_size, num_nodes, in_channels = x.shape

        # 0th order term: the input itself
        out_list = [x]

        # Diffusion process: K-step random walk
        for support in [self.p_forward, self.p_backward]:
            x_k = x
            for _ in range(self.k):
                x_k = torch.matmul(support, x_k)
                out_list.append(x_k)

        # Concatenate all orders: (B, N, in_channels * (2k + 1))
        x_total = torch.cat(out_list, dim=-1)

        # Linear projection
        out = torch.matmul(x_total, self.weight) + self.bias
        return out

class DCGRUCell(nn.Module):
    def __init__(self, num_nodes, input_dim, hidden_dim, k, adj_mx):
        super(DCGRUCell, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

        # In DCRNN, gate computations use diffusion convolution
        self.gate = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim * 2, k, adj_mx)
        self.update = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim, k, adj_mx)

    def forward(self, x, h):
        # x: (B, N, input_dim), h: (B, N, hidden_dim)
        combined = torch.cat([x, h], dim=-1)

        # Compute reset gate r and update gate u
        gates = torch.sigmoid(self.gate(combined))
        r, u = torch.split(gates, self.hidden_dim, dim=-1)

        # Compute candidate hidden state
        c = torch.tanh(self.update(torch.cat([x, r * h], dim=-1)))

        # Update
        h_new = u * h + (1 - u) * c
        return h_new

class DCRNN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, hidden_dim=32, k=2):
        super(DCRNN, self).__init__()
        self.num_nodes = num_nodes
        self.seq_out = seq_out
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim

        self.encoder_cell = DCGRUCell(num_nodes, in_dim, hidden_dim, k, adj_mx)
        self.decoder_cell = DCGRUCell(num_nodes, out_dim, hidden_dim, k, adj_mx)

        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        # x: (B, T_in, N, C)
        batch_size = x.size(0)

        # Initialize hidden state
        h = torch.zeros(batch_size, self.num_nodes, self.hidden_dim, device=x.device)

        # 1. Encoder stage
        for t in range(x.size(1)):
            h = self.encoder_cell(x[:, t, :, :], h)

        # 2. Decoder stage
        decoder_input = torch.zeros(batch_size, self.num_nodes, self.out_dim, device=x.device)
        outputs = []

        for t in range(self.seq_out):
            h = self.decoder_cell(decoder_input, h)
            out = self.output_proj(h)
            outputs.append(out)
            decoder_input = out  # autoregressive

        return torch.stack(outputs, dim=1)
