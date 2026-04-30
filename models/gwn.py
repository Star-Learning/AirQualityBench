import torch
import torch.nn as nn
import torch.nn.functional as F

class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, adj):
        # adj: (N, N) -> index notation 'vw' (v: target node, w: source node)
        # x: (B, C, N, T) -> index notation 'bcwt' (w matches adj source node)
        # output: (B, C, N, T) -> index notation 'bcvt' (v matches adj target node)
        return torch.einsum('vw,bcwt->bcvt', adj, x)

class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)

class gcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super(gcn, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        # x: (B, C, N, T)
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

class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx,
                 dropout=0.3, supports=None, gcn_bool=True, addaptadj=True,
                 apt_dim=10, nhid=32):
        super(GraphWaveNet, self).__init__()
        self.dropout = dropout
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj
        self.num_nodes = num_nodes
        self.seq_out = seq_out

        # 1. Temporal convolution layers (TCN) - using dilated convolutions
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        self.start_conv = nn.Conv2d(in_dim, nhid, kernel_size=(1,1))

        # Adaptive adjacency matrix: two node embeddings E1, E2
        if addaptadj:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, apt_dim), requires_grad=True)
            self.nodevec2 = nn.Parameter(torch.randn(num_nodes, apt_dim), requires_grad=True)

        # Predefined adjacency matrix processing
        self.supports = nn.ParameterList()
        if supports is not None:
            for item in supports:
                self.supports.append(nn.Parameter(item, requires_grad=False))

        receptive_field = 1
        # Build 8 composite layer blocks (2 overlapping 1,2,4,8 dilation cycles)
        for i in range(8):
            dilation = 2**(i % 4)
            # Gated TCN
            self.filter_convs.append(nn.Conv2d(nhid, nhid, kernel_size=(1,2), dilation=dilation))
            self.gate_convs.append(nn.Conv2d(nhid, nhid, kernel_size=(1,2), dilation=dilation))

            # Residual and skip connections
            self.residual_convs.append(nn.Conv2d(nhid, nhid, kernel_size=(1,1)))
            self.skip_convs.append(nn.Conv2d(nhid, nhid * 8, kernel_size=(1,1)))
            self.bn.append(nn.BatchNorm2d(nhid))

            if gcn_bool:
                # Number of support matrices: predefined(supports) + adaptive(1)
                support_len = (len(self.supports) if supports else 0) + (1 if addaptadj else 0)
                self.gconv.append(gcn(nhid, nhid, dropout, support_len=support_len))

            receptive_field += dilation

        self.receptive_field = receptive_field

        # Output layer
        self.end_conv_1 = nn.Conv2d(nhid * 8, nhid * 16, kernel_size=(1,1))
        self.end_conv_2 = nn.Conv2d(nhid * 16, out_dim * seq_out, kernel_size=(1,1))

    def forward(self, input):
        # input: (B, T, N, C) -> transpose to (B, C, N, T)
        input = input.transpose(1, 3)

        # Pad if receptive field is insufficient
        if input.size(3) < self.receptive_field:
            input = F.pad(input, (self.receptive_field - input.size(3), 0))

        x = self.start_conv(input)
        skip = 0

        # Compute adaptive adjacency matrix: Softmax(ReLU(E1 * E2.T))
        adp = None
        if self.addaptadj:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2.t())), dim=1)

        # Combined support matrix list
        new_supports = list(self.supports)
        if adp is not None:
            new_supports.append(adp)

        # Core TCN-GCN block loop
        for i in range(8):
            residual = x
            # TCN module
            filter = torch.tanh(self.filter_convs[i](x))
            gate = torch.sigmoid(self.gate_convs[i](x))
            x = filter * gate

            # Skip Connection
            s = self.skip_convs[i](x)
            try: skip = skip[:, :, :, -s.size(3):] + s
            except: skip = s

            # GCN module
            if self.gcn_bool:
                x = self.gconv[i](x, new_supports)
            else:
                x = self.residual_convs[i](x)

            # Residual & BN
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)

        # Output projection
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)  # (B, out_dim * seq_out, N, 1)

        # Reshape to (B, T_out, N, C_out)
        x = x.view(x.size(0), self.seq_out, -1, self.num_nodes)
        x = x.transpose(2, 3)

        return x
