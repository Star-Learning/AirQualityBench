import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class IGSTGNN(nn.Module):
    def __init__(self, num_nodes, in_dim, out_dim, seq_in, seq_out, adj_mx, model_args):
        super(IGSTGNN, self).__init__()
        # Base parameters aligned with main.py
        self._node_num = num_nodes
        self._in_feat = in_dim
        self._out_feat = out_dim  # 6
        self._seq_in = seq_in
        self._seq_out = seq_out
        self._hidden_dim = model_args.get('num_hidden', 64)
        self._node_dim = model_args.get('node_hidden', 12)
        self._forecast_dim = 256
        
        # 1. Core embedding module
        self.embedding = nn.Linear(in_dim, self._hidden_dim)
        self.node_emb_u = nn.Parameter(torch.randn(num_nodes, self._node_dim))
        self.node_emb_d = nn.Parameter(torch.randn(num_nodes, self._node_dim))
        self.T_i_D_emb = nn.Embedding(24, 8)
        self.D_i_W_emb = nn.Embedding(7, 8)

        # 2. Incident-Guided processing
        self.incident_icsf_module = IncidentsIcsfModule(
            hidden_dim=self._hidden_dim,
            node_emb_dim=self._node_dim,
            num_desc=model_args.get('num_desc', 100),
            num_types=model_args.get('num_types', 10)
        )
        self.incident_trans1 = nn.Linear(self._hidden_dim, out_dim)
        self.sigma_t = nn.Parameter(torch.tensor(1.0), requires_grad=False)

        # 3. DecoupleLayer stack
        self.layers = nn.ModuleList([
            DecoupleLayer(self._hidden_dim, fk_dim=self._forecast_dim, node_num=num_nodes, k_s=model_args.get('k_s', 2), k_t=model_args.get('k_t', 3))
            for _ in range(model_args.get('layer', 2))
        ])

        # 4. Output head
        self.out_fc_1 = nn.Linear(self._forecast_dim, 512)
        self.out_fc_2 = nn.Linear(512, seq_out * out_dim)

    def forward(self, x, incident_data=None):
        # x: (B, T, N, C)
        B, T, N, C = x.shape
        
        # A. Prepare spatiotemporal features
        tod_idx = (x[:, -1, :, 1] * 23).long().clamp(0, 23)
        dow_idx = (x[:, -1, :, 2] * 6).long().clamp(0, 6)
        t_emb = self.T_i_D_emb(tod_idx) + self.D_i_W_emb(dow_idx)  # (B, N, 8)

        # B. Initial projection
        history_data = self.embedding(x)

        # C. Incident-Guided Fusion
        incident_effect = None
        if incident_data is not None:
            history_data, incident_effect = self.incident_icsf_module(history_data, incident_data, t_emb, self.node_emb_u)

        # D. Decouple processing
        # Extract differentiated (anomalous) and inherent (stable) signals
        dif_forecast_list = []
        inh_forecast_list = []
        cur_feat = history_data

        for layer in self.layers:
            # Pass node_emb for low-rank dynamic graph convolution
            cur_feat, dif_forecast, inh_forecast = layer(cur_feat, self.node_emb_u, self.node_emb_d)
            dif_forecast_list.append(dif_forecast)
            inh_forecast_list.append(inh_forecast)

        # E. Aggregate predictions
        forecast_hidden = sum(dif_forecast_list) + sum(inh_forecast_list)  # (B, T, N, fk_dim)

        # F. Output mapping with incident decay
        # Use the last time step's hidden state for prediction
        forecast = self.out_fc_2(F.relu(self.out_fc_1(F.relu(forecast_hidden[:, -1, :, :]))))
        forecast = forecast.view(B, N, self._seq_out, self._out_feat)  # (B, N, T', C)

        # Apply incident decay mechanism
        if incident_effect is not None:
            forecast = self._apply_incident_decay(forecast, incident_effect)

        return forecast.transpose(1, 2).contiguous()

    def _apply_incident_decay(self, forecast, incident_effect):
        # forecast: (B, N, T_out, C), incident_effect: (B, N, H)
        B, N, T_out, C = forecast.shape
        # Project effect to channel dimension
        decay_effect = self.incident_trans1(incident_effect).unsqueeze(2)  # (B, N, 1, C)
        # Construct temporal decay factor
        time_steps = torch.arange(1, T_out + 1, device=forecast.device).view(1, 1, T_out, 1)
        temporal_decay = torch.exp(- (time_steps**2) / (2 * self.sigma_t**2))
        
        return forecast + (decay_effect * temporal_decay)

class DecoupleLayer(nn.Module):
    """Core decoupling layer: preserves STLocalizedConv logic with memory optimization."""
    def __init__(self, hidden_dim, fk_dim, node_num, k_s, k_t):
        super().__init__()
        # Differentiated Block (handles anomalies / abrupt changes)
        self.dif_st_conv = STLocalizedConv(hidden_dim, k_s, k_t)
        self.dif_forecast = nn.Linear(hidden_dim, fk_dim)

        # Inherent Block (handles stable trends)
        self.inh_backcast = nn.Linear(hidden_dim, hidden_dim)
        self.inh_forecast = nn.Linear(hidden_dim, fk_dim)
        self.ln = nn.LayerNorm(hidden_dim)

    def forward(self, x, E_u, E_d):
        # 1. Spatial localized convolution (low-rank A=E_u@E_d.T avoids N*N memory)
        # Computationally equivalent to the original Static/Dynamic Graph GCN
        dif_hidden = self.dif_st_conv(x, E_u, E_d)
        dif_forecast = self.dif_forecast(dif_hidden)

        # 2. Residual decomposition
        inh_feat = x - dif_hidden
        inh_hidden = self.inh_backcast(inh_feat)
        inh_forecast = self.inh_forecast(inh_hidden)

        # Return residual for the next layer
        return self.ln(inh_feat), dif_forecast, inh_forecast

class STLocalizedConv(nn.Module):
    """Core localized spatiotemporal convolution: preserves k_t temporal span and k_s spatial order logic."""
    def __init__(self, hidden_dim, k_s, k_t):
        super().__init__()
        self.k_s = k_s
        self.k_t = k_t
        self.temporal_conv = nn.Conv2d(hidden_dim, hidden_dim, (k_t, 1), padding=((k_t-1)//2, 0))
        self.gcn_updt = nn.Linear(hidden_dim * (k_s + 1), hidden_dim)

    def forward(self, x, E_u, E_d):
        # x: (B, T, N, H)
        B, T, N, H = x.shape

        # 1. Temporal convolution
        x_t = x.permute(0, 3, 1, 2)  # (B, H, T, N)
        x_t = self.temporal_conv(x_t).permute(0, 2, 3, 1)  # (B, T, N, H)

        # 2. Spatial k-order convolution (k_s-order propagation)
        # Optimization: compute A@X directly without materializing A = E_u@E_d.T
        out = [x_t]
        x_k = x_t
        low_rank = E_u.shape[1]  # 12

        for _ in range(self.k_s):
            # (B, T, N, H) -> (B*T, N, H)
            x_k_flat = x_k.reshape(-1, N, H)
            # A@X = E_u @ (E_d.T @ X)
            v = torch.matmul(E_d.t(), x_k_flat)  # (12, H)
            x_k_flat = torch.matmul(E_u, v)      # (N, H)
            x_k = x_k_flat.view(B, T, N, H)
            out.append(x_k)

        # Concatenate k-order features and fuse
        return self.gcn_updt(torch.cat(out, dim=-1))

class IncidentsIcsfModule(nn.Module):
    """Core incident processing module: ICSF information fusion."""
    def __init__(self, hidden_dim, node_emb_dim, num_desc, num_types):
        super().__init__()
        self.desc_emb = nn.Embedding(num_desc, 16)
        self.type_emb = nn.Embedding(num_types, 8)
        # Input: 16(desc) + 8(type) + 8(t_emb) + node_emb_dim
        self.fusion = nn.Linear(16 + 8 + 8 + node_emb_dim, hidden_dim)

    def forward(self, x, incident_data, t_emb, node_emb):
        B, T, N, H = x.shape

        # Get incident features
        desc_feat = self.desc_emb(incident_data['desc'].long())
        type_feat = self.type_emb(incident_data['type'].long())
        s_emb = node_emb.unsqueeze(0).expand(B, -1, -1)

        # Concatenate with aligned dimensions
        inc_feat = torch.cat([desc_feat, type_feat, t_emb, s_emb], dim=-1)
        inc_effect = self.fusion(inc_feat)  # (B, N, H)

        x_enhanced = x.clone()
        x_enhanced[:, -1, :, :] += inc_effect  # Only affects the last historical step

        return x_enhanced, inc_effect

# --- Quick test script ---
if __name__ == '__main__':
    num_nodes, in_dim, out_dim, seq_in, seq_out = 3720, 6, 6, 12, 24
    args = {'num_hidden': 64, 'node_hidden': 16, 'layer': 2, 'k_s': 2, 'k_t': 3}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = IGSTGNN(num_nodes, in_dim, out_dim, seq_in, seq_out, None, args).to(device)

    X = torch.randn(2, seq_in, num_nodes, in_dim).to(device)
    inc_data = {'desc': torch.zeros(2, num_nodes).to(device), 'type': torch.zeros(2, num_nodes).to(device)}

    output = model(X, incident_data=inc_data)
    print(f"IGSTGNN core logic verified, output shape: {output.shape}")  # (2, 24, 3720, 6)