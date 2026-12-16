"""SentinelNet champion architecture (ADR-0026/0031).

Dual-stream (aggregate|host) delta-augmented GRU encoders, learned-query
attention pooling, MLP fusion, separate risk/intensity heads per horizon.
Input (batch, 10, 49): 24 aggregate + 24 host features + coverage mask.
"""
import torch
from torch import nn

HORIZONS = (1, 2, 4, 10)


class SentinelNet(nn.Module):
    def __init__(self, input_dim=49, agg_dim=24, d_model=48, hidden=64,
                 dropout=0.2, use_delta=True, use_attention=True,
                 dual_stream=True):
        super().__init__()
        self.agg_dim, self.use_delta = agg_dim, use_delta
        self.use_attention, self.dual_stream = use_attention, dual_stream
        mult = 2 if use_delta else 1
        if dual_stream:
            self.proj_agg = nn.Linear(agg_dim * mult, d_model)
            self.proj_host = nn.Linear((input_dim - agg_dim) * mult, d_model)
            self.gru_agg = nn.GRU(d_model, hidden, batch_first=True)
            self.gru_host = nn.GRU(d_model, hidden, batch_first=True)
            fused = hidden * 2
        else:
            self.proj = nn.Linear(input_dim * mult, d_model)
            self.gru = nn.GRU(d_model, hidden, batch_first=True)
            fused = hidden
        self.query = nn.Parameter(torch.randn(fused) * 0.1)
        self.fuse = nn.Sequential(nn.Linear(fused, hidden), nn.ReLU(),
                                  nn.Dropout(dropout))
        self.risk_heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in HORIZONS])
        self.intensity_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid()) for _ in HORIZONS])

    def _augment(self, x):
        if not self.use_delta:
            return x
        delta = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)
        return torch.cat([x, delta], 2)

    def _pool(self, out):
        if not self.use_attention:
            return out[:, -1]
        scores = torch.einsum("bth,h->bt", out, self.query[:out.size(2)]) \
            / (out.size(2) ** 0.5)
        weights = torch.softmax(scores, 1)
        return torch.einsum("bt,bth->bh", weights, out)

    def forward(self, x):
        if self.dual_stream:
            a = self.gru_agg(self.proj_agg(self._augment(x[:, :, :self.agg_dim])))[0]
            h = self.gru_host(self.proj_host(self._augment(x[:, :, self.agg_dim:])))[0]
            fused_steps = torch.cat([a, h], 2)
            z = self._pool(fused_steps) if self.use_attention else fused_steps[:, -1]
        else:
            out = self.gru(self.proj(self._augment(x)))[0]
            z = self._pool(out)
        z = self.fuse(z)
        return (torch.cat([hd(z) for hd in self.risk_heads], 1),
                torch.cat([hd(z) for hd in self.intensity_heads], 1))
