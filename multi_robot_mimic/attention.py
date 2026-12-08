"""PartyMimic's causal history and cross-attention encoder.

Source: Roboparty/PartyMimic, src/partymimic/networks.py
Git blob: 45579008b3701b6c5912265df1c656e99ae2e893
See THIRD_PARTY_NOTICES.md.
"""

import torch
from torch import nn

from .network_base import mlp


class _MHA(nn.Module):
    """Multi-head attention from Linear projections (Muon sees them as matrices) and scaled_dot_product_attention."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, y, causal: bool = False):
        B, n, d = x.shape
        sp = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)  # noqa: E731
        out = nn.functional.scaled_dot_product_attention(sp(self.q(x)), sp(self.k(y)), sp(self.v(y)), is_causal=causal)
        return self.o(out.transpose(1, 2).reshape(B, n, d))


def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(0, d, 2, dtype=torch.float32)
    ang = pos / 10000 ** (i / d)
    return torch.stack((ang.sin(), ang.cos()), -1).flatten(1)


class XAttnEncoder(nn.Module):
    """RGMT's dynamics-conditioned command encoder: a causal Transformer block over the (normalized) observation history
    gives the dynamics embedding h_t (its newest token); the query MLP(h_t) attends to the goal frames' tokens (MLP +
    sinusoidal position) in one pre-LN cross-attention block; u_t = LN(...) in R^d."""

    def __init__(self, obs_dim: int, frame_dim: int, K: int, hist: int, d: int = 128, heads: int = 4):
        super().__init__()
        self.K = K
        self.obs_in = mlp(obs_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_h", _sinusoid(hist, d))
        self.ln_h1, self.sa, self.ln_h2, self.ff_h = nn.LayerNorm(d), _MHA(d, heads), nn.LayerNorm(d), mlp(d, [2 * d], d, act=nn.SiLU)
        self.q_mlp = mlp(d, [d], d, act=nn.SiLU)
        self.cmd = mlp(frame_dim, [d], d, act=nn.SiLU)
        self.register_buffer("pos_c", _sinusoid(K, d))
        self.ln_q, self.xa, self.ln_s, self.ff = nn.LayerNorm(d), _MHA(d, heads), nn.LayerNorm(d), mlp(d, [2 * d], d, act=nn.SiLU)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, o_n: torch.Tensor, g_n: torch.Tensor) -> torch.Tensor:
        x = self.obs_in(o_n) + self.pos_h
        x = x + self.sa(self.ln_h1(x), self.ln_h1(x), causal=True)
        x = x + self.ff_h(self.ln_h2(x))
        q = self.q_mlp(x[:, -1:])  # (B, 1, d)
        Z = self.cmd(g_n.unflatten(-1, (self.K, -1))) + self.pos_c
        s = q + self.xa(self.ln_q(q), Z)
        s = s + self.ff(self.ln_s(s))
        return self.ln_out(s).squeeze(1)
