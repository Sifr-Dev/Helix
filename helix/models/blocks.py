"""Building blocks shared by every architecture.

Only two things differ between the models compared in this study: the
*token-mixing* sub-layer (attention vs. gated linear recurrence) and the
positional scheme.  Normalisation, MLP shape, residual layout, embedding and
head are byte-for-byte the same code path.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (Zhang & Sennrich, 2019)."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.to(dtype) * self.weight


class MLP(nn.Module):
    """Standard 2-matrix feed-forward block with GELU."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff)
        self.down = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.gelu(self.up(x))))


def alibi_slopes(n_heads: int) -> torch.Tensor:
    """ALiBi head slopes, 2^(-8(h+1)/H) (Press et al., 2022)."""
    return torch.tensor(
        [2.0 ** (-8.0 * (h + 1) / n_heads) for h in range(n_heads)], dtype=torch.float32
    )


class AttentionMixer(nn.Module):
    """Causal multi-head self-attention with an optional key/value cache.

    ``state`` is ``(k, v, pos)`` where ``k``/``v`` are ``(B, H, T_past, d_head)``
    and ``pos`` is the index of the next token to be written.  This exists so
    that the KV-cache memory and decode speed reported in the paper are
    *measured*, not estimated from a formula.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        pos_emb: str = "alibi",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.pos_emb = pos_emb
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("slopes", alibi_slopes(n_heads), persistent=False)

    def forward(
        self, x: torch.Tensor, state: tuple | None = None
    ) -> tuple[torch.Tensor, tuple | None]:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if state is None:
            k_all, v_all, pos0 = k, v, 0
        else:
            k_past, v_past, pos0 = state
            k_all = torch.cat([k_past, k], dim=2)
            v_all = torch.cat([v_past, v], dim=2)

        qpos = torch.arange(pos0, pos0 + T, device=x.device)
        kpos = torch.arange(k_all.shape[2], device=x.device)
        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.d_head)

        if self.pos_emb == "alibi":
            dist = (qpos[:, None] - kpos[None, :]).abs().float()  # (T, T_all)
            scores = scores - self.slopes[None, :, None, None] * dist[None, None]

        if T > 1 or pos0 > 0:
            # Mask strictly-future keys (also required for ALiBi, which would
            # otherwise reward negative distance with a positive bias).
            causal = kpos[None, :] <= qpos[:, None]  # (T, T_all)
            scores = scores.masked_fill(~causal[None, None], float("-inf"))

        attn = self.drop(F.softmax(scores.float(), dim=-1).to(scores.dtype))
        out = torch.matmul(attn, v_all)
        out = out.transpose(1, 2).reshape(B, T, self.d_model)
        return self.proj(out), (k_all, v_all, pos0 + T)

    def init_state(self, batch: int, device: torch.device) -> tuple:
        z = torch.zeros(batch, self.n_heads, 0, self.d_head, device=device)
        return (z, z.clone(), 0)


class RecurrentMixer(nn.Module):
    """Input-dependent gated *diagonal linear* recurrence (RG-LRU family).

    Per timestep, per channel (``update="convex"``, the default)::

        r_t = exp(-softplus(W_r x_t + b_r))       per-channel decay in (0, 1)
        i_t = sigmoid(W_i x_t + b_i)              write gate
        u_t = W_u x_t                             candidate, state_dim wide
        h_t = r_t * h_{t-1} + (1 - r_t) * (i_t * u_t)
        y_t = W_o (RMSNorm(h_t)) * silu(W_g x_t)

    The decay is a function of the *input* (selective, as in Mamba), the
    recurrence is element-wise (diagonal, as in S4D/Mamba's SSD), and the state
    ``h`` is ``(B, state_dim)`` per layer.  Inference memory is therefore
    constant in context length.

    ``update="rglru"`` implements the norm-preserving variant of De et al.
    (2024, eq. 3): ``h_t = a_t h_{t-1} + sqrt(1-a_t^2)(i_t u_t)`` with
    ``a_t = sqrt(1 - r_t^2)``.  It is kept as an ablation because it couples
    memory length to write strength.

    Deviations from the published RG-LRU, stated up front because they matter:
    the decay constant is ``c = 1`` rather than Griffin's ``c = 8`` (at
    ``d_model = 128`` with <=256-token sequences, ``c = 8`` saturates the
    gate near zero and the model cannot represent long delays), and the default
    update is the convex form.  ``tests/test_shapes.py`` pins the exact
    semantics and ``tests/test_init.py`` pins the initialisation.

    Training uses a chunked parallel scan (``chunk_size``): the recurrence is
    evaluated independently inside chunks of C steps (C sequential steps,
    vectorised over all chunks at once) and the chunk-boundary states are then
    propagated with a loop of T/C steps.  This is exact -- ``tests/`` asserts
    agreement with the naive loop.
    """

    def __init__(
        self,
        d_model: int,
        state_dim: int,
        c: float = 1.0,
        chunk_size: int = 8,
        update: str = "convex",
    ):
        super().__init__()
        if update not in ("convex", "rglru"):
            raise ValueError(f"unknown update={update!r}")
        self.d_model = d_model
        self.state_dim = state_dim
        self.c = c
        self.chunk_size = chunk_size
        self.update = update
        # The recurrence operates in state space, so the decay and the write
        # gate are state_dim wide. When state_dim == d_model (the default) this
        # is shape-identical to a d_model-wide parameterisation; the distinction
        # only matters for the state-width ablation.
        self.w_r = nn.Linear(d_model, state_dim, bias=True)
        self.w_i = nn.Linear(d_model, state_dim, bias=True)
        self.w_u = nn.Linear(d_model, state_dim, bias=False)
        self.w_o = nn.Linear(state_dim, d_model, bias=False)
        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.norm = RMSNorm(state_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # softplus(b_r) ~= 0.05 -> r ~= 0.95 (time constant ~20 steps) at init.
        with torch.no_grad():
            self.w_r.bias.fill_(-2.97)
            self.w_i.bias.fill_(0.0)

    # -- decay / gate computation -------------------------------------------
    def _gates(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (recurrent weight a_t, write scale s_t, write gate i_t)."""
        r = torch.exp(-self.c * F.softplus(self.w_r(x)))
        i = torch.sigmoid(self.w_i(x))
        if self.update == "convex":
            a = r
            s = 1.0 - r
        else:  # norm-preserving RG-LRU
            a = torch.sqrt(torch.clamp(1.0 - r * r, min=1e-6))
            s = r
        return a, s, i

    def _output_gate(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.w_o(self.norm(h)) * F.silu(self.w_g(x))

    # -- exact sequential scan (reference implementation) --------------------
    def scan_loop(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        B, T, D = a.shape
        h = torch.zeros(B, D, dtype=a.dtype, device=a.device)
        out = []
        for t in range(T):
            h = a[:, t] * h + b[:, t]
            out.append(h)
        return torch.stack(out, dim=1)

    # -- chunked parallel scan (used for training) ---------------------------
    def scan_chunked(self, a: torch.Tensor, b: torch.Tensor, chunk: int) -> torch.Tensor:
        B, T, D = a.shape
        pad = (-T) % chunk
        if pad:
            a = F.pad(a, (0, 0, 0, pad), value=1.0)  # decay=1 -> state passes through
            b = F.pad(b, (0, 0, 0, pad), value=0.0)
        Tp = T + pad
        n = Tp // chunk
        ac = a.reshape(B, n, chunk, D)
        bc = b.reshape(B, n, chunk, D)
        bc = bc.reshape(B * n, chunk, D)
        ac = ac.reshape(B * n, chunk, D)

        # Within-chunk states assuming zero initial state (vectorised over chunks).
        hs = []
        h = torch.zeros_like(bc[:, 0])
        for t in range(chunk):
            h = ac[:, t] * h + bc[:, t]
            hs.append(h)
        hs = torch.stack(hs, dim=1)  # (B*n, chunk, D)
        cum = torch.cumprod(ac, dim=1)  # cumulative decay inside the chunk
        chunk_total = cum[:, -1]  # (B*n, D)
        chunk_last = hs[:, -1]  # (B*n, D)

        hs = hs.reshape(B, n, chunk, D)
        cum = cum.reshape(B, n, chunk, D)
        chunk_total = chunk_total.reshape(B, n, D)
        chunk_last = chunk_last.reshape(B, n, D)

        # Propagate chunk-boundary states (n sequential steps, n = T/chunk).
        carry = torch.zeros(B, D, dtype=a.dtype, device=a.device)
        out = []
        for k in range(n):
            out.append(hs[:, k] + cum[:, k] * carry[:, None])
            carry = chunk_last[:, k] + chunk_total[:, k] * carry
        y = torch.stack(out, dim=1).reshape(B, n * chunk, D)
        return y[:, :T]

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a, s, i = self._gates(x)
        u = self.w_u(x)
        b = s * (i * u)
        if state is not None and state.shape[0] != 0:
            # Continue from a carried state: inject it at t = 0 as an extra
            # additive term (h_0 = a_0 * h_{-1} + b_0).
            b = b.clone()
            b[:, 0] = b[:, 0] + a[:, 0] * state
        h = self.scan_chunked(a, b, self.chunk_size)
        return self._output_gate(x, h), h[:, -1]

    def step(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-token decode step, O(1) state (used by the decode benchmark)."""
        a, s, i = self._gates(x)
        u = self.w_u(x)
        h = a * state + s * (i * u)
        return self._output_gate(x, h), h

    def init_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.state_dim, device=device)
