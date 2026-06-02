"""The language model shell: embedding -> N blocks -> head.

Every compared architecture uses this exact class; only the token-mixing
sub-layer and positional scheme change.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .blocks import AttentionMixer, MLP, RMSNorm, RecurrentMixer


class Block(nn.Module):
    """Pre-norm residual block: mixer then MLP (identical for all models)."""

    def __init__(self, cfg: ModelConfig, kind: str) -> None:
        super().__init__()
        self.kind = kind
        if kind == "attention":
            self.mixer: nn.Module = AttentionMixer(
                cfg.d_model, cfg.n_heads, cfg.pos_emb, cfg.dropout
            )
        elif kind == "recurrence":
            self.mixer = RecurrentMixer(
                cfg.d_model,
                cfg.resolved_state_dim(),
                cfg.rglru_c,
                cfg.chunk_size,
                cfg.recur_update,
            )
        else:  # pragma: no cover - guarded by ModelConfig
            raise ValueError(kind)
        self.norm1 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, state):
        y, state = self.mixer(self.norm1(x), state)
        x = x + self.drop(y)
        x = x + self.drop(self.mlp(self.norm2(x)))
        return x, state


class HelixLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos_emb == "abs":
            self.pos = nn.Parameter(torch.zeros(cfg.max_pos, cfg.d_model))
        else:
            self.register_parameter("pos", None)
        self.blocks = nn.ModuleList([Block(cfg, self._kind(i)) for i in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight
        self._init_weights()

    def _kind(self, i: int) -> str:
        m = self.cfg.mixer
        if m == "attention":
            return "attention"
        if m == "recurrence":
            return "recurrence"
        # hybrid: attention on every attn_every-th layer starting at 0, or on
        # the final layer only (``attn_where="last"``).
        if self.cfg.attn_where == "last":
            return "attention" if i == self.cfg.n_layers - 1 else "recurrence"
        return "attention" if i % self.cfg.attn_every == 0 else "recurrence"

    def _init_weights(self) -> None:
        """Generic init, then let each mixer re-apply its own.

        Order matters: a generic "zero all biases" pass silently destroys the
        decay bias of the recurrence, which is the parameter that sets the
        initial memory horizon.  ``tests/test_init.py`` pins this.
        """
        std = 0.02
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, mean=0.0, std=std)
            elif "bias" in name:
                nn.init.zeros_(p)
        for m in self.modules():
            if isinstance(m, RMSNorm):
                with torch.no_grad():
                    m.weight.fill_(1.0)
        with torch.no_grad():
            self.embed.weight.normal_(0.0, std)
        # Mixer-specific initialisation runs last so that it wins.
        for blk in self.blocks:
            reset = getattr(blk.mixer, "_reset_parameters", None)
            if reset is not None:
                reset()

    # -- stateless full-sequence forward ------------------------------------
    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = tokens.shape
        x = self.embed(tokens)
        if self.pos is not None:
            if T > self.pos.shape[0]:
                raise ValueError(f"sequence length {T} exceeds max_pos {self.pos.shape[0]}")
            x = x + self.pos[:T]
        state = self.init_state(B, tokens.device)
        for i, blk in enumerate(self.blocks):
            x, _ = blk(x, state[i])
        logits = self.head(self.norm_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss

    # -- incremental decoding ------------------------------------------------
    def init_state(self, batch: int, device: torch.device) -> list:
        st = []
        for blk in self.blocks:
            st.append(blk.mixer.init_state(batch, device))
        return st

    @torch.no_grad()
    def advance(self, tokens: torch.Tensor, state: list) -> tuple[torch.Tensor, list]:
        """Process a chunk *continuing from* ``state``.

        Used for chunked prefill so that attention does not have to materialise a
        T x T score matrix for very long prompts.  Mathematically identical to a
        single forward pass over the concatenation.
        """
        B, T = tokens.shape
        x = self.embed(tokens)
        if self.pos is not None:
            pos0 = _state_len(state)
            if pos0 + T > self.pos.shape[0]:
                raise ValueError("positional embedding exhausted")
            x = x + self.pos[pos0 : pos0 + T]
        new_state = []
        for i, blk in enumerate(self.blocks):
            x, s = blk(x, state[i])
            new_state.append(s)
        return self.head(self.norm_f(x))[:, -1], new_state

    @torch.no_grad()
    def prefill(
        self, tokens: torch.Tensor, chunk: int | None = None
    ) -> tuple[torch.Tensor, list]:
        """Process a prompt, return logits for the last position and the state."""
        B, T = tokens.shape
        state = self.init_state(B, tokens.device)
        if chunk is None or T <= chunk:
            return self.advance(tokens, state)
        logits = None
        for start in range(0, T, chunk):
            logits, state = self.advance(tokens[:, start : start + chunk], state)
        return logits, state

    @torch.no_grad()
    def step(self, token: torch.Tensor, state: list) -> tuple[torch.Tensor, list]:
        """One decode step. ``token`` has shape (B,)."""
        B = token.shape[0]
        x = self.embed(token)[:, None, :]  # (B,1,d)
        if self.pos is not None:
            pos = _state_len(state)
            if pos >= self.pos.shape[0]:
                raise ValueError("positional embedding exhausted")
            x = x + self.pos[pos][None, None, :]
        new_state = []
        for blk, st in zip(self.blocks, state):
            y, st_new = blk.mixer(blk.norm1(x), st)
            x = x + y
            x = x + blk.mlp(blk.norm2(x))
            new_state.append(st_new)
        return self.head(self.norm_f(x))[:, -1], new_state


def _state_len(state: list) -> int:
    """Number of tokens already consumed, read off the attention KV cache."""
    for s in state:
        if isinstance(s, tuple):
            return s[2]
    # Pure-recurrence model: no positional embedding can be in use.
    return 0


def count_parameters(
    model: "HelixLM", non_embedding: bool = False, include_pos: bool = False
) -> int:
    """Trainable parameters, excluding the absolute positional table.

    A learned positional table is an additive lookup with zero FLOPs; counting
    it would let the ablation variant buy "parameters" that do not change the
    computation.  It is reported separately in the results JSON.
    """
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if non_embedding:
        n -= model.embed.weight.numel()
    if not include_pos and getattr(model, "pos", None) is not None:
        n -= model.pos.numel()
    return n


def parameter_breakdown(model: HelixLM) -> dict[str, int]:
    """Per-component parameter counts (used in the fairness table)."""
    out = {"embedding": model.embed.weight.numel()}
    attn = rec = mlp = norm = 0
    for blk in model.blocks:
        for name, p in blk.mixer.named_parameters():
            if blk.kind == "attention":
                attn += p.numel()
            else:
                rec += p.numel()
        mlp += sum(p.numel() for p in blk.mlp.parameters())
        norm += sum(p.numel() for n, p in blk.named_parameters() if "norm" in n)
    out.update(attention=attn, recurrence=rec, mlp=mlp, norm=norm)
    out["head"] = 0 if model.cfg.tie_embeddings else model.head.weight.numel()
    return out
