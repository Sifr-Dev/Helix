"""Analytic cost accounting.

FLOPs are counted as multiply-accumulate x 2, forward pass only, per token.
Only terms that scale are included (layernorm, activations, softmax and the
element-wise recurrence are O(d) and omitted).

``state_bytes`` is the amount of per-sequence state that must be kept alive to
continue generation.  For attention that is the KV cache and grows linearly in
context; for the recurrence it is the (constant) hidden state.
"""

from __future__ import annotations

from .config import ModelConfig


def attention_layer_macs(cfg: ModelConfig, seq_len: int) -> int:
    d, h = cfg.d_model, cfg.n_heads
    proj = 3 * d * d + d * d  # qkv + output projection
    scores = seq_len * d  # Q K^T
    values = seq_len * d  # A V
    return proj + scores + values


def recurrence_layer_macs(cfg: ModelConfig) -> int:
    d, s = cfg.d_model, cfg.resolved_state_dim()
    gates = 2 * d * d  # decay projection + write gate
    write = d * s  # W_u
    read = s * d  # W_o
    out_gate = d * d  # W_g
    return gates + write + read + out_gate


def mlp_macs(cfg: ModelConfig) -> int:
    return 2 * cfg.d_model * cfg.d_ff


def n_attention_layers(cfg: ModelConfig) -> int:
    if cfg.mixer == "attention":
        return cfg.n_layers
    if cfg.mixer == "recurrence":
        return 0
    if cfg.attn_where == "last":
        return 1
    return sum(1 for i in range(cfg.n_layers) if i % cfg.attn_every == 0)


def flops_per_token(cfg: ModelConfig, seq_len: int) -> int:
    """Forward FLOPs per token for a full-sequence forward pass."""
    n_attn = n_attention_layers(cfg)
    n_rec = cfg.n_layers - n_attn
    macs = n_attn * attention_layer_macs(cfg, seq_len) + n_rec * recurrence_layer_macs(cfg)
    macs += cfg.n_layers * mlp_macs(cfg)
    macs += cfg.d_model * cfg.vocab_size  # lm head
    return 2 * macs


def training_flops_per_token(cfg: ModelConfig, seq_len: int) -> int:
    """~6N per token rule (3x forward) for the non-embedding transformer part."""
    return 3 * flops_per_token(cfg, seq_len)


def state_bytes_per_sequence(cfg: ModelConfig, seq_len: int, dtype_bytes: int = 4) -> int:
    """Bytes of incremental-generation state after ``seq_len`` tokens."""
    n_attn = n_attention_layers(cfg)
    n_rec = cfg.n_layers - n_attn
    # k and v caches, full d_model each (no GQA)
    kv = n_attn * 2 * seq_len * cfg.d_model * dtype_bytes
    rec = n_rec * cfg.resolved_state_dim() * dtype_bytes
    return kv + rec


def decode_macs_per_token(cfg: ModelConfig, seq_len: int) -> int:
    """MACs to produce one token when ``seq_len`` tokens are in context."""
    n_attn = n_attention_layers(cfg)
    n_rec = cfg.n_layers - n_attn
    macs = n_attn * attention_layer_macs(cfg, seq_len) + n_rec * recurrence_layer_macs(cfg)
    macs += cfg.n_layers * mlp_macs(cfg) + cfg.d_model * cfg.vocab_size
    return macs
