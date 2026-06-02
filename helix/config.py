"""Immutable configuration objects.

Everything that can influence a number in the paper lives here, so that a run
is fully described by the JSON blob written next to its results.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

MixerKind = Literal["attention", "recurrence", "hybrid"]
PosKind = Literal["alibi", "abs", "none"]


@dataclass(frozen=True)
class ModelConfig:
    """Architecture description for :class:`helix.models.lm.HelixLM`.

    Fairness knobs
    --------------
    ``d_ff`` is the only degree of freedom used to match parameter counts
    across mixers (see :func:`helix.models.factory.build_matched_pair`).
    """

    vocab_size: int = 64
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512

    mixer: MixerKind = "attention"
    # Only used when ``mixer == "hybrid"``: layer i gets attention iff
    # ``i % attn_every == 0``.  ``attn_every=4`` with 4 layers -> 1 attention
    # layer at the bottom, 3 recurrent layers above it (RecurrentGemma-style).
    attn_every: int = 4
    # "first": attention on layer 0 (RecurrentGemma pattern).
    # "last":  attention on the final layer, i.e. at the readout.
    attn_where: str = "first"

    # Recurrent mixer
    state_dim: int | None = None  # defaults to d_model
    rglru_c: float = 1.0  # decay range constant; see RecurrentMixer docstring
    chunk_size: int = 32  # parallel-scan chunking; eval-exact, see tests
    recur_update: str = "convex"  # convex | rglru

    # Attention mixer
    pos_emb: PosKind = "alibi"
    max_pos: int = 8192

    tie_embeddings: bool = True
    dropout: float = 0.0

    def resolved_state_dim(self) -> int:
        return self.d_model if self.state_dim is None else self.state_dim

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_(self, **kw: Any) -> "ModelConfig":
        return replace(self, **kw)


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation hyper-parameters. Identical across all architectures."""

    steps: int = 1500
    batch_size: int = 32
    seq_len: int = 128
    lr: float = 1e-3
    min_lr_frac: float = 0.05
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95
    seed: int = 0
    log_every: int = 25
    eval_every: int = 250
    eval_batches: int = 16
    eval_batch_size: int = 64
    threads: int = 2
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
