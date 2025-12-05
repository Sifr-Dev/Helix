"""Model construction with parameter matching.

Fairness protocol
-----------------
We fix ``d_model``, ``n_layers``, ``n_heads``, the embedding/head and the
residual layout, then choose the MLP width ``d_ff`` of the recurrent model so
that its *total* parameter count matches the attention baseline to <1%.  The
resulting difference in FLOPs/token is measured and reported rather than
assumed away -- see :mod:`helix.accounting`.
"""

from __future__ import annotations

from ..config import ModelConfig
from .lm import HelixLM, count_parameters


def build_model(cfg: ModelConfig) -> HelixLM:
    return HelixLM(cfg)


def match_d_ff(
    base: ModelConfig,
    target_params: int,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    """Smallest ``d_ff`` (multiple of 16) whose model has >= ``target_params``.

    Parameter count is monotone in ``d_ff``, so a linear scan over a small
    bracket is exact and cheap (each build is ~1 ms at these sizes).
    """
    lo = lo if lo is not None else max(16, base.d_model // 2)
    hi = hi if hi is not None else 16 * base.d_model
    best, best_err = lo, None
    for d_ff in range(lo, hi + 1, 16):
        n = count_parameters(build_model(base.with_(d_ff=d_ff)))
        err = abs(n - target_params)
        if best_err is None or err < best_err:
            best, best_err = d_ff, err
        if n >= target_params:
            break
    # Neighbouring step may be closer; check the one just below.
    for d_ff in (best - 16, best):
        if d_ff >= lo:
            n = count_parameters(build_model(base.with_(d_ff=d_ff)))
            if abs(n - target_params) < best_err:
                best, best_err = d_ff, abs(n - target_params)
    return best


def build_matched_pair(
    attention_cfg: ModelConfig,
    mixer: str = "recurrence",
    **overrides,
) -> tuple[HelixLM, HelixLM, dict]:
    """Return (attention_ref, matched_model, match_info)."""
    ref = build_model(attention_cfg)
    target = count_parameters(ref)
    cand = attention_cfg.with_(mixer=mixer, **overrides)
    d_ff = match_d_ff(cand, target)
    cand = cand.with_(d_ff=d_ff)
    model = build_model(cand)
    n = count_parameters(model)
    info = {
        "reference_params": target,
        "matched_params": n,
        "params_ratio": n / target,
        "matched_d_ff": d_ff,
        "reference_d_ff": attention_cfg.d_ff,
    }
    return ref, model, info
