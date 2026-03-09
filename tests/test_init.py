"""Initialisation regressions.

Bug this file exists for: the generic "zero every bias" pass in
``HelixLM._init_weights`` ran *after* the recurrent mixer set its decay bias,
silently resetting the recurrence to a one-step memory horizon. Every recurrent
run then sat at exactly the uniform-prediction loss for its whole budget, which
looks like a scientific result ("recurrences cannot copy") and is not one.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from helix.config import ModelConfig
from helix.models.lm import HelixLM


def _model(**kw) -> HelixLM:
    cfg = ModelConfig(vocab_size=32, d_model=64, n_layers=2, n_heads=2, d_ff=128, **kw)
    return HelixLM(cfg)


def test_recurrence_decay_bias_survives_generic_init():
    m = _model(mixer="recurrence")
    for blk in m.blocks:
        bias = blk.mixer.w_r.bias
        assert torch.allclose(bias, torch.full_like(bias, -2.97)), bias[:4]
        decay = torch.exp(-F.softplus(bias))
        # ~0.95 => a time constant of ~20 steps at initialisation
        assert 0.90 < decay.mean().item() < 0.98, decay.mean().item()


def test_recurrence_write_gate_bias_starts_at_zero():
    m = _model(mixer="recurrence")
    for blk in m.blocks:
        assert torch.allclose(blk.mixer.w_i.bias, torch.zeros_like(blk.mixer.w_i.bias))


def test_rmsnorm_gains_start_at_one():
    m = _model(mixer="attention")
    for mod in m.modules():
        if mod.__class__.__name__ == "RMSNorm":
            assert torch.allclose(mod.weight, torch.ones_like(mod.weight))


def test_initial_state_is_not_degenerate():
    """At init the state must carry information across the training length.

    We check the *sensitivity* of the final hidden state to an early input: if
    the decay were initialised to ~0 (the bug), this would be ~0 and no gradient
    could reach back to the prompt.
    """
    torch.manual_seed(0)
    m = _model(mixer="recurrence").eval()
    x = torch.randn(1, 64, 64)
    with torch.no_grad():
        a, s, i = m.blocks[0].mixer._gates(x)
        b = s * (i * m.blocks[0].mixer.w_u(x))
        h = m.blocks[0].mixer.scan_loop(a, b)
        # zero the input at t=0 and see how much h at t=63 moves
        b2 = b.clone()
        b2[:, 0] = 0
        h2 = m.blocks[0].mixer.scan_loop(a, b2)
    relative = (h[:, -1] - h2[:, -1]).norm() / h[:, -1].norm()
    assert relative.item() > 0.01, relative.item()
