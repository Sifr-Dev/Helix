"""Tensor-shape, causality and incremental-decoding equivalence tests."""

from __future__ import annotations

import pytest
import torch

from helix.accounting import state_bytes_per_sequence
from helix.config import ModelConfig
from helix.models.blocks import RecurrentMixer
from helix.models.lm import HelixLM, count_parameters

MIXERS = ["attention", "recurrence", "hybrid"]
D = 32
V = 24


def cfg(mixer: str, **kw) -> ModelConfig:
    base = dict(
        vocab_size=V,
        d_model=D,
        n_layers=3,
        n_heads=4,
        d_ff=64,
        mixer=mixer,
        max_pos=256,
    )
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("mixer", MIXERS)
def test_forward_shapes(mixer):
    m = HelixLM(cfg(mixer))
    tokens = torch.randint(0, V, (2, 17))
    logits, loss = m(tokens)
    assert logits.shape == (2, 17, V)
    assert loss is None
    targets = torch.randint(0, V, (2, 17))
    logits, loss = m(tokens, targets)
    assert logits.shape == (2, 17, V)
    assert torch.isfinite(loss) and loss.item() > 0


@pytest.mark.parametrize("mixer", MIXERS)
def test_loss_ignores_masked_positions(mixer):
    m = HelixLM(cfg(mixer))
    m.eval()
    tokens = torch.randint(0, V, (2, 9))
    targets = torch.randint(0, V, (2, 9))
    masked = targets.clone()
    masked[:, :4] = -100
    torch.manual_seed(0)
    _, l_all = m(tokens, targets)
    torch.manual_seed(0)
    m2 = HelixLM(cfg(mixer))
    m2.load_state_dict(m.state_dict())
    _, l_masked = m2(tokens, masked)
    assert torch.isfinite(l_masked)
    assert not torch.allclose(l_all, l_masked)


@pytest.mark.parametrize("mixer", MIXERS)
def test_causality(mixer):
    """Changing a future token must not change earlier logits."""
    torch.manual_seed(0)
    m = HelixLM(cfg(mixer)).eval()
    tokens = torch.randint(0, V, (1, 12))
    other = tokens.clone()
    other[0, 7] = (other[0, 7] + 1) % V
    with torch.no_grad():
        a, _ = m(tokens)
        b, _ = m(other)
    torch.testing.assert_close(a[:, :7], b[:, :7])
    assert not torch.allclose(a[:, 7:], b[:, 7:])


@pytest.mark.parametrize("mixer", MIXERS)
def test_incremental_decoding_matches_full_forward(mixer):
    """Prefill + N single-token steps must equal one full forward pass."""
    torch.manual_seed(3)
    m = HelixLM(cfg(mixer)).eval()
    tokens = torch.randint(0, V, (2, 10))
    with torch.no_grad():
        full, _ = m(tokens)
        logits, state = m.prefill(tokens[:, :6])
        outs = [logits]
        for t in range(6, 10):
            logits, state = m.step(tokens[:, t], state)
            outs.append(logits)
    inc = torch.stack(outs, dim=1)
    torch.testing.assert_close(inc, full[:, 5:], atol=1e-5, rtol=1e-4)


def test_scan_chunked_matches_loop():
    torch.manual_seed(0)
    mix = RecurrentMixer(d_model=16, state_dim=16, chunk_size=8)
    for T in (1, 7, 8, 33, 64):
        x = torch.randn(2, T, 16)
        a, s, i = mix._gates(x)
        b = s * (i * mix.w_u(x))
        ref = mix.scan_loop(a, b)
        got = mix.scan_chunked(a, b, 8)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-5)


def test_recurrent_state_is_constant_in_context():
    c = cfg("recurrence", n_layers=3, d_model=32)
    sizes = {state_bytes_per_sequence(c, T) for T in (16, 128, 2048, 16384)}
    assert len(sizes) == 1
    c_att = cfg("attention", n_layers=3, d_model=32)
    s = [state_bytes_per_sequence(c_att, T) for T in (16, 128, 2048)]
    assert s[0] < s[1] < s[2]
    # linear in context
    assert state_bytes_per_sequence(c_att, 2048) == 8 * state_bytes_per_sequence(
        c_att, 256
    )


def test_measured_state_matches_formula():
    """The analytic state size agrees with the real tensors held after decoding."""
    for mixer in ("attention", "recurrence"):
        m = HelixLM(cfg(mixer, n_layers=2)).eval()
        with torch.no_grad():
            _, state = m.prefill(torch.randint(0, V, (1, 16)))
        real = 0
        for s in state:
            if isinstance(s, tuple):
                real += 2 * s[0].numel() * 4  # k and v, fp32
            else:
                real += s.numel() * 4
        expected = state_bytes_per_sequence(cfg(mixer, n_layers=2), 16)
        assert real == expected, (mixer, real, expected)


def test_parameter_matching_is_close():
    from helix.grid import model_for

    for task, variant in [("mqar", "recurrence"), ("copy", "hybrid"), ("charlm", "recurrence")]:
        _, info = model_for(task, variant)
        assert abs(info["params_ratio"] - 1.0) < 0.01, (task, variant, info)


def test_count_parameters_excludes_positional_table():
    c = cfg("attention", pos_emb="abs", max_pos=256)
    m = HelixLM(c)
    assert count_parameters(m) < count_parameters(m, include_pos=True)
    assert count_parameters(m) == sum(
        p.numel() for n, p in m.named_parameters() if n != "pos" and "embed" not in n
    ) + m.embed.weight.numel()
