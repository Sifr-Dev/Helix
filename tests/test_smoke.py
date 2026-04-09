"""CPU smoke test: the whole pipeline, at a size that runs in seconds.

This is the test that must pass before anything is reported: it trains both
architectures on a tiny task and asserts that *learning happens at all*. A
model that cannot overfit 64 MQAR sequences has a code bug, not a scientific
finding.
"""

from __future__ import annotations

import torch

from helix.config import ModelConfig, TrainConfig
from helix.evaluate import evaluate
from helix.models.lm import HelixLM
from helix.tasks import MQAR, Induction

TINY = dict(vocab_size=16, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_pos=128)


def train_briefly(mixer: str, task, steps: int = 120, length=None, vocab=None):
    torch.manual_seed(0)
    cfg = dict(TINY, vocab_size=vocab or task.vocab_size)
    model = HelixLM(ModelConfig(mixer=mixer, **cfg))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(0)
    first = last = None
    for i in range(steps):
        b = task.batch(gen, 16, length)
        _, loss = model(b.input_ids, b.labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i < 10:
            first = loss.item() if first is None else 0.9 * first + 0.1 * loss.item()
        if i >= steps - 10:
            last = loss.item() if last is None else 0.9 * last + 0.1 * loss.item()
    model.eval()
    L0 = task.train_eval_length()
    ev = evaluate(model, task, n_batches=2, batch_size=32, lengths=(L0,))
    return first, last, ev[str(L0)]


def test_smoke_training_reduces_loss_attention():
    first, last, _ = train_briefly("attention", MQAR(n_keys=4, n_vals=4, seq_len=16))
    assert last < first, (first, last)


def test_smoke_training_reduces_loss_recurrence():
    first, last, _ = train_briefly("recurrence", MQAR(n_keys=4, n_vals=4, seq_len=16))
    assert last < first, (first, last)


def test_smoke_induction_overfits():
    """A 2-layer model must be able to memorise 16 short induction sequences."""
    task = Induction(period=8)
    _, _, m = train_briefly("attention", task, steps=300)
    # Chance is 1/16 = 0.0625; the assertion is "clearly above chance", not
    # "solved" -- a 32-dim 2-layer model in 300 CPU steps does not solve it.
    assert m["accuracy"] > 3 * task.chance, m


def test_train_module_end_to_end(tmp_path):
    """The entry point used by the grid runs, on a 20-step spec."""
    import json

    from helix.train import run

    spec = {
        "run_id": "smoke",
        "task": {"name": "mqar", "kwargs": {"n_keys": 4, "n_vals": 4, "seq_len": 16}},
        "model": dict(TINY, mixer="recurrence", vocab_size=16),
        "train": TrainConfig(steps=20, eval_every=10, eval_batches=2, log_every=5).to_dict(),
        "match": None,
    }
    res = run(spec)
    assert res["run_id"] == "smoke"
    assert res["train"]["tokens"] == 20 * 32 * 16
    assert "eval" in res
    assert res["model"]["params"] > 0
    path = tmp_path / "out.json"
    path.write_text(json.dumps(res))
    assert path.exists()
