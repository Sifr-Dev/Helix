"""Evaluation helpers.

All evaluation uses a dedicated torch.Generator seeded per (task, length) so
that every architecture is scored on *identical* batches.
"""

from __future__ import annotations

import torch

from .tasks.base import Task


@torch.no_grad()
def evaluate(
    model,
    task: Task,
    *,
    seed: int = 12345,
    n_batches: int = 16,
    batch_size: int = 64,
    lengths: tuple[int, ...] | None = None,
) -> dict:
    """Return ``{length: {metric: value}}`` plus the primary metric at each length."""
    model.eval()
    device = next(model.parameters()).device
    lengths = lengths or (task.train_eval_length(),)
    out: dict[str, dict[str, float]] = {}
    n_heads = getattr(getattr(model, "cfg", None), "n_heads", 1)
    for L in lengths:
        gen = torch.Generator().manual_seed(seed + 7919 * L)
        # Attention materialises a (batch, heads, T, T) score tensor. Keep that
        # under a fixed float budget so that evaluating an 8x-length sequence
        # does not depend on how much VRAM happens to be free. The budget is
        # chosen so that every configuration in the main grid keeps its full
        # evaluation batch, i.e. existing numbers are unaffected.
        bs = max(4, min(batch_size, int(3e8 // max(1, n_heads * L * L))))
        num: dict[str, float] = {}
        den: dict[str, float] = {}
        for _ in range(n_batches):
            batch = task.batch_eval(gen, bs, L)
            ids = batch.input_ids.to(device)
            labels = batch.labels.to(device)
            logits, _ = model(ids)
            scores = task.score(logits, labels)
            for k, (n, d) in scores.items():
                num[k] = num.get(k, 0.0) + n
                den[k] = den.get(k, 0.0) + d
        metrics = {k: num[k] / den[k] for k in num}
        out[str(L)] = task.finalize(metrics)
    model.train()
    return out


def summarize_eval(ev: dict, primary: str) -> dict:
    """Pick the primary metric at every evaluated length."""
    return {
        "lengths": [int(k) for k in ev],
        "primary": [ev[k][primary] for k in ev],
        "names": [primary] * len(ev),
    }
