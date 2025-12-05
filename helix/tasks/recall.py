"""Multi-query associative recall (MQAR).

Adapted from Arora et al. (2023, "Zoology") and Jelassi et al. (2024).  A
sequence of 2-token slots is generated left to right.  Each slot is either a
*new* (key, value) pair, or a *query*: a previously introduced key whose value
the model must emit.  Key/value bindings are resampled for every sequence, so
the mapping cannot be memorised across examples and must be read out of the
model's own memory of the prefix.

Scoring convention: ``labels[t]`` is the token that follows ``input_ids[t]``.
A slot is ``(key, value)``, so the value must be predicted at the key position
-- before the value is visible.  Only *query* slots are scored; at a new-pair
slot the value is by construction unpredictable.

Slot choice is a coin flip (subject to the key budget), so the position of the
first query carries no information; this removes the strongest positional
confound that a fixed-size recurrent state could exploit.
"""

from __future__ import annotations

import torch

from .base import Batch, Task, token_accuracy

class MQAR(Task):
    name = "mqar"
    primary_metric = "accuracy"

    def __init__(
        self,
        n_keys: int = 8,
        n_vals: int = 8,
        p_pair: float = 0.5,
        seq_len: int = 64,
    ) -> None:
        self.n_keys = n_keys
        self.n_vals = n_vals
        self.p_pair = p_pair
        self.seq_len = seq_len
        self.vocab_size = n_keys + n_vals
        self.chance = 1.0 / n_vals
        self.eval_lengths = (seq_len, 2 * seq_len, 3 * seq_len)

    def spec(self):
        d = super().spec()
        d.update(n_keys=self.n_keys, n_vals=self.n_vals, p_pair=self.p_pair)
        return d

    def batch(self, gen: torch.Generator, batch: int, seq_len: int | None = None) -> Batch:
        L = seq_len or self.seq_len
        if L % 2:
            raise ValueError("MQAR sequence length must be even")
        slots = L // 2
        ids = torch.zeros(batch, L, dtype=torch.long)
        labels = torch.full((batch, L), -100, dtype=torch.long)

        val_of_key = torch.randint(0, self.n_vals, (batch, self.n_keys), generator=gen)
        used = torch.zeros(batch, self.n_keys, dtype=torch.bool)
        n_used = torch.zeros(batch, dtype=torch.long)
        rows = torch.arange(batch)
        neg = torch.full((batch, self.n_keys), -1.0)

        for s in range(slots):
            coin = torch.rand(batch, generator=gen)
            want_pair = (coin < self.p_pair) & (n_used < self.n_keys)
            want_pair = want_pair | (n_used == 0)  # first slot must be a pair
            score = torch.rand(batch, self.n_keys, generator=gen)
            k_new = torch.where(used, neg, score).argmax(-1)
            k_q = torch.where(used, score, neg).argmax(-1)
            key = torch.where(want_pair, k_new, k_q)
            val = val_of_key[rows, key] + self.n_keys

            ids[:, 2 * s] = key
            ids[:, 2 * s + 1] = val  # the true value is always visible to the reader
            labels[:, 2 * s] = torch.where(want_pair, torch.full_like(val, -100), val)
            used[rows, key] = True
            n_used += want_pair.long()
        return Batch(ids, labels)

    def score(self, logits, labels):
        correct, total = token_accuracy(logits, labels)
        return {"accuracy": (correct.item(), total.item())}
