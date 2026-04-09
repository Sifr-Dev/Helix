"""Exact string copying.

Sequence: ``BOS s[0..D-1] SEP s[0..D-1]``.  Only the second copy is scored, so
the model must read the tokens out of its own representation of the prefix --
the mechanism Jelassi et al. (2024) show favours content-addressable attention
over a fixed-size recurrent state.

Trained at one length ``D_train`` and evaluated at several lengths, so the
metric doubles as a length-generalisation probe.  ``exact_match`` requires all
D tokens of the copy to be correct.
"""

from __future__ import annotations

import torch

from .base import Batch, Task, token_accuracy

V_DATA = 16
SEP = 16
BOS = 17
VOCAB = 18


class Copy(Task):
    name = "copy"
    vocab_size = VOCAB
    primary_metric = "token_accuracy"
    chance = 1.0 / V_DATA
    eval_lengths = (16, 32, 64, 128, 256)

    def __init__(self, data_len: int = 32) -> None:
        self.data_len = data_len
        self.eval_lengths = (data_len, 2 * data_len, 4 * data_len, 8 * data_len)

    @property
    def seq_len(self) -> int:  # type: ignore[override]
        return 2 * self.data_len + 2

    def train_eval_length(self) -> int:
        return self.data_len

    length_units = "symbols"

    def batch(self, gen: torch.Generator, batch: int, length: int | None = None) -> Batch:
        # ``length`` is the number of symbols to copy (not the token length).
        D = length or self.data_len
        data = torch.randint(0, V_DATA, (batch, D), generator=gen)
        ids = torch.empty(batch, 2 * D + 2, dtype=torch.long)
        ids[:, 0] = BOS
        ids[:, 1 : 1 + D] = data
        ids[:, 1 + D] = SEP
        ids[:, 2 + D :] = data  # noqa: E203  (slice spacing)

        labels = torch.full_like(ids, -100)
        labels[:, 1 + D : 2 * D + 1] = data  # predict each copy token
        return Batch(ids, labels)

    def spec(self):
        d = super().spec()
        d["kwargs"] = {"data_len": self.data_len}
        return d

    def score(self, logits, labels):
        correct, total = token_accuracy(logits, labels)
        pred = logits.argmax(-1)
        mask = labels.ne(-100)
        per_seq_ok = ((pred.eq(labels) | ~mask).all(dim=1)).float().sum()
        return {
            "token_accuracy": (correct.item(), total.item()),
            "exact_match": (per_seq_ok.item(), float(labels.shape[0])),
        }
