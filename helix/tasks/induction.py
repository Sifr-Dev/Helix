"""Induction: in-context bigram matching.

Sequence: ``BOS s[0..P-1] s[0..P-1] EOS``.  At the second occurrence of
``s[j]`` the model must emit ``s[j+1]``.  A model that merely repeats the token
it saw ``P`` steps ago (a positional offset) gets ``s[j]`` and fails; a model
that matches the *current* token against the prefix and copies what followed it
succeeds.  That is exactly the induction-head circuit of Olsson et al. (2022),
restated as a loss.

Chance accuracy is ``1/16``.
"""

from __future__ import annotations

import torch

from .base import Batch, Task, token_accuracy

V_DATA = 16
EOS = 16
BOS = 17
VOCAB = 18


class Induction(Task):
    name = "induction"
    vocab_size = VOCAB
    primary_metric = "accuracy"
    chance = 1.0 / V_DATA
    eval_lengths = (24, 48, 96)

    def __init__(self, period: int = 48) -> None:
        self.period = period
        self.eval_lengths = (period // 2, period, 2 * period)

    @property
    def seq_len(self) -> int:  # type: ignore[override]
        return 2 * self.period + 2

    def train_eval_length(self) -> int:
        return self.period

    length_units = "symbols"

    def batch(self, gen: torch.Generator, batch: int, length: int | None = None) -> Batch:
        P = length or self.period  # ``length`` is the period, not the token length
        s = torch.randint(0, V_DATA, (batch, P), generator=gen)
        ids = torch.empty(batch, 2 * P + 2, dtype=torch.long)
        ids[:, 0] = BOS
        ids[:, 1 : 1 + P] = s
        ids[:, 1 + P : 1 + 2 * P] = s
        ids[:, -1] = EOS

        labels = torch.full_like(ids, -100)
        # position of second-block token j is 1+P+j; its successor is s[j+1],
        # or EOS for the final token.
        labels[:, 1 + P : 2 * P] = s[:, 1:]
        labels[:, 2 * P] = EOS
        return Batch(ids, labels)

    def spec(self):
        d = super().spec()
        d["kwargs"] = {"period": self.period}
        return d

    def score(self, logits, labels):
        correct, total = token_accuracy(logits, labels)
        return {"accuracy": (correct.item(), total.item())}
