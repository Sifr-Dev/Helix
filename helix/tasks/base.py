"""Task interface.

A task produces batches and turns model logits into *additive* metric
numerators/denominators so that evaluation never depends on batch ordering.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Batch:
    input_ids: torch.Tensor  # (B, T) long
    labels: torch.Tensor  # (B, T) long, -100 where ignored


class Task:
    name: str = "base"
    vocab_size: int = 2
    seq_len: int = 128
    eval_lengths: tuple[int, ...] = ()
    primary_metric: str = "accuracy"
    chance: float = 0.0
    """Expected value of the primary metric under a uniform predictor."""
    higher_is_better: bool = True

    #: What ``length`` counts in :meth:`batch`.  ``"tokens"`` for tasks whose
    #: natural length is the model-visible sequence length; ``"symbols"`` for
    #: tasks parameterised by how much *content* must be memorised (copy,
    #: induction), where the token length is derived.  Getting this wrong makes
    #: an evaluation silently test a different task, so it is asserted in
    #: ``tests/test_tasks.py``.
    length_units: str = "tokens"

    def batch(self, gen: torch.Generator, batch: int, length: int | None = None) -> Batch:
        """Generate a batch; ``length=None`` means the training condition."""
        raise NotImplementedError

    def batch_eval(
        self, gen: torch.Generator, batch: int, length: int | None = None
    ) -> Batch:
        """Evaluation batch; tasks with a held-out split override this."""
        return self.batch(gen, batch, length)

    def finalize(self, metrics: dict[str, float]) -> dict[str, float]:
        """Hook for unit conversions (e.g. nats -> bits)."""
        return metrics

    def score(self, logits: torch.Tensor, labels: torch.Tensor) -> dict[str, tuple[float, float]]:
        """Return ``{metric: (numerator, denominator)}`` for one batch."""
        raise NotImplementedError

    def train_eval_length(self) -> int:
        """Key in ``eval_lengths`` that corresponds to the training condition.

        For most tasks this is the sequence length; tasks that are parameterised
        by a *content* length (copy, induction) report that instead, because
        ``seq_len`` includes the delimiters.
        """
        return self.seq_len

    def spec(self) -> dict:
        return {
            "name": self.name,
            "train_eval_length": self.train_eval_length(),
            "vocab_size": self.vocab_size,
            "seq_len": self.seq_len,
            "eval_lengths": list(self.eval_lengths) or [self.seq_len],
            "primary_metric": self.primary_metric,
            "chance": self.chance,
            "higher_is_better": self.higher_is_better,
        }


def token_accuracy(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token correctness and the ignore mask."""
    pred = logits.argmax(-1)
    mask = labels.ne(-100)
    correct = (pred.eq(labels) & mask).sum()
    return correct.float(), mask.sum().float()
