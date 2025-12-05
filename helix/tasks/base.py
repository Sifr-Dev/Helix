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

    def batch(self, gen: torch.Generator, batch: int, seq_len: int | None = None) -> Batch:
        raise NotImplementedError

    def batch_eval(
        self, gen: torch.Generator, batch: int, seq_len: int | None = None
    ) -> Batch:
        """Evaluation batch; tasks with a held-out split override this."""
        return self.batch(gen, batch, seq_len)

    def finalize(self, metrics: dict[str, float]) -> dict[str, float]:
        """Hook for unit conversions (e.g. nats -> bits)."""
        return metrics

    def score(self, logits: torch.Tensor, labels: torch.Tensor) -> dict[str, tuple[float, float]]:
        """Return ``{metric: (numerator, denominator)}`` for one batch."""
        raise NotImplementedError

    def spec(self) -> dict:
        return {
            "name": self.name,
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
