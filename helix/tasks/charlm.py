"""Character-level language modelling on a tiny public-domain corpus.

Corpus: Tiny Shakespeare (Karpathy's ``char-rnn`` copy, public domain,
sha256 of the vendored file is recorded in ``data/sha256.txt``).  It is 1.1 MB,
i.e. small enough to vendor and to train on in minutes on a CPU.

The metric is bits per character (bpc) = cross-entropy in nats / ln 2.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .base import Batch, Task

DATA = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"


def load_corpus(path: Path | None = None) -> tuple[torch.Tensor, list[str]]:
    path = path or DATA
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return ids, chars


class CharLM(Task):
    name = "charlm"
    primary_metric = "bpc"
    higher_is_better = False
    chance = 8.0  # bpc of a uniform distribution over 256 byte values

    def __init__(self, seq_len: int = 128, val_frac: float = 0.05) -> None:
        self.seq_len = seq_len
        ids, chars = load_corpus()
        self.vocab_size = len(chars)
        n_val = int(len(ids) * val_frac)
        self.train_ids = ids[:-n_val]
        self.val_ids = ids[-n_val:]
        self.chars = chars
        self.eval_lengths = (seq_len, 2 * seq_len)

    def _split(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.train_ids, self.val_ids

    def batch(
        self, gen: torch.Generator, batch: int, seq_len: int | None = None, split: str = "train"
    ) -> Batch:
        T = seq_len or self.seq_len
        src = self.train_ids if split == "train" else self.val_ids
        starts = torch.randint(0, len(src) - T - 1, (batch,), generator=gen)
        idx = starts[:, None] + torch.arange(T + 1)[None, :]
        chunk = src[idx]
        return Batch(chunk[:, :-1], chunk[:, 1:])

    def batch_eval(self, gen, batch, seq_len=None) -> Batch:
        return self.batch(gen, batch, seq_len, split="val")

    def finalize(self, metrics):
        import math

        return {"bpc": metrics["bpc"] / math.log(2)}

    def score(self, logits, labels):
        import torch.nn.functional as F

        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        n = labels.ne(-100).sum().float()
        return {"bpc": (loss.item(), n.item())}


def corpus_sha256(path: Path | None = None) -> str:
    path = path or DATA
    return hashlib.sha256(path.read_bytes()).hexdigest()
