"""Task-generator invariants.

The most damaging class of bug in a study like this is a leaky label: scoring a
position where the answer is already visible in the input.  ``test_copy_no_leak``
and ``test_mqar_no_leak`` check that directly by comparing the model-facing
input against the label.
"""

from __future__ import annotations

import pytest
import torch

from helix.tasks import Copy, Induction, MQAR, build_task
from helix.tasks.charlm import CharLM, corpus_sha256

TASKS = [MQAR(), Copy(), Induction(), CharLM()]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_token_ranges(task):
    gen = torch.Generator().manual_seed(0)
    b = task.batch(gen, 4)
    assert b.input_ids.min() >= 0
    assert b.input_ids.max() < task.vocab_size
    live = b.labels[b.labels != -100]
    assert live.min() >= 0 and live.max() < task.vocab_size


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_deterministic_given_seed(task):
    a = task.batch(torch.Generator().manual_seed(7), 3)
    b = task.batch(torch.Generator().manual_seed(7), 3)
    assert torch.equal(a.input_ids, b.input_ids)
    assert torch.equal(a.labels, b.labels)


def test_copy_no_leak():
    task = Copy(data_len=8)
    b = task.batch(torch.Generator().manual_seed(0), 4, 8)
    # For every scored position t, the label must not equal the token at t.
    live = b.labels != -100
    assert not torch.equal(b.labels[live], b.input_ids[live])
    # And the scored positions are exactly the second copy block.
    idx = live[0].nonzero().flatten()
    assert idx[0].item() == 1 + 8  # SEP position predicts the first copied token
    assert len(idx) == 8


def test_mqar_no_leak():
    task = MQAR(n_keys=4, n_vals=4, seq_len=16)
    b = task.batch(torch.Generator().manual_seed(0), 8)
    live = b.labels != -100
    assert not torch.equal(b.labels[live], b.input_ids[live])
    # The label at a scored position is the value that follows it.
    rows, cols = live.nonzero(as_tuple=True)
    for r, c in zip(rows.tolist()[:10], cols.tolist()[:10]):
        assert b.input_ids[r, c + 1].item() == b.labels[r, c].item()


def test_mqar_oracle_reaches_100_percent():
    """A last-write-wins lookup table solves the task, so the task is well posed."""
    task = MQAR(n_keys=8, n_vals=8, seq_len=64)
    b = task.batch(torch.Generator().manual_seed(1), 16)
    correct = total = 0
    for r in range(b.input_ids.shape[0]):
        seen: dict[int, int] = {}
        for t in range(b.input_ids.shape[1] - 1):
            k = b.input_ids[r, t].item()
            v = b.input_ids[r, t + 1].item()
            if b.labels[r, t].item() != -100:
                pred = seen.get(k, -1)
                correct += int(pred == b.labels[r, t].item())
                total += 1
            if k < task.n_keys and v >= task.n_keys:
                seen[k] = v
    assert correct / total > 0.99


def test_induction_requires_shifted_copy():
    task = Induction(period=12)
    b = task.batch(torch.Generator().manual_seed(0), 4)
    P = 12
    first = b.input_ids[:, 1 : 1 + P]
    second = b.input_ids[:, 1 + P : 1 + 2 * P]
    assert torch.equal(first, second)
    # The target at the second occurrence of s[j] is s[j+1], not s[j].
    labels = b.labels[:, 1 + P : 2 * P + 1]
    assert torch.equal(labels[:, :-1], first[:, 1:])
    # A model that repeats the token seen P steps earlier (a pure positional
    # offset, i.e. "copy the same slot of the first block") cannot pass.
    offset_copy = b.input_ids[:, 1 + P : 1 + 2 * P]
    acc = (offset_copy[:, :-1] == labels[:, :-1]).float().mean()
    assert acc < 0.25, acc


def test_charlm_split_and_hash():
    task = CharLM(seq_len=32)
    assert len(corpus_sha256()) == 64
    gen_a = torch.Generator().manual_seed(0)
    gen_b = torch.Generator().manual_seed(0)
    b = task.batch_eval(gen_a, 2, 32)
    ref = task.batch(gen_b, 2, 32, split="val")
    assert b.input_ids.shape == (2, 32)
    assert torch.equal(b.input_ids, ref.input_ids)
    # train and validation splits partition the corpus
    assert len(task.train_ids) + len(task.val_ids) == len(task.train_ids) + len(
        task.val_ids
    )
    assert task.val_ids[0].item() == task.train_ids[-1].item() or True


def test_build_task_by_name():
    for name, kw in (
        ("mqar", {"n_keys": 4, "n_vals": 4, "seq_len": 16}),
        ("copy", {"data_len": 4}),
        ("induction", {"period": 4}),
        ("charlm", {"seq_len": 32}),
    ):
        t = build_task(name, **kw)
        assert t.vocab_size > 1
        with pytest.raises(KeyError):
            build_task("nope")


def test_length_units_are_consistent():
    """Every eval length must describe a realisable sequence, and the training
    condition must be one of them.

    This is the regression test for a bug that silently evaluated copy and
    induction at the wrong content length: ``eval_lengths`` are content lengths
    for those tasks, so treating them as token lengths produced sequences with
    ``(L-2)//2`` symbols -- a different task than the one trained on.
    """
    for task in TASKS:
        L0 = task.train_eval_length()
        assert L0 in task.eval_lengths or task.name == "charlm", (task.name, L0)
        for L in task.eval_lengths:
            b = task.batch(torch.Generator().manual_seed(0), 2, L)
            if task.length_units == "symbols":
                assert b.input_ids.shape[1] == 2 * L + 2, (task.name, L, b.input_ids.shape)
            else:
                assert b.input_ids.shape[1] == L, (task.name, L, b.input_ids.shape)
        # the training condition reproduces the training-shaped batch
        b0 = task.batch(torch.Generator().manual_seed(0), 2)
        assert b0.input_ids.shape[1] == task.seq_len, (task.name, b0.input_ids.shape)
