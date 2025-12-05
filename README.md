# Helix

A small, self-contained study of **non-transformer sequence mixers**: does a
gated linear recurrence do the same job as attention at the same parameter
count and token budget?

The answer this repository produces is deliberately narrow: at ~0.8M parameters
and ~20M training tokens, a gated diagonal recurrence matches a
parameter-matched Transformer on *associative recall* and comes close on
character-level language modelling, but it **cannot copy a string** — and the
gap does not close with more training. Its inference state, however, is
constant in context: 2 KiB where the Transformer needs megabytes.

Everything is measured, nothing is asserted: see `REPORT.md` for the paper,
`docs/SURVEY.md` for the literature review that motivates the single hypothesis,
and `docs/PREREGISTRATION.md` for the predictions that were committed *before*
the grid ran.

## Quick start

```bash
make install          # uv venv + torch (CPU wheels are enough to run everything)
make test             # 35 tests: shapes, causality, decode equivalence, tasks
make smoke            # 8 tiny runs end to end, writes tables and figures
make reproduce        # the full grid (~1-2 h on one GPU), then the paper tables
```

`make reproduce-cpu` runs the identical grid forced onto CPU. It is the same
code path — no CUDA is required to run or check anything in this repository —
but the step budget that takes minutes on a GPU takes hours on a CPU.

## Layout

```
helix/
  config.py          architecture + optimisation configs (all numbers live here)
  models/
    blocks.py        RMSNorm, MLP, causal attention (ALiBi/abs pos, KV cache),
                     gated diagonal recurrence (chunked parallel scan + step)
    lm.py            embedding -> N blocks -> tied head; full-sequence and
                     incremental (prefill/step) inference paths
    factory.py       parameter matching between architectures
  tasks/             MQAR, copying, induction, character LM (all synthetic except
                     the 1.1 MB public-domain corpus)
  accounting.py      analytic FLOPs and inference-state size
  train.py           one run == one spec JSON == one result JSON
  bench_inference.py measured state size / decode latency / peak RSS
  analysis.py        tables and figures from the raw runs (no manual numbers)
  grid.py            the experiment grid and its token budgets
scripts/run_suite.py process pool over the grid
docs/                survey, pre-registration
results/             specs/, raw/, tables/, figures/, logs/  (all committed)
tests/               shapes, causality, decode equivalence, task invariants, smoke
```

## Headline results

See `REPORT.md`. The one-line version, with `±` being sample sd over 3 seeds:

| Task | Transformer | Gated recurrence |
|---|---|---|
| MQAR (16 keys, 128 tokens) | see `results/tables/main.md` | see `results/tables/main.md` |
| Copy (64 tokens) | | |
| Induction (64 tokens) | | |
| Character LM (bits/char) | | |

The numbers are not written here by hand on purpose: `results/tables/main.md` is
generated from `results/raw/*.json` by `helix/analysis.py`, so it cannot drift.

## What this is not

Not a claim that non-transformers are better or worse in general, not a scaling
study, not a benchmark on natural-language tasks beyond a 1 MB corpus, and not
a kernel-optimised implementation. `REPORT.md` §Limitations is specific about
what the numbers can and cannot support.
