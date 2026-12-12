<p align="center"><img src="assets/brand/product.svg" alt="Helix" width="64" height="64"></p>

# Helix

A small, self-contained study of **non-transformer sequence mixers**: does a
gated linear recurrence do the same job as attention at the same parameter
count and token budget?

The answer this repository produces is deliberately narrow: at ~0.8M parameters
and 20-30M training tokens, a gated diagonal recurrence matches a
parameter-matched Transformer on *associative recall* (0.960 vs 1.000) and on
character-level language modelling (2.330 vs 2.338 bits/char), but it copies
only *approximately* (0.834 of tokens, 0.000 exact match against 1.000) and
induces far less reliably (0.498 vs 0.999).

The interesting part is where the difference goes away: a *single* attention
layer at the **top** of an otherwise recurrent stack copies perfectly
(1.000 exact) with one quarter of the Transformer's KV cache, while the same
layer at the **bottom** is worse than no attention at all. What a fixed-state
recurrence lacks is not memory but a content-addressable read where the output
is formed.

Everything is measured, nothing is asserted: see `REPORT.md` for the paper,
`docs/SURVEY.md` for the literature review that motivates the single hypothesis,
and `docs/PREREGISTRATION.md` for the predictions that were committed *before*
the grid ran.

## Quick start

```bash
make install          # uv venv + torch (CPU wheels are enough to run everything)
make test             # 48 tests: shapes, causality, decode equivalence, tasks, analysis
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

| Task | Transformer | Gated recurrence | 1 attention layer on top |
|---|---|---|---|
| MQAR (8 keys, 64 tokens), accuracy | 1.000 | 0.960 | — |
| Copy (64 tokens), accuracy | 1.000 | 0.834 | **1.000** |
| Copy (64 tokens), exact match | 0.998 | 0.000 | **1.000** |
| Induction (period 64), accuracy | 0.999 | 0.498 | — |
| CharLM, bits/char | 2.338 | 2.330 | — |
| Inference state at 2048 tokens | 8 MiB | 2 KiB | 2 MiB |

The table above mirrors `results/tables/main.md`, which is generated from
`results/raw/*.json` by `helix/analysis.py`. `make verify` fails if the committed
`REPORT.md` has drifted from the raw runs.

## Status

Produced in one session and stopped early by a resource instruction. Everything
in the tables above is three seeds per cell. Missing and clearly marked in
`REPORT.md` §10: three Transformer runs in the copy-length sweep at 128 tokens
(CUDA OOM, not re-run) and the standalone inference benchmark, so the decode
throughput half of the cost claim is untested while the state-size half is
covered by accounting plus a unit test.

## What this is not

Not a claim that non-transformers are better or worse in general, not a scaling
study, not a benchmark on natural-language tasks beyond a 1 MB corpus, and not
a kernel-optimised implementation. `REPORT.md` §Limitations is specific about
what the numbers can and cannot support.

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="assets/brand/lockup-horizontal-light.svg"><img src="assets/brand/lockup-horizontal-dark.svg" alt="Sifr" width="240"></picture><br><sub>Part of <a href="https://sifr.is-a.dev">Sifr / صفر</a> · <a href="assets/brand/README.md">Brand assets</a></sub></p>
