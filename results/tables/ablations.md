# Ablations (mean ± sd over seeds, at training length)

All rows have the same parameter count as their Transformer baseline within 0.2%, except `recurrence_flopmatch`, which matches FLOPs/token instead (and therefore has more parameters).

## mqar (accuracy, L=64)

| Model | Params | FLOPs/token | Result | Δ vs Transformer |
|---|---|---|---|---|
| Transformer (ALiBi) | 792,192 | 1,708,032 | 1.000 ± 0.000 (n=3) | — |
| Gated recurrence | 793,472 | 1,576,960 | 0.960 ± 0.001 (n=3) | -0.040 |
| Hybrid (attn at layer 0) | 793,152 | 1,609,728 | 0.859 ± 0.008 (n=3) | -0.141 |
| Hybrid (attn at last layer) | 793,152 | 1,609,728 | 1.000 ± 0.000 (n=3) | +0.000 |
| Recurrence (state 32) | 793,088 | 1,773,568 | 0.356 ± 0.000 (n=3) | -0.644 |

## mqar_hard (accuracy, L=128)

| Model | Params | FLOPs/token | Result | Δ vs Transformer |
|---|---|---|---|---|
| Transformer (ALiBi) | 794,240 | 1,843,200 | 0.241 ± 0.045 (n=3) | — |
| Gated recurrence | 795,520 | 1,581,056 | 0.215 ± 0.000 (n=3) | -0.026 |

## copy (token_accuracy, L=64)

| Model | Params | FLOPs/token | Result | Δ vs Transformer |
|---|---|---|---|---|
| Transformer (ALiBi) | 792,448 | 1,843,712 | 1.000 ± 0.000 (n=3) | — |
| Gated recurrence | 793,728 | 1,577,472 | 0.834 ± 0.013 (n=3) | -0.166 |
| Hybrid (attn at layer 0) | 793,408 | 1,644,032 | 0.785 ± 0.023 (n=3) | -0.215 |
| Hybrid (attn at last layer) | 793,408 | 1,644,032 | 1.000 ± 0.000 (n=3) | +0.000 |
| Transformer (abs. pos) | 792,448 | 1,843,712 | 1.000 ± 0.000 (n=3) | +0.000 |
| Recurrence (FLOP-matched) | 925,312 | 1,839,616 | 0.827 ± 0.073 (n=3) | -0.173 |
| Recurrence (state 32) | 793,344 | 1,774,080 | 0.181 ± 0.050 (n=3) | -0.819 |
| Recurrence (RG-LRU norm-preserving) | 793,728 | 1,577,472 | 0.073 ± 0.017 (n=3) | -0.927 |

## induction (accuracy, L=64)

| Model | Params | FLOPs/token | Result | Δ vs Transformer |
|---|---|---|---|---|
| Transformer (ALiBi) | 792,448 | 1,843,712 | 0.999 ± 0.000 (n=3) | — |
| Gated recurrence | 793,728 | 1,577,472 | 0.498 ± 0.068 (n=3) | -0.502 |

## charlm (bpc, L=256)

| Model | Params | FLOPs/token | Result | Δ vs Transformer |
|---|---|---|---|---|
| Transformer (ALiBi) | 798,464 | 2,113,792 | 2.338 ± 0.010 (n=3) | — |
| Gated recurrence | 799,744 | 1,589,504 | 2.330 ± 0.017 (n=3) | -0.008 |

