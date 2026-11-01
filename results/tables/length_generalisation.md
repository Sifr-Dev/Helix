# Length generalisation (mean ± sd over seeds)

Evaluated at multiples of the training length. The `×` column is the ratio of the evaluation length to the length the model was trained on.

## copy (token_accuracy)

| eval length | ×train | Transformer (ALiBi) | Gated recurrence | Hybrid (attn at layer 0) | Hybrid (attn at last layer) | Transformer (abs. pos) | Recurrence (FLOP-matched) | Recurrence (state 32) | Recurrence (RG-LRU norm-preserving) |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 1.0 | 1.000 ± 0.000 (n=3) | 0.834 ± 0.013 (n=3) | 0.785 ± 0.023 (n=3) | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.827 ± 0.073 (n=3) | 0.181 ± 0.050 (n=3) | 0.073 ± 0.017 (n=3) |
| 128 | 2.0 | 1.000 ± 0.000 (n=3) | 0.096 ± 0.024 (n=3) | 0.103 ± 0.013 (n=3) | 0.904 ± 0.110 (n=3) | 0.076 ± 0.003 (n=3) | 0.115 ± 0.018 (n=3) | 0.084 ± 0.012 (n=3) | 0.063 ± 0.000 (n=3) |
| 256 | 4.0 | 0.999 ± 0.002 (n=3) | 0.065 ± 0.005 (n=3) | 0.065 ± 0.005 (n=3) | 0.591 ± 0.161 (n=3) | 0.070 ± 0.002 (n=3) | 0.073 ± 0.004 (n=3) | 0.064 ± 0.003 (n=3) | 0.062 ± 0.001 (n=3) |
| 512 | 8.0 | 0.881 ± 0.103 (n=3) | 0.062 ± 0.000 (n=3) | 0.061 ± 0.001 (n=3) | 0.308 ± 0.090 (n=3) | 0.066 ± 0.001 (n=3) | 0.066 ± 0.002 (n=3) | 0.063 ± 0.001 (n=3) | 0.062 ± 0.000 (n=3) |

## mqar (accuracy)

| eval length | ×train | Transformer (ALiBi) | Gated recurrence | Hybrid (attn at layer 0) | Hybrid (attn at last layer) | Recurrence (state 32) |
|---|---|---|---|---|---|---|
| 64 | 1.0 | 1.000 ± 0.000 (n=3) | 0.960 ± 0.001 (n=3) | 0.859 ± 0.008 (n=3) | 1.000 ± 0.000 (n=3) | 0.356 ± 0.000 (n=3) |
| 128 | 2.0 | 1.000 ± 0.000 (n=3) | 0.944 ± 0.004 (n=3) | 0.823 ± 0.009 (n=3) | 1.000 ± 0.000 (n=3) | 0.334 ± 0.000 (n=3) |
| 192 | 3.0 | 1.000 ± 0.000 (n=3) | 0.937 ± 0.006 (n=3) | 0.814 ± 0.006 (n=3) | 1.000 ± 0.000 (n=3) | 0.324 ± 0.001 (n=3) |

## induction (accuracy)

| eval length | ×train | Transformer (ALiBi) | Gated recurrence |
|---|---|---|---|
| 32 | 0.5 | 0.264 ± 0.100 (n=3) | 0.078 ± 0.016 (n=3) |
| 64 | 1.0 | 0.999 ± 0.000 (n=3) | 0.498 ± 0.068 (n=3) |
| 128 | 2.0 | 0.119 ± 0.037 (n=3) | 0.021 ± 0.008 (n=3) |

