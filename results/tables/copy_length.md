# Where does copying break? (fixed 4800 optimiser steps)

Both architectures retrained from scratch at each copy length with the same number of gradient updates, and evaluated at that length. The `L64` row is an independent replication of the main-grid copy point.

| copy length | tokens seen | Transformer | Gated recurrence | gap |
|---|---|---|---|---|
| 4 | 1.5M | 1.000 ± 0.000 | 1.000 ± 0.000 | +0.000 |
| 16 | 5.2M | 1.000 ± 0.000 | 0.998 ± 0.001 | -0.002 |
| 64 | 20.0M | 1.000 ± 0.000 | 0.837 ± 0.018 | -0.163 |
| 128 | 39.6M | **not run** | 0.103 ± 0.010 | — |
