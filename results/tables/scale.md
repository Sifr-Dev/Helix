# Scale sweep (retrieval tasks, mean ± sd over seeds)

Each point retrains both architectures from scratch at a different `(d_model, n_layers)` with the same token budget as the main grid.

| Task | Model | d64l2 params | d256l6 params |
|---|---|---|---|
| copy | Transformer (ALiBi) | 1.000 ± 0.000 (166,464p) | 1.000 ± 0.000 (3,158,272p) |
| copy | Gated recurrence | 0.176 ± 0.061 (166,784p) | 0.992 ± 0.001 (3,162,112p) |
