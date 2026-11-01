# Main results (training length, mean ± sd over seeds)

Primary metric per task: `mqar`/`copy`/`induction` = token/query accuracy, `charlm` = bits per character (lower is better).

| Task | Metric | Transformer (ALiBi) | Gated recurrence | Gap |
|---|---|---|---|---|
| mqar (L=64) | accuracy | 1.000 ± 0.000 (n=3) | 0.960 ± 0.001 (n=3) | -0.040 |
| mqar_hard (L=128) | accuracy | 0.241 ± 0.045 (n=3) | 0.215 ± 0.000 (n=3) | -0.026 |
| copy (L=64) | token_accuracy | 1.000 ± 0.000 (n=3) | 0.834 ± 0.013 (n=3) | -0.166 |
| copy (L=64) | exact_match | 0.998 ± 0.002 (n=3) | 0.000 ± 0.000 (n=3) | -0.998 |
| induction (L=64) | accuracy | 0.999 ± 0.000 (n=3) | 0.498 ± 0.068 (n=3) | -0.502 |
| charlm (L=256) | bpc | 2.338 ± 0.010 (n=3) | 2.330 ± 0.017 (n=3) | +0.008 bpc (rec is better) |
