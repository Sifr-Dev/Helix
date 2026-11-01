# Pre-registered predictions: automatic check

Computed by `helix.analysis` from the raw runs; thresholds are the ones fixed in `docs/PREREGISTRATION.md` before the grid was run.

| ID | Prediction | Measured | Verdict |
|---|---|---|---|
| H1a | MQAR(l=64) recurrence within 10 pp of Transformer | gap -4.0 pp (T=1.000, R=0.960) | supported |
| H1b | copy(l=64) recurrence >= 20 pp below Transformer (accuracy) | gap -16.6 pp (T=1.000, R=0.834) | falsified |
| H1c | copy accuracy falls with length; gap grows (64-512) | rec ['0.834', '0.096', '0.065', '0.062']; gap 1× -16.6 pp → 8× -81.9 pp | supported |
| H1d | state >=100x smaller, decode >=1.5x faster @2048 | benchmark not run; state ratio from accounting + unit test is 4096x, throughput untested | **partially tested** |
