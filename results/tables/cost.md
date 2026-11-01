# Cost accounting

`Params` excludes positional tables. `State` is the per-sequence inference state (KV cache or recurrent hidden state) in KiB, computed by `helix/accounting.state_bytes_per_sequence` and validated against the real tensors held after decoding by `tests/test_shapes.py::test_measured_state_matches_formula`. The standalone decode-latency benchmark was **not run** on this machine, so no tokens/s or peak-RSS inference numbers appear below; only training throughput, which was measured by the runs themselves. `Train PFLOPs` totals the 3 runs of that cell (measured tokens x analytic training FLOPs/token). `Train tok/s` is the measured throughput of the actual runs.

## Model cost (from the trained runs)

| Model | Params | FLOPs/tok @128 | FLOPs/tok @2048 | Train PFLOPs | State @128 | State @2048 | Train tok/s | Device |
|---|---|---|---|---|---|---|---|---|
| Transformer (ALiBi) (mqar) | 792,192 | 1,708,032 | 5,771,264 | 0.10 | 256.0 KiB | 8192.0 KiB | 90,426 | cuda |
| Gated recurrence (mqar) | 793,472 | 1,576,960 | 1,576,960 | 0.09 | 2.0 KiB | 2.0 KiB | 38,486 | cuda |
| Transformer (ALiBi) (mqar_hard) | 794,240 | 1,843,200 | 5,775,360 | 0.11 | 512.0 KiB | 8192.0 KiB | 132,161 | cuda |
| Gated recurrence (mqar_hard) | 795,520 | 1,581,056 | 1,581,056 | 0.09 | 2.0 KiB | 2.0 KiB | 55,597 | cuda |
| Transformer (ALiBi) (copy) | 792,448 | 1,843,712 | 5,771,776 | 0.11 | 520.0 KiB | 8192.0 KiB | 271,708 | cuda |
| Gated recurrence (copy) | 793,728 | 1,577,472 | 1,577,472 | 0.09 | 2.0 KiB | 2.0 KiB | 56,952 | cuda |
| Transformer (ALiBi) (induction) | 792,448 | 1,843,712 | 5,771,776 | 0.11 | 520.0 KiB | 8192.0 KiB | 106,593 | cuda |
| Gated recurrence (induction) | 793,728 | 1,577,472 | 1,577,472 | 0.09 | 2.0 KiB | 2.0 KiB | 65,123 | cuda |
| Transformer (ALiBi) (charlm) | 798,464 | 2,113,792 | 5,783,808 | 0.19 | 1024.0 KiB | 8192.0 KiB | 82,241 | cuda |
| Gated recurrence (charlm) | 799,744 | 1,589,504 | 1,589,504 | 0.14 | 2.0 KiB | 2.0 KiB | 71,223 | cuda |
