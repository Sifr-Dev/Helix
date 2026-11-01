# Exact commands

Every run below was executed as:

```
HELIX_THREADS={threads} uv run python -m helix.train \
    --spec results/specs/<run_id>.json --out results/raw/<run_id>.json
```

The environment recorded in each result JSON is the authority; these lines are generated from the run specs.

| run_id | task | variant | seed | steps | batch | seq_len | threads | wall (s) |
|---|---|---|---|---|---|---|---|---|
| charlm__recurrence__s0 | charlm | recurrence | 0 | 3600 | 32 | 256 | 2 | 486 |
| charlm__recurrence__s1 | charlm | recurrence | 1 | 3600 | 32 | 256 | 2 | 478 |
| charlm__recurrence__s2 | charlm | recurrence | 2 | 3600 | 32 | 256 | 2 | 323 |
| charlm__transformer__s0 | charlm | transformer | 0 | 3600 | 32 | 256 | 2 | 291 |
| charlm__transformer__s1 | charlm | transformer | 1 | 3600 | 32 | 256 | 2 | 407 |
| charlm__transformer__s2 | charlm | transformer | 2 | 3600 | 32 | 256 | 2 | 405 |
| copy__hybrid__s0 | copy | hybrid | 0 | 4800 | 32 | 130 | 2 | 192 |
| copy__hybrid__s1 | copy | hybrid | 1 | 4800 | 32 | 130 | 2 | 295 |
| copy__hybrid__s2 | copy | hybrid | 2 | 4800 | 32 | 130 | 2 | 295 |
| copy__hybrid_top__s0 | copy | hybrid_top | 0 | 4800 | 32 | 130 | 2 | 186 |
| copy__hybrid_top__s1 | copy | hybrid_top | 1 | 4800 | 32 | 130 | 2 | 211 |
| copy__hybrid_top__s2 | copy | hybrid_top | 2 | 4800 | 32 | 130 | 2 | 217 |
| copy__recurrence__s0 | copy | recurrence | 0 | 4800 | 32 | 130 | 2 | 333 |
| copy__recurrence__s0__L128 | copy | recurrence | 0 | 4800 | 32 | 258 | 2 | 377 |
| copy__recurrence__s0__L16 | copy | recurrence | 0 | 4800 | 32 | 34 | 2 | 142 |
| copy__recurrence__s0__L4 | copy | recurrence | 0 | 4800 | 32 | 10 | 2 | 132 |
| copy__recurrence__s0__L64 | copy | recurrence | 0 | 4800 | 32 | 130 | 2 | 218 |
| copy__recurrence__s0__d256l6 | copy | recurrence | 0 | 4800 | 32 | 130 | 2 | 861 |
| copy__recurrence__s0__d64l2 | copy | recurrence | 0 | 4800 | 32 | 130 | 2 | 129 |
| copy__recurrence__s1 | copy | recurrence | 1 | 4800 | 32 | 130 | 2 | 361 |
| copy__recurrence__s1__L128 | copy | recurrence | 1 | 4800 | 32 | 258 | 2 | 379 |
| copy__recurrence__s1__L16 | copy | recurrence | 1 | 4800 | 32 | 34 | 2 | 143 |
| copy__recurrence__s1__L4 | copy | recurrence | 1 | 4800 | 32 | 10 | 2 | 133 |
| copy__recurrence__s1__L64 | copy | recurrence | 1 | 4800 | 32 | 130 | 2 | 216 |
| copy__recurrence__s1__d256l6 | copy | recurrence | 1 | 4800 | 32 | 130 | 2 | 524 |
| copy__recurrence__s1__d64l2 | copy | recurrence | 1 | 4800 | 32 | 130 | 2 | 133 |
| copy__recurrence__s2 | copy | recurrence | 2 | 4800 | 32 | 130 | 2 | 359 |
| copy__recurrence__s2__L128 | copy | recurrence | 2 | 4800 | 32 | 258 | 2 | 375 |
| copy__recurrence__s2__L16 | copy | recurrence | 2 | 4800 | 32 | 34 | 2 | 144 |
| copy__recurrence__s2__L4 | copy | recurrence | 2 | 4800 | 32 | 10 | 2 | 132 |
| copy__recurrence__s2__L64 | copy | recurrence | 2 | 4800 | 32 | 130 | 2 | 218 |
| copy__recurrence__s2__d256l6 | copy | recurrence | 2 | 4800 | 32 | 130 | 2 | 453 |
| copy__recurrence__s2__d64l2 | copy | recurrence | 2 | 4800 | 32 | 130 | 2 | 133 |
| copy__recurrence_flopmatch__s0 | copy | recurrence_flopmatch | 0 | 4800 | 32 | 130 | 2 | 314 |
| copy__recurrence_flopmatch__s1 | copy | recurrence_flopmatch | 1 | 4800 | 32 | 130 | 2 | 301 |
| copy__recurrence_flopmatch__s2 | copy | recurrence_flopmatch | 2 | 4800 | 32 | 130 | 2 | 301 |
| copy__recurrence_rglru__s0 | copy | recurrence_rglru | 0 | 4800 | 32 | 130 | 2 | 284 |
| copy__recurrence_rglru__s1 | copy | recurrence_rglru | 1 | 4800 | 32 | 130 | 2 | 265 |
| copy__recurrence_rglru__s2 | copy | recurrence_rglru | 2 | 4800 | 32 | 130 | 2 | 245 |
| copy__recurrence_s32__s0 | copy | recurrence_s32 | 0 | 4800 | 32 | 130 | 2 | 239 |
| copy__recurrence_s32__s1 | copy | recurrence_s32 | 1 | 4800 | 32 | 130 | 2 | 239 |
| copy__recurrence_s32__s2 | copy | recurrence_s32 | 2 | 4800 | 32 | 130 | 2 | 213 |
| copy__transformer__s0 | copy | transformer | 0 | 4800 | 32 | 130 | 3 | 55 |
| copy__transformer__s0__L16 | copy | transformer | 0 | 4800 | 32 | 34 | 2 | 56 |
| copy__transformer__s0__L4 | copy | transformer | 0 | 4800 | 32 | 10 | 2 | 51 |
| copy__transformer__s0__L64 | copy | transformer | 0 | 4800 | 32 | 130 | 2 | 164 |
| copy__transformer__s0__d256l6 | copy | transformer | 0 | 4800 | 32 | 130 | 2 | 504 |
| copy__transformer__s0__d64l2 | copy | transformer | 0 | 4800 | 32 | 130 | 2 | 86 |
| copy__transformer__s1 | copy | transformer | 1 | 4800 | 32 | 130 | 3 | 56 |
| copy__transformer__s1__L16 | copy | transformer | 1 | 4800 | 32 | 34 | 2 | 56 |
| copy__transformer__s1__L4 | copy | transformer | 1 | 4800 | 32 | 10 | 2 | 51 |
| copy__transformer__s1__L64 | copy | transformer | 1 | 4800 | 32 | 130 | 2 | 169 |
| copy__transformer__s1__d256l6 | copy | transformer | 1 | 4800 | 32 | 130 | 3 | 187 |
| copy__transformer__s1__d64l2 | copy | transformer | 1 | 4800 | 32 | 130 | 2 | 80 |
| copy__transformer__s2 | copy | transformer | 2 | 4800 | 32 | 130 | 2 | 211 |
| copy__transformer__s2__L16 | copy | transformer | 2 | 4800 | 32 | 34 | 2 | 57 |
| copy__transformer__s2__L4 | copy | transformer | 2 | 4800 | 32 | 10 | 2 | 51 |
| copy__transformer__s2__L64 | copy | transformer | 2 | 4800 | 32 | 130 | 2 | 171 |
| copy__transformer__s2__d256l6 | copy | transformer | 2 | 4800 | 32 | 130 | 2 | 483 |
| copy__transformer__s2__d64l2 | copy | transformer | 2 | 4800 | 32 | 130 | 2 | 79 |
| copy__transformer_abs__s0 | copy | transformer_abs | 0 | 4800 | 32 | 130 | 2 | 177 |
| copy__transformer_abs__s1 | copy | transformer_abs | 1 | 4800 | 32 | 130 | 2 | 184 |
| copy__transformer_abs__s2 | copy | transformer_abs | 2 | 4800 | 32 | 130 | 2 | 186 |
| induction__recurrence__s0 | induction | recurrence | 0 | 4800 | 32 | 130 | 2 | 306 |
| induction__recurrence__s1 | induction | recurrence | 1 | 4800 | 32 | 130 | 2 | 307 |
| induction__recurrence__s2 | induction | recurrence | 2 | 4800 | 32 | 130 | 2 | 307 |
| induction__transformer__s0 | induction | transformer | 0 | 4800 | 32 | 130 | 2 | 184 |
| induction__transformer__s1 | induction | transformer | 1 | 4800 | 32 | 130 | 2 | 195 |
| induction__transformer__s2 | induction | transformer | 2 | 4800 | 32 | 130 | 2 | 184 |
| mqar__hybrid__s0 | mqar | hybrid | 0 | 9700 | 32 | 64 | 2 | 459 |
| mqar__hybrid__s1 | mqar | hybrid | 1 | 9700 | 32 | 64 | 2 | 418 |
| mqar__hybrid__s2 | mqar | hybrid | 2 | 9700 | 32 | 64 | 2 | 410 |
| mqar__hybrid_top__s0 | mqar | hybrid_top | 0 | 9700 | 32 | 64 | 2 | 385 |
| mqar__hybrid_top__s1 | mqar | hybrid_top | 1 | 9700 | 32 | 64 | 2 | 386 |
| mqar__hybrid_top__s2 | mqar | hybrid_top | 2 | 9700 | 32 | 64 | 2 | 423 |
| mqar__recurrence__s0 | mqar | recurrence | 0 | 9700 | 32 | 64 | 2 | 520 |
| mqar__recurrence__s1 | mqar | recurrence | 1 | 9700 | 32 | 64 | 2 | 514 |
| mqar__recurrence__s2 | mqar | recurrence | 2 | 9700 | 32 | 64 | 2 | 515 |
| mqar__recurrence_s32__s0 | mqar | recurrence_s32 | 0 | 9700 | 32 | 64 | 2 | 393 |
| mqar__recurrence_s32__s1 | mqar | recurrence_s32 | 1 | 9700 | 32 | 64 | 2 | 388 |
| mqar__recurrence_s32__s2 | mqar | recurrence_s32 | 2 | 9700 | 32 | 64 | 2 | 392 |
| mqar__transformer__s0 | mqar | transformer | 0 | 9700 | 32 | 64 | 2 | 219 |
| mqar__transformer__s1 | mqar | transformer | 1 | 9700 | 32 | 64 | 2 | 219 |
| mqar__transformer__s2 | mqar | transformer | 2 | 9700 | 32 | 64 | 2 | 221 |
| mqar_hard__recurrence__s0 | mqar_hard | recurrence | 0 | 4800 | 32 | 128 | 2 | 318 |
| mqar_hard__recurrence__s1 | mqar_hard | recurrence | 1 | 4800 | 32 | 128 | 2 | 365 |
| mqar_hard__recurrence__s2 | mqar_hard | recurrence | 2 | 4800 | 32 | 128 | 2 | 384 |
| mqar_hard__transformer__s0 | mqar_hard | transformer | 0 | 4800 | 32 | 128 | 2 | 145 |
| mqar_hard__transformer__s1 | mqar_hard | transformer | 1 | 4800 | 32 | 128 | 2 | 145 |
| mqar_hard__transformer__s2 | mqar_hard | transformer | 2 | 4800 | 32 | 128 | 2 | 157 |

Reproduce everything with:

```
make reproduce     # grid + inference benchmark + tables + figures + tests
```
