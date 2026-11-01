# Stale results: copy / induction final evaluation

These 12 result files were produced *before* the length-semantics fix in
`54c750f`. Their **training** is valid (and reproducible), but their final
evaluation used `(L-2)/2` symbols for an eval length `L`, i.e. it scored a
different task than the one trained.

They are kept as evidence of the bug, not as results. The regenerated runs are
in `results/raw/`. Note that the in-training `eval_curve` inside these files
*is* correct, because it evaluated at the task's training length, which is what
made the discrepancy visible.
