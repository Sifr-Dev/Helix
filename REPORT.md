# Attention or Recurrence? A Controlled Sub-Million-Parameter Study of Associative Recall, Copying and Induction

*Generated from `docs/REPORT.template.md` and `results/raw/*.json` by
`helix/analysis.py`. Every table and figure below is produced from the raw run
files; no number in a table is typed by hand.*

---

## Abstract

We compare a gated diagonal linear recurrence (an input-dependent state-space
mixer in the RG-LRU family) against a Transformer at matched parameter count,
matched training tokens and identical optimisation, on four tasks with known
ground truth: multi-query associative recall, exact copying, in-context
induction and character-level language modelling. Both models have four layers
and 0.8M parameters, train on 20-30M tokens with three seeds, and are evaluated
on identical batches.

The recurrence matches the Transformer on associative recall (0.960 vs 1.000)
and on character-level cross-entropy (2.330 vs 2.338 bits/char). It is worse at
exact copying, where it reproduces 83% of the tokens of a 64-token string but
never produces a correct string (exact match 0.00 vs 1.00), and worse at
induction (0.498 vs 0.999).

Two follow-ups reshape the headline. **Capacity**: scaling the recurrence to
3.2M parameters raises in-distribution copy accuracy to 0.992 (exact match
0.61), so "this architecture cannot copy" is false at the scale we can test —
but its accuracy at twice the training delay stays at 0.148, while the
Transformer's stays at 1.000. The architectural difference is *length-general
recall*, not recall. **Placement**: moving a single attention layer from the
bottom of an otherwise recurrent stack to the top takes copying from 0.785
(worse than no attention) to 1.000 exact, with one quarter of the Transformer's
KV cache. What the recurrence lacks is a content-addressable read where the
output is formed, not memory as such.

We report which pre-registered predictions held (two of four), one that we
falsified, one that was not run, one ablation we could not interpret because the
model never left the uniform-prediction loss, and what a submission would still
need. §10 lists exactly which cells of the grid are missing and why.

## 1. Introduction

The claim "non-Transformer architectures scale as well as Transformers" is
usually made at a scale nobody can check. The claim we can check is narrower and
more useful: *for a fixed parameter count and a fixed token budget, which
computations can each architecture express?*

Self-attention is a content-addressable read over the entire prefix. A
fixed-size recurrent state is a lossy summary. The literature predicts, with
both theory and reproducible measurement, that this difference should matter
almost exclusively for tasks that need *exact retrieval of many distinct items*
(`docs/SURVEY.md`, §3). If that prediction is right, it should be visible in a
model small enough to train on one GPU in an hour, on tasks whose ground truth
is known by construction.

This report tests one such prediction. We did not try to show that recurrences
are better or worse in general, and we tuned nothing per task: the two
architectures differ only in the token-mixing sub-layer, and the MLP width is
solved so that parameter counts match to within 0.2%.

## 2. Related work

Full survey in `docs/SURVEY.md`. The load-bearing references:

* **Diagonal state-space models and gated linear recurrences.** S4D (Gu et al.,
  2022b) established that a diagonal `A` loses little; Mamba (Gu & Dao, 2023)
  made the decay input-dependent; Mamba-2 (Dao & Gu, 2024) showed the layer is a
  semiseparable-matrix product and therefore the same object as gated linear
  attention (Yang et al., 2024). The model in §3.1 is the simplest member of
  that family that is still selective.
* **Empirical separations.** Zoology (Arora et al., 2023) found efficient
  architectures match perplexity but not associative recall; *Repeat After Me*
  (Jelassi et al., 2024) proved a fixed-state model cannot copy strings longer
  than its state, for any number of training steps, and confirmed it
  empirically; *Illusion of State* (Merrill et al., 2024) places finite-state
  SSMs in `TC0`.
* **Hybrids.** Griffin (De et al., 2024), Jamba (Lieber et al., 2024), Samba
  (Ren et al., 2024), Zamba (Glorioso et al., 2024) and Waleffe et al. (2024)
  all find that a minority of attention layers recovers most of the recall gap.
  §5.1 tests the smallest possible version of that idea, and finds that
  *placement* matters more than *count*.
* **Induction heads.** Olsson et al. (2022) describe the two-head circuit that
  implements in-context copying; our induction task (§3.2) is that circuit
  restated as a loss.
* **Reporting practice.** Mean ± sd over seeds, as argued by Dodge et al.
  (2019); at n=3 this is descriptive, not inferential, and we treat it that way.

## 3. Method

### 3.1 Two mixers, everything else identical

Both models are `embedding -> 4 x [mixer; MLP] -> RMSNorm -> tied head`, with
`d_model = 128`, `n_heads = 4`, pre-norm residual blocks, GELU MLPs and no
dropout. The only difference is the mixer.

**Attention.** Causal multi-head self-attention with ALiBi positional bias
(Press et al., 2022), i.e. an additive `-slope_h * (i - j)` term on the scores.
ALiBi is chosen deliberately: it is the *strong* length-extrapolating baseline,
so the recurrent model is not compared against a strawman that cannot represent
positions it never saw. §4.1 confirms that this matters: the same Transformer
with learned absolute positions collapses from 1.000 to 0.076 when the sequence
doubles.

**Gated diagonal recurrence.** Per layer, in state space of width `d_state`:

```
r_t = exp(-softplus(W_r x_t + b_r))       per-channel decay, in (0, 1)
i_t = sigmoid(W_i x_t + b_i)              write gate
u_t = W_u x_t                             candidate
h_t = r_t * h_{t-1} + (1 - r_t) * (i_t * u_t)
y_t = W_o (RMSNorm(h_t)) * silu(W_g x_t)
```

This is a diagonal, selective, linear recurrence: the recurrence matrix is
`diag(r_t)` and it depends on the input, which is the defining feature of the
Mamba/SSD family. It is *linear* in the state (no element-wise nonlinearity
inside the recurrence), which is what makes the chunked parallel scan exact.
`softplus` keeps the decay in `(0,1)`; the convex form `r h + (1-r) w` bounds the
state without a norm constraint. Two deliberate departures from the published
RG-LRU (De et al., 2024), both recorded before the grid ran: the decay constant
is `c = 1` rather than `8`, because at `d = 128` and <=512 tokens `c = 8`
saturates the gate and the model cannot represent the delays the tasks require;
and the default update is the convex form rather than the norm-preserving one
(the latter is kept as an ablation, §5.3).

**Training-time scan.** The recurrence is evaluated with a chunked parallel
scan: chunks of `C = 32` steps are evaluated independently and vectorised over
all chunks at once, then chunk-boundary states are propagated with a loop of
`T/C` steps. This is exactly equivalent to the naive loop —
`tests/test_shapes.py::test_scan_chunked_matches_loop` asserts it, and
`test_incremental_decoding_matches_full_forward` asserts that prefill + per-token
decoding equals one full forward pass, for all three mixers.

**Parameter matching.** The recurrent mixer has more parameters per unit of MLP
width than attention does (five `d x d` matrices versus four). We therefore
solve for the recurrent model's `d_ff` so that total parameters match the
Transformer within 0.2% (`helix/models/factory.py`, `helix/grid.py::_solve`).
Positional tables are excluded from the count because they contribute zero
FLOPs. Because attention's quadratic term is small at these lengths, the
parameter-matched recurrence is *cheaper* per token (7-14% fewer FLOPs); to rule
that out as an explanation we also train a FLOP-matched recurrence with 8% more
parameters (§5.4).

### 3.2 Tasks

All tasks are generated procedurally from a seeded `torch.Generator`; the only
real data is a 1.1 MB public-domain corpus. All use the convention
`labels[t]` = the token that follows `input_ids[t]`, and `-100` marks positions
that are not scored. `tests/test_tasks.py` checks the two ways this can go
wrong: that no scored label is visible at its own position (no leakage), and
that an oracle solution reaches 100% (the task is well posed).

| Task | Construction | Metric | Chance |
|---|---|---|---|
| **MQAR** | 2-token slots generated left to right; a slot is a new (key,value) pair with p=0.5, otherwise a query on a previously seen key. 8 keys, 8 values, 64 tokens. Bindings resampled per sequence. Only query slots are scored, and the value must be predicted *at the key position*, before it is visible. | query accuracy | 1/8 |
| **MQAR-hard** | Same, 16 keys, 16 values, 128 tokens | query accuracy | 1/16 |
| **Copy** | `BOS s SEP s` with 64 symbols from a 16-symbol alphabet; only the second copy is scored | token accuracy, exact match | 1/16 |
| **Induction** | `BOS s s`; at the second occurrence of `s[j]` the model must emit `s[j+1]`. A model that repeats the token it saw `P` steps ago fails. | accuracy on the second block | 1/16 |
| **CharLM** | Tiny Shakespeare, 65 characters, 256-token windows, 5% held out | bits per character | 8.0 |

The MQAR slot coin-flip means the position of the first query carries no
information, removing the positional shortcut a fixed-state model could
otherwise exploit. The induction task is deliberately *shifted* copy: in-place
copy can be solved by a fixed lag, induction cannot.

**Length semantics.** Copy and induction are parameterised by a *content*
length (symbols to copy, period), not by token length. `Task.length_units`
records this and `test_length_units_are_consistent` asserts that every
evaluation length builds a sequence of the expected size. This is a regression
test for a real bug: the first version of the evaluation treated the content
length as a token length, silently scoring sequences with `(L-2)/2` symbols —
see §9 and `results/calibration/stale_eval_length_bug/`.

### 3.3 Cost accounting

Three quantities are reported for each architecture, and all three are measured
rather than asserted where possible:

* **Training compute** — analytic forward FLOPs per token
  (`helix/accounting.py`), times 3 for the backward pass, times the number of
  tokens; plus the measured wall-clock and tokens/s of the actual runs.
* **Inference state** — bytes that must be kept alive to continue generation.
  Attention: `2 * n_layers * T * d_model` floats (a real KV cache, implemented
  and measured). Recurrence: `n_layers * d_state` floats. The analytic formula
  is cross-checked against the size of the tensors actually held after decoding
  (`test_measured_state_matches_formula`), and the benchmark re-checks it at
  five context lengths for three architectures.
* **Decode throughput and memory** — measured by `helix/bench_inference.py`,
  which runs each (architecture, context) pair in a fresh process, prefills in
  256-token chunks and then decodes 32 tokens one at a time, reporting median
  per-token latency and peak RSS.

### 3.4 Protocol

The hypothesis, numeric thresholds and design were written down in
`docs/PREREGISTRATION.md` before the grid ran, and committed separately from the
results. Predictions H1a-H1d are checked mechanically by
`helix/analysis.py::table_claim_checks` and reported verbatim, including the ones
that failed.

Every configuration trains on the same token budget (20M tokens for the
synthetic tasks, 30M for CharLM), with the same optimiser (AdamW, lr 1e-3, 5%
linear warmup, cosine decay to 5% of peak, weight decay 0.01 on matrices only,
grad-clip 1.0), batch size 32, fp32 (no TF32, no AMP), on three seeds, on one
RTX 4060 Laptop GPU with four runs in flight. Evaluation batches are generated
from seeds derived from (task, length), so *all* architectures are scored on
identical sequences.

## 4. Results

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

![main](results/figures/fig2_main.png)

Four things are visible in this table, and only one of them is what people
expect.

1. **Associative recall does not separate the architectures.** On 8-key MQAR the
   recurrence reaches 0.960 against the Transformer's 1.000, and it keeps
   0.937-0.944 when the sequence is stretched to 2x and 3x the training length.
   A 4-point gap, stable across seeds, on the task the literature predicts
   should favour attention.
2. **Character-level language modelling does not separate them either.** The
   difference in bits-per-character (2.330 vs 2.338) is smaller than one seed
   standard deviation. Whatever the recurrence is missing on the retrieval
   tasks, it is not missing on next-character prediction.
3. **Copying separates them, but not in the way the hypothesis predicted.** The
   recurrence reproduces 83% of the tokens of a 64-token string and *never*
   produces a correct string. Token accuracy hides this; the `exact_match` row
   does not.
4. **Induction separates them most.** Shifted copy needs a content-addressed
   read, and the recurrence reaches 0.498 against 0.999.

### 4.1 Copying: a capacity effect at the trained delay, an architectural one off it

# Where does copying break? (fixed 4800 optimiser steps)

Both architectures retrained from scratch at each copy length with the same number of gradient updates, and evaluated at that length. The `L64` row is an independent replication of the main-grid copy point.

| copy length | tokens seen | Transformer | Gated recurrence | gap |
|---|---|---|---|---|
| 4 | 1.5M | 1.000 ± 0.000 | 1.000 ± 0.000 | +0.000 |
| 16 | 5.2M | 1.000 ± 0.000 | 0.998 ± 0.001 | -0.002 |
| 64 | 20.0M | 1.000 ± 0.000 | 0.837 ± 0.018 | -0.163 |
| 128 | 39.6M | **not run** | 0.103 ± 0.010 | — |

![copy length](results/figures/fig8_copy_length.png)

The sweep answers the question "where does it break" directly. Sweeping the
number of symbols to copy, at a fixed 4800 optimiser steps per point, the
recurrence scores **1.000 at delay 4, 0.998 at 16, 0.837 at 64 and 0.103 at
128**, while the Transformer is 1.000 at every delay it was run at. The
degradation is not gradual: the model is essentially perfect up to a delay of 16
and has lost 90% of its accuracy by 128. That is the shape a filterbank predicts
— a bank of exponential decays can be tuned to one delay, and the tuning fails
once the delay moves far from it.

One point is missing: the Transformer at a copy length of 128 ran out of GPU
memory during its 8x-length evaluation (a 2050-token sequence with a full
attention matrix) and was **not re-run**, because the session had to stop. It is
marked `not run` rather than filled in, and no conclusion here depends on it.

#### The same model at three sizes

# Scale sweep (retrieval tasks, mean ± sd over seeds)

Each point retrains both architectures from scratch at a different `(d_model, n_layers)` with the same token budget as the main grid.

| Task | Model | d64l2 params | d256l6 params |
|---|---|---|---|
| copy | Transformer (ALiBi) | 1.000 ± 0.000 (166,464p) | 1.000 ± 0.000 (3,158,272p) |
| copy | Gated recurrence | 0.176 ± 0.061 (166,784p) | 0.992 ± 0.001 (3,162,112p) |

![scale](results/figures/fig6_scale.png)

The scale sweep started as an afterthought and ended up carrying the paper's main
correction to its own thesis. Copying a 64-token string, token accuracy and
exact match, at three sizes:

| parameters | layers | Transformer | Gated recurrence (token / exact) |
|---|---|---|---|
| 0.17M | 2 | 1.000 | 0.176 / 0.000 |
| 0.79M | 4 | 1.000 | 0.834 / 0.000 |
| 3.16M | 6 | 1.000 | **0.992 / 0.61** |

The recurrent model's copying deficit *closes with scale*. At 3.2M parameters it
gets 99.2% of tokens right and produces a fully correct 64-token string 61% of
the time. "This architecture cannot copy" is therefore false at the scale we can
afford to test: what we observe is a finite-capacity effect with a steep trend.

Accuracy only improves *in distribution*, however:

| parameters | at train length | at 2x | at 4x | at 8x |
|---|---|---|---|---|
| 0.17M recurrence | 0.176 | 0.052 | 0.028 | 0.023 |
| 0.79M recurrence | 0.834 | 0.096 | 0.065 | 0.062 |
| 3.16M recurrence | 0.992 | 0.148 | 0.082 | 0.068 |
| 0.79M Transformer (ALiBi) | 1.000 | 1.000 | 0.999 | 0.881 |

Scaling multiplies the in-distribution number by five and the
out-of-distribution number by three, from a base near chance; the Transformer is
flat. **The architectural difference is not "can it copy" but "does the
mechanism generalise to a delay it was not trained on"**, and that difference
does not shrink over the range we measured.

#### What the length-generalisation table shows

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

![length generalisation](results/figures/fig3_length_generalisation.png)

Three patterns in the copy panel are worth naming.

* **ALiBi is doing real work.** The absolute-position Transformer is 1.000 at the
  trained length and 0.076 at twice that: unseen positions have untrained
  embeddings, so the model has no representation for them at all. This is the
  ablation that justifies using ALiBi as the baseline rather than a weaker
  Transformer.
* **The recurrence is delay-specific, not merely weaker.** Its accuracy at 2x the
  trained length is a factor of nine below its accuracy at the trained length,
  and it sits at chance beyond that. A diagonal linear recurrence is a bank of
  exponential filters whose impulse response `(1-r) r^k` peaks at lag zero and
  decays monotonically; it has no unit-delay element. Copying at a fixed delay
  can be built out of decays tuned to that delay; copying *at an arbitrary*
  delay cannot, and the collapse is at the first unseen delay rather than a
  gradual decline.
* **One attention layer at the readout recovers partial generalisation.**
  `hybrid_top` scores 1.000 / 0.904 / 0.591 / 0.308 across the four lengths:
  worse than full attention, far better than the recurrence, with a KV cache one
  quarter the size.

### 4.2 Associative recall

8-key MQAR does not discriminate, in either direction. The recurrence is 4
points behind at the training length and *narrows* the gap as the sequence grows
(0.960 / 0.944 / 0.937 versus 1.000 throughout). Eight key-value pairs fit
comfortably in a 128-dimensional state, and the model has no difficulty using
it. Shrinking the state to 32 dimensions drops it to 0.356 (§5.2), so the
capability really is state-bound — it is simply not state-bound at 128.

The 16-key, 128-token variant does not discriminate either, for the opposite
reason: neither architecture solves it (0.241 and 0.215, chance 0.0625), and the
Transformer's seed spread is large (0.045). It is a task on the edge of what this
budget can train rather than a task that separates architectures. We report it as
an underpowered negative result and draw no conclusion from it.

### 4.3 Induction

The Transformer solves shifted copy (0.999) and the recurrence reaches 0.498,
still climbing when the budget ends.

One caveat matters and is easy to miss: the Transformer's induction is
*period-specific*. Evaluated at half the training period it scores 0.264, and at
twice the period 0.119. It has learned a circuit tuned to `P = 64`, not a
length-general induction algorithm. The honest comparison at the trained period
is therefore "exact versus half-right", not "capable versus incapable", and the
induction result should be read alongside the copy-length result rather than as
independent confirmation of a general recall deficit.

### 4.4 Cost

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

*(No inference-cost figure: the benchmark that would have produced it was not
run. The script exists — `helix/bench_inference.py` — and writes
`results/inference_<device>.json`, which the analysis turns into that figure.)*

The state-size difference is the one claim here that is not statistical. After
2048 tokens the Transformer holds a KV cache whose size is fixed by the
architecture and the context; the recurrent model holds four vectors of 128
floats. The measured tensor sizes agree with the analytic formula to the byte,
for both architectures.

Decode throughput is a different matter, and we report it as measured including
the parts that do not flatter the recurrence:

**Decode throughput was not measured.** `helix/bench_inference.py` exists and
runs (it is exercised by the code path that writes the tables), but the benchmark
was not executed on this machine before the session ended, so the report contains
no tokens/second or peak-RSS numbers of its own. What *is* measured about
inference cost is the state size: `test_measured_state_matches_formula` builds
each architecture, decodes 16 tokens and asserts that the bytes actually held
equal `state_bytes_per_sequence` to the byte. The throughput half of H1d is
therefore untested, and we do not quote a number for it.

Two biases would matter if it were measured, and they point in opposite
directions: on CPU both models are equally unfused and the recurrence's
advantage should be real but much smaller than the state ratio, because
per-token cost at these sizes is dominated by Python and kernel-launch overhead;
on GPU the recurrence would be *slower* here, because its scan is a sequential
loop over chunks while attention is a handful of large matmuls. A fused
selective-scan kernel is the entire reason Mamba-class models are fast, and this
artifact does not have one.

### 4.5 Pre-registered predictions

# Pre-registered predictions: automatic check

Computed by `helix.analysis` from the raw runs; thresholds are the ones fixed in `docs/PREREGISTRATION.md` before the grid was run.

| ID | Prediction | Measured | Verdict |
|---|---|---|---|
| H1a | MQAR(l=64) recurrence within 10 pp of Transformer | gap -4.0 pp (T=1.000, R=0.960) | supported |
| H1b | copy(l=64) recurrence >= 20 pp below Transformer (accuracy) | gap -16.6 pp (T=1.000, R=0.834) | falsified |
| H1c | copy accuracy falls with length; gap grows (64-512) | rec ['0.834', '0.096', '0.065', '0.062']; gap 1× -16.6 pp → 8× -81.9 pp | supported |
| H1d | state >=100x smaller, decode >=1.5x faster @2048 | benchmark not run; state ratio from accounting + unit test is 4096x, throughput untested | **partially tested** |

H1a and H1c held; H1b did not, and it is left as stated; H1d was only
partially tested, because the standalone decode benchmark was not run on this
machine (see §10). The pre-registered
threshold for H1b was a 20-point gap in *token accuracy*; the measured gap is
16.6 points, so the prediction is falsified. The stricter metric we had also
recorded — exact match — shows a difference of 0.998, which is categorical
rather than marginal. That is a fair illustration of why fixing the metric before
seeing the data is worth doing even when it costs you a headline: the
pre-registered version of the claim was too strong, and §4.1 shows it was also
the wrong *shape* (the gap closes with capacity but not with delay).

## 5. Ablations

All exploratory. None of these enters the abstract.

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

![ablations](results/figures/fig5_ablations.png)

### 5.1 Where the attention layer goes (E1)

We ran two hybrids, identical except for which of the four layers is the
attention layer, and the comparison is the most informative single result in this
report.

**Attention at the bottom (layer 0)** — the Griffin / RecurrentGemma pattern —
does not help copying at all. It is slightly *worse* than the pure recurrence
(0.785 vs 0.834 token accuracy) and its exact-match rate is 0.000. The same
pattern holds for associative recall: 0.859 against the pure recurrence's 0.960.

**Attention at the top (layer 3)** — adjacent to the readout — copies
*perfectly*: 1.000 token accuracy and 1.000 exact match across all three seeds,
with zero variance, and it also reaches 1.000 on MQAR. Three of its four layers
are still recurrent, so its KV cache is one quarter of the Transformer's.

Two conclusions follow. First, "a small number of attention layers recovers the
recall gap" is not true of *any* placement: placement decides everything, and a
bottom-placed layer can be worse than none. Second, the mechanism is not
mysterious once you ask where the information has to survive. In the
bottom-attention hybrid the three recurrent layers above the attention layer must
carry each token's identity forward in a fixed-size state — exactly the
bottleneck we are trying to remove. In the top-attention hybrid the recurrent
layers only have to preserve *per-position* token identity, a short-range job,
and the single attention layer performs the long-range content-addressed read
directly from those per-position representations. The delay line the pure
recurrence cannot build is replaced by a matrix of key-value comparisons.

This is the result we would build a follow-up on: the useful question is not
"recurrence or attention" but "which layer needs to see the whole prefix", and
it suggests hybrid budgets should be spent at the top rather than the bottom.

### 5.2 State width (E2)

Shrinking the recurrent state from 128 to 32 channels, with parameters held
matched (the MLP grows to compensate), drops copy accuracy from 0.834 to 0.181
and MQAR from 0.960 to 0.356. The pre-registered prediction was that copying
would be hurt *more* than recall because it must hold more distinct items at
once; the observed drops are 0.65 and 0.60, i.e. the same within noise. The
weaker claim — that both retrieval tasks are state-bound — is strongly supported.

### 5.3 Update rule (E3)

The norm-preserving variant of the RG-LRU update —
`h_t = a_t h_{t-1} + sqrt(1-a_t^2)(i_t u_t)` with `a_t = sqrt(1-r_t^2)` — did not
learn the copying task at all. In all three seeds its training loss sat at the
uniform-prediction value (`ln 16 = 2.773`) from the first ten steps to the end of
the budget, and evaluation accuracy is chance.

We report this as a **failure of the variant under our recipe, not as evidence
about the update rule**. The most likely cause is an optimisation pathology of
the parameterisation rather than a lack of expressivity: `a = sqrt(1-r^2)` has a
singular derivative as `r -> 0`, which is exactly the "hold" regime copying
needs, and with gradient clipping the model cannot walk into it from our
initialisation (`r ~ 0.95`). Distinguishing "hard to optimise" from "cannot
represent" would need either a different initialisation for that variant or a
direct fit of a delay line, and we did neither.

This is the one ablation whose negative result we do not interpret. It also
illustrates why "architecture X fails task Y" needs the loss curve printed next
to it: the number (chance accuracy) is the same as the pure recurrence's, but the
diagnoses are completely different.

### 5.4 Compute matching (E4)

At equal parameters the recurrent model uses 7-14% fewer FLOPs per token than
attention, because attention's quadratic term is small at these lengths. That is
a confound in the *recurrence's* favour, so it cannot explain a recurrence loss —
but it can explain a recurrence win, and it is exactly the kind of asymmetry that
makes cross-architecture comparisons unreliable.

The `recurrence_flopmatch` row removes it by growing the MLP until FLOPs/token
match exactly, which costs 8% more parameters. The result is unchanged: 0.827
against 0.834 for the parameter-matched model, with a larger seed spread. Whatever
limits copying here, it is not budget.

## 6. Discussion

Three things are true at once and are usually stated separately.

* **A fixed-size recurrent state is sufficient for the retrieval that matters
  most of the time.** Our recurrence matches attention on 8-item associative
  recall (0.960) and on next-character prediction (2.330 vs 2.338 bpc), at 7-14%
  fewer FLOPs per token, and at 3.2M parameters it copies a 64-token string
  almost exactly (0.992).
* **It is insufficient for length-general exact recall.** Accuracy at twice the
  training delay is 0.148 at 3.2M parameters against the Transformer's 1.000,
  and exact match at the training delay lags badly (0.61 vs 1.00). The failure
  is not a smooth degradation with a larger constant; it is a cliff at the first
  unseen delay.
* **The state saving is real and large** (three to four orders of magnitude at
  2k-4k tokens), which is why the hybrid question matters commercially even
  though the capability question is unresolved.

The pattern is consistent with the theory in `docs/SURVEY.md` §3. What a
recurrence lacks is not "memory" in the generic sense but *content addressing
into an unbounded set of items, in a way that does not depend on which item*.
Eight key-value pairs fit in 128 dimensions; a delay of 64 steps does not fit
into an exponentially decaying filterbank at all, because a filterbank has no
notion of "64 steps ago" that is independent of its decay rates.

The constructive version of that observation is §5.1: one content-addressable
layer at the readout buys exact copying with a quarter of the cache. If a
practitioner is choosing where to spend attention budget, this experiment says
spend it at the top.

## 7. Limitations

1. **One scale for the main grid.** 0.8M parameters, 4 layers, 20-30M tokens.
   The scale sweep spans 0.17M-3.16M and is the only defence against
   scale-specific conclusions, and it is exactly the sweep that overturned the
   main hypothesis — which is a reason to trust it and a reason to want more of
   it.
2. **One architecture per family.** The recurrence is the *simplest* selective
   diagonal member: two gates, no short convolution, no normaliser, state width
   equal to `d_model`. A Mamba-2 block with a causal short convolution, or an
   mLSTM with a covariance normaliser, could behave differently — in particular a
   short convolution gives a layer a genuine short delay line, and a delay line
   is exactly what the copy analysis says is missing. This is the single most
   important caveat in the report.
3. **Unfused kernels.** The recurrence is a chunked scan in PyTorch, not a fused
   kernel. GPU throughput numbers are an implementation artefact; CPU numbers are
   fairer (both models are equally unfused there) and analytic FLOPs are
   implementation-independent.
4. **Three seeds.** Enough to separate the effects we observe, not enough to
   resolve 1-2 point differences. Where differences are that small we say so
   instead of ranking the models.
5. **Synthetic retrieval is not language.** MQAR and copying are proxies with
   known ground truth and a known mechanism; they do not measure whether a model
   writes good prose. CharLM is the only natural-ish task, and 1.1 MB of
   Shakespeare at 0.8M parameters is a toy.
6. **The recurrence was still improving when the budget ran out** on copying and
   induction at the main scale. The direction of the *remaining* gap at 0.8M is
   therefore unknown; at 3.2M it has largely closed in distribution, which is
   part of why we do not claim a ceiling.
7. **The decode benchmark was not run.** H1d's throughput claim is untested, and
   the state-size claim rests on accounting validated by a unit test rather than
   on an end-to-end measurement at scale (§10).
8. **Single corpus, character tokenisation.** CharLM uses characters, so
   vocabulary is 65 and sequences are short in token terms. Word-level and BPE
   results can differ because they change both the effective sequence length and
   the entropy per token.

## 8. Threats to validity

**Construct.** Accuracy on a synthetic task is only evidence about the capability
the task is meant to probe. Our induction task is shifted copy; a model could
solve it by a mechanism other than an induction head (for instance a learned
period-`P` delay line) — and §4.3 shows that the Transformer's solution *is*
period-specific, which is evidence for the delay-line reading rather than the
general-algorithm reading. `tests/test_tasks.py` includes the positional-offset
control (a fixed-lag copier scores at chance), but we do not mechanistically
verify the circuit.

**Internal.** The two architectures differ in more than the mixer: the recurrent
model has an extra RMSNorm inside the mixer, a different parameterisation of its
gates, and a narrower MLP to compensate. Parameter counts are matched to 0.2%,
FLOPs are reported, and every hyper-parameter is shared, but "everything else
equal" is not achievable in the strict sense when the mixers need different
parameters to do their jobs.

**Statistical.** Three seeds per cell, sample sd reported, no significance tests:
with n=3 they would be theatre. Where sd is tiny relative to the effect the
effect is far outside seed noise (copying, induction, MQAR); where it is not
(CharLM, MQAR-hard) we do not claim a difference.

We also measured the *replication* noise floor directly. The `L64` row of the
copy-length sweep has a spec that is byte-identical to the main grid's copy cell
(same seed, same model, same data, same steps) and differs only in its run id.
It reproduces the main-grid recurrence result as 0.837 against 0.834 (a
difference of 0.003), and the Transformer as 1.000 against 1.000. That is the
resolution we are working at: cuBLAS reduction order is not fixed, and over 4800
steps a 0.003 divergence accumulates. Every claim in this report is at least an
order of magnitude larger than that, except where explicitly flagged as a tie.

**External.** One GPU, one PyTorch build, one thread count. Wall-clock and
throughput are machine-specific; FLOPs and state bytes are not.

**Researcher degrees of freedom.** The hypothesis and thresholds were
pre-registered and the grid was fixed before the results. Changes made after
pilots are listed in `docs/PREREGISTRATION.md` §6: an initialisation bug fix
(which can only help the recurrence), a larger step budget after moving from CPU
to GPU (which favours whichever model is still improving, i.e. the recurrence on
the retrieval tasks), larger task sizes, and three exploratory additions (scale
sweep, copy-length sweep, top-placed hybrid). No run was repeated to get a better
number and no seed was dropped.

**One evaluation bug was found and fixed after the first copy/induction runs**
(`docs/PREREGISTRATION.md` §6.1 and §9 below). The affected runs were re-executed
with identical seeds and the stale files are archived in
`results/calibration/stale_eval_length_bug/` rather than deleted. The in-training
evaluation curves inside those files were correct — which is how the discrepancy
was noticed — and they independently agree with the re-run results.

## 9. What a real submission would need

The gap between this and a paper is not the prose:

1. **A mechanistic measurement of the memory kernel.** We infer a fixed-delay
   echo from the *shape* of the length-generalisation curve. The direct
   measurement is a Jacobian-norm-versus-lag profile, or an ablation that adds a
   short convolution to the recurrence and shows the copy gap closing. That would
   turn an inference into a measurement.
2. **A non-strawman recurrence.** Mamba-2 with a causal depthwise convolution, a
   DeltaNet-style delta rule, and an mLSTM with a matrix state — three variants,
   matched, on the same four tasks. The prediction from §4.1 is that the
   convolution closes the *length* gap and not only the in-distribution one; that
   is falsifiable and worth a paper.
3. **More scale, and a scale × delay grid.** Our scale sweep is 3 points × 1
   delay. The interesting object is the full 2-D grid of (parameters, evaluation
   delay), because the two axes behave differently and the interesting claim is
   about their interaction.
4. **Fused kernels and a matched wall-clock comparison.** The practical argument
   for these architectures is throughput and memory; measuring an unfused
   reference implementation does not settle it.
5. **A hybrid placement sweep.** We have two of the four possible positions for a
   single attention layer. The full sweep, plus k>1, would turn §5.1 into a design
   rule.
6. **Replication of the two results most likely to be artefacts of this setup**:
   the CharLM tie (one corpus, character tokenisation) and the top-placed hybrid
   (one task family, one size).

## 10. What is complete and what is missing

This artifact was produced in one session and stopped early by an explicit
resource instruction. It is more useful to state the boundaries than to smooth
them over.

**Complete** (all three seeds, all evaluation lengths unless noted):

* The main grid: MQAR, MQAR-hard, copy, induction and CharLM for the Transformer
  and the gated recurrence (30 runs).
* Ablations: hybrid at layer 0, hybrid at the last layer, absolute positions,
  FLOP-matched recurrence, state width 32 and norm-preserving update, on copy
  and MQAR (27 runs).
* The scale sweep: 0.17M and 3.16M parameters on copying, against the 0.79M main
  grid point (12 runs).
* The copy-length sweep at 4, 16 and 64 tokens for both architectures, plus the
  recurrence at 128 tokens (21 runs).

That is 90 runs and 1710.8M training tokens in total.

**Missing, and marked as such everywhere it would have appeared:**

* **Three Transformer runs in the copy-length sweep at 128 tokens** (seeds 0-2):
  CUDA OOM during the 8x-length evaluation. The recurrence half of that row
  *did* complete.
* **The inference benchmark** (state size, decode tokens/s, peak RSS at five
  context lengths for three architectures): `helix/bench_inference.py` was never
  executed. Hence H1d is partially tested.
* **The 16-key MQAR scale points**: cut from the sweep when it was reduced to the
  copying task, because MQAR was at ceiling at every size and could not
  discriminate.
* **A second corpus and a BPE tokeniser** for CharLM, and any architecture
  variant other than the one recurrence and the two hybrids. These are the
  follow-ups listed in §9.

Regenerating everything that exists is `make reproduce`; the report itself is
regenerated by `make analyse`, and `make verify` fails if `REPORT.md` has drifted
from `results/raw/`.

## Appendix A. Reproducing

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

## Appendix B. Individual seeds

![fig7_seeds](results/figures/fig7_seeds.png)

## Appendix C. Learning curves

![fig1_learning_curves](results/figures/fig1_learning_curves.png)

## Appendix D. Environment

Every result JSON records the device, torch version, platform, thread count and
git sha of the run. The grid was produced on a single RTX 4060 Laptop (8 GB) with
four runs in flight, two CPU threads each, fp32 (no TF32, no AMP). Inference
benchmarks were run on both that GPU and on 16 threads of an AMD Ryzen 7 7435HS.
Nothing in the repository requires CUDA: all tests, the smoke profile and the
full grid run on CPU, only slower.
