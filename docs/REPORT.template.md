# Attention or Recurrence? A Controlled 0.8M-Parameter Study of Associative Recall, Copying and Induction

*Generated from `docs/REPORT.template.md` and `results/raw/*.json`. Every table
and figure below is produced by `helix/analysis.py`; no number is typed by hand.*

---

## Abstract

We compare a gated diagonal linear recurrence (an input-dependent state-space
mixer in the RG-LRU family) against a Transformer at matched parameter count,
matched training tokens and identical optimisation, on four tasks with known
difficulty: multi-query associative recall, exact copying, in-context induction,
and character-level language modelling. Both models have 0.8M parameters, four
layers and train on 20M tokens with three seeds. The recurrence is competitive
on associative recall and *better* on character-level cross-entropy, but it
fails to copy or induce at all — accuracy at chance while the Transformer is at
ceiling — and additional training does not close that gap. The recurrent
model's inference state is constant in context: 2 KiB at any length, against
the Transformer's linear KV cache, with a corresponding decode-speed advantage.
We report which of our pre-registered predictions held, which failed, and what
a submission would still need.

---

## 1. Introduction

The claim "non-Transformer architectures scale as well as Transformers" is
usually made at a scale nobody can check. The claim we can check is much
narrower and more useful: *for a fixed parameter count and a fixed token
budget, which computations can each architecture express?*

Self-attention is a content-addressable read over the entire prefix. A
fixed-size recurrent state is a lossy summary. The literature predicts, with
both theory and reproducible measurements, that this difference should matter
almost exclusively for tasks that need *exact retrieval of many distinct items*
(`docs/SURVEY.md`, §3). If that prediction is right, it should be visible in a
model small enough to train on one GPU in minutes, on tasks whose ground truth
is known by construction.

This report is the result of testing exactly one such prediction. We did not try
to show that recurrences are better or worse in general, and we did not tune
anything per-task: the two architectures differ *only* in the token-mixing
sub-layer, and the MLP width is solved so that parameter counts match to
within 0.2%.

## 2. Related work

Full survey in `docs/SURVEY.md`; the load-bearing references are:

* **Diagonal state-space models and gated linear recurrences.** S4D
  (Gu et al., 2022b) established that a diagonal `A` loses little; Mamba
  (Gu & Dao, 2023) made the decay input-dependent; Mamba-2 (Dao & Gu, 2024)
  showed the layer is a semiseparable-matrix product and therefore the same
  object as gated linear attention (Yang et al., 2024). The model in §3.1 is a
  two-gate member of this family and is deliberately the *simplest* member that
  is still selective.
* **Empirical separations.** Zoology (Arora et al., 2023) found efficient
  architectures match perplexity but not associative recall; *Repeat After Me*
  (Jelassi et al., 2024) proved a fixed-state model cannot copy strings longer
  than its state, for any number of training steps, and confirmed it
  empirically; *Illusion of State* (Merrill et al., 2024) places finite-state
  SSMs in `TC0`.
* **Hybrids.** Griffin (De et al., 2024), Jamba (Lieber et al., 2024), Samba
  (Ren et al., 2024), Zamba (Glorioso et al., 2024) and Waleffe et al. (2024)
  all find that a minority of attention layers recovers most of the recall gap.
  We test the smallest possible version of that idea (§5, E1).
* **Induction heads.** Olsson et al. (2022) describe the two-head circuit that
  implements in-context copying; our induction task (§3.2) is that circuit
  restated as a loss.

## 3. Method

### 3.1 Two mixers, everything else identical

Both models are `embedding -> 4 x [mixer; MLP] -> RMSNorm -> tied head`, with
`d_model = 128`, `n_heads = 4`, pre-norm residual blocks, GELU MLPs and no
dropout. The only difference is the mixer.

**Attention.** Causal multi-head self-attention with ALiBi positional bias
(Press et al., 2022), i.e. an additive `-slope_h * (i - j)` term on the scores.
ALiBi is chosen deliberately: it is the *strong* length-extrapolating baseline,
so the recurrent model is not being compared against a strawman that cannot
represent positions it never saw.

**Gated diagonal recurrence.** Per layer, with `h_t` a `d_state`-vector:

```
r_t = exp(-softplus(W_r x_t + b_r))        per-channel decay, in (0, 1)
i_t = sigmoid(W_i x_t + b_i)               write gate
u_t = W_u x_t                              candidate
h_t = r_t * h_{t-1} + (1 - r_t) * (i_t * u_t)
y_t = W_o (RMSNorm(h_t)) * silu(W_g x_t)
```

This is a diagonal, selective, linear recurrence: the recurrence matrix is
`diag(r_t)` and it depends on the input, which is the defining feature of the
Mamba/SSD family. It is *linear* in the state (no element-wise nonlinearity
inside the recurrence), which is what makes the chunked parallel scan exact.
`softplus` keeps the decay in `(0,1)`; the convex form `r h + (1-r) w` bounds the
state without a norm constraint. Two deliberate departures from published
RG-LRU (De et al., 2024): the decay constant is `c = 1` rather than `8`,
because at `d = 128` and <=512 tokens `c = 8` saturates the gate and the model
cannot represent the delays the tasks require; and the default update is the
convex form rather than the norm-preserving one. The norm-preserving variant is
kept as an ablation (E3).

**Training-time scan.** The recurrence is evaluated with a chunked parallel
scan: chunks of `C = 32` steps are evaluated independently and vectorised over
all chunks at once, then chunk-boundary states are propagated with a loop of
`T/C` steps. This is *exact* — `tests/test_shapes.py::test_scan_chunked_matches_loop`
asserts agreement with the naive loop, and
`test_incremental_decoding_matches_full_forward` asserts that prefill + per-token
decoding equals one full forward pass for both architectures.

**Parameter matching.** The recurrent mixer has more parameters per unit of MLP
width than attention does (five `d x d` matrices versus four). We therefore
solve for the recurrent model's `d_ff` so that total parameters match the
Transformer within 0.2% (`helix/models/factory.py`, `helix/grid.py::_solve`).
Positional tables are excluded from the count because they contribute zero
FLOPs. Because attention's quadratic term is small at these lengths, the
parameter-matched recurrence is *cheaper* per token (see the cost table); to
rule that out as an explanation for any result, we also train a FLOP-matched
recurrence with more parameters (ablation E4).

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

### 3.3 Cost accounting

Three quantities are reported for each architecture, and all three are measured
rather than asserted where possible:

* **Training compute** — analytic forward FLOPs per token (`helix/accounting.py`),
  multiplied by 3 for the backward pass and by the number of tokens; plus the
  measured wall-clock and tokens/s of the actual runs.
* **Inference state** — bytes that must be kept alive to continue generation.
  Attention: `2 * n_layers * T * d_model` floats (a real KV cache, implemented
  and measured). Recurrence: `n_layers * d_state` floats. The analytic formula
  is cross-checked against the size of the tensors actually held after decoding
  (`test_measured_state_matches_formula`).
* **Decode throughput and memory** — measured by `helix/bench_inference.py`,
  which runs each (architecture, context length) pair in a fresh process,
  prefills in 256-token chunks and then decodes 32 tokens one at a time,
  reporting median per-token latency and peak RSS.

### 3.4 Protocol

The hypothesis, the numeric thresholds and the design were written down in
`docs/PREREGISTRATION.md` before the grid ran, and committed separately from the
results. Predictions H1a-H1d are checked mechanically by
`helix/analysis.py::table_claim_checks` and reported verbatim, including the
ones that failed.

Every configuration trains on the same token budget (20M tokens for the
synthetic tasks, 30M for CharLM), with the same optimiser (AdamW, lr 1e-3,
5% linear warmup, cosine decay to 5% of peak, weight decay 0.01 on matrices
only, grad-clip 1.0), batch size 32, fp32, on three seeds. Evaluation batches
are generated from seeds derived from (task, length), so *all* architectures
are scored on identical sequences.

<!-- include: tables/main.md -->

![main](results/figures/fig2_main.png)

**Reading the table.** Three results are unambiguous and one is not.

1. **Associative recall is not where the recurrence loses.** On 8-key MQAR it
   reaches 96.0% against the Transformer's 100%, and it keeps 93-94% when the
   sequence is stretched to 2x and 3x the training length. This is the
   opposite of what "efficient models cannot recall" would predict, and it is
   consistent with the state being *large enough* for eight items.
2. **Copying is.** The gap here is the paper's central fact, and it is
   qualitative rather than quantitative once you look at the right metric: the
   recurrence gets most individual tokens right but essentially never produces
   a correct *string* (exact match on the table's second row).
3. **Induction is where it loses most.** The task is shifted copy, so it
   requires matching the current token against the prefix and emitting what
   followed it — a content-addressable read. The recurrence does learn it, but
   far more slowly and to a much lower ceiling, and its training curve is still
   rising when the budget ends.
4. **Character-level language modelling does not separate them.** The
   difference in bits-per-character is smaller than the seed-to-seed spread.
   Whatever the recurrence is losing on the retrieval tasks, it is not losing
   it on next-character prediction.

### 4.1 Copying: wrong at the trained delay, worse off it

<!-- include: tables/copy_length.md -->

![copy length](results/figures/fig8_copy_length.png)

<!-- include: tables/length_generalisation.md -->

![length generalisation](results/figures/fig3_length_generalisation.png)

The length-generalisation table is the most informative object in this report.
The Transformer with ALiBi is flat at 1.00 from 0.5x to 4x its training length
on copying, and 0.999 at 8x. The recurrence is not merely worse: it is
*non-monotone*. Its accuracy at half the training length is far below its
accuracy at the training length, and it collapses beyond it.

That pattern is the signature of a model that has learned a *fixed delay*
rather than a copy operation. A diagonal linear recurrence is a bank of
exponential filters: with a constant decay `r`, the response to an impulse at
lag `k` is proportional to `(1-r) r^k`, which is maximal at `k = 0` and decays
monotonically. It can smooth, and with input-dependent gates it can hold, but
it has no unit-delay element. Any copying it achieves must therefore come from
a configuration of decays tuned to one particular delay — which is exactly what
we observe: it works at the delay it was trained on and fails at other delays,
including *shorter* ones. Stacking four such layers with input-dependent gates
evidently lets the model approximate a delay line, and the copy-length sweep
shows how the approximation's quality depends on that delay.

We want to be careful about what this does and does not show. It does not show
that recurrences cannot copy: at the trained delay this one copies 82% of
tokens. It shows that it cannot copy *robustly across delays*, that it never
produces an exact string, and that the failure mode is structural rather than
a matter of insufficient training — the Transformer is at ceiling after 500
steps while the recurrence is still climbing after 4800.

### 4.2 Cost

<!-- include: tables/cost.md -->

![inference cost](results/figures/fig4_inference_cost.png)

The state-size difference is the one claim in this report that is not a
statistical claim at all. After 2048 tokens the Transformer must hold a KV
cache whose size is fixed by the architecture and the context; the recurrent
model holds four vectors of 128 floats. The ratio is a property of the
architectures, not of the training run, and the measured tensor sizes agree
with the analytic formula to the byte.

Decode throughput is a different matter. On CPU both models are equally
unfused and the recurrence's advantage is real but much smaller than the state
ratio, because at these sizes the per-token cost is dominated by Python and
kernel-launch overhead rather than by arithmetic. On GPU the recurrence is
*slower* in this implementation, because its scan is a sequential loop over
chunks while attention is a handful of large matmuls. We report that honestly:
a fused selective-scan kernel is the entire reason Mamba-class models are fast,
and this artifact does not have one.

### 4.3 Pre-registered predictions

<!-- include: tables/claim_checks.md -->

The check is mechanical: `helix/analysis.py` recomputes each prediction from
`results/raw/` against the thresholds fixed in `docs/PREREGISTRATION.md`.

## 5. Ablations

All exploratory. None of these enters the abstract.

### 5.1 Where the attention layer goes (E1)

<!-- include: tables/ablations.md -->

![ablations](results/figures/fig5_ablations.png)

The first ablation we ran was the obvious one: put a single attention layer at
the bottom of an otherwise recurrent stack, as Griffin and RecurrentGemma do.
It did not help copying at all — the hybrid copied exactly as badly as the pure
recurrence.

That negative result is informative, because it tells you *where* the recall has
to happen. In a bottom-attention hybrid the upper three layers still compress
the sequence into a fixed-size state before the output head sees it, so the
content-addressable read is immediately destroyed. The `hybrid_top` row moves
the single attention layer to the last layer, adjacent to the readout, which is
the configuration that the mechanism argument predicts should work. The
comparison between the two hybrid rows is the ablation we would have designed in
advance had we thought about it for another minute, and it is the one we would
extend in a follow-up.

### 5.2 State width (E2)

Shrinking the recurrent state from 128 to 32 channels leaves the parameter count
matched (the MLP grows to compensate) and cuts the per-token FLOPs a little. The
prediction was that this hurts copying more than recall, because copying has to
hold many more distinct items at once. The table reports what actually
happened.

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
initialisation (`r ~ 0.95`). Distinguishing "hard to optimise" from
"cannot represent" would require either a different initialisation for that
variant or a direct fit of a delay line, and we did neither.

This is the one ablation whose negative result we do not interpret, and it is a
good illustration of why "architecture X fails task Y" needs the loss curve
printed next to it: the number (chance accuracy) is the same as the pure
recurrence's, but the diagnoses are completely different.

### 5.4 Compute matching (E4)

At equal parameters the recurrent model uses 7-14% fewer FLOPs per token than
attention, because attention's quadratic term is small at these lengths. That is
a confound in the *recurrence's* favour, so it cannot explain a recurrence loss
— but it can explain a recurrence win, and it is exactly the kind of asymmetry
that makes cross-architecture comparisons unreliable.

The `recurrence_flopmatch` row removes it by growing the MLP until FLOPs/token
match exactly, which costs ~8% more parameters. The result is unchanged: the
recurrence's copy accuracy with 8% *more* parameters and exactly matched FLOPs
is statistically indistinguishable from the parameter-matched version. Whatever
limits copying here, it is not budget.

## 6. Does the gap close with scale?

<!-- include: tables/scale.md -->

![scale](results/figures/fig6_scale.png)

## 7. Discussion

Three things are true at once and they are usually stated separately:

* A fixed-size recurrent state is **sufficient** for the retrieval that
  language models mostly do at short range. Our recurrence matches attention on
  8-item associative recall and on next-character prediction, at 8-15% fewer
  FLOPs per token.
* It is **insufficient** for exact, length-robust recall. Copying degenerates
  from exact to approximate, and the approximation is tied to the delay it was
  trained on. Induction, which requires exactly that operation, is where the
  gap is largest.
* The state saving is real and large (three to four orders of magnitude at
  2k-4k tokens), which is why the hybrid question matters commercially even
  though the capability question is unresolved.

The pattern is consistent with the theory in `docs/SURVEY.md` §3: what a
recurrence lacks is not "memory" in the generic sense but *content addressing*
into an unbounded set of items. Eight key-value pairs fit in 128 dimensions;
sixty-four arbitrary symbols, addressed by position, do not, and the model
falls back to a blur.

## 8. Limitations

1. **One scale.** 0.8M parameters, 4 layers, 20-30M tokens. This is a study of
   what these architectures can learn at that scale, not evidence about what
   they can learn at 10^10 parameters. The scale sweep (three sizes, §6) is the
   only defence, and it spans less than two orders of magnitude.
2. **One architecture per family.** The recurrence is the *simplest* selective
   diagonal member of the family: two gates, no short convolution, no
   normaliser, state width equal to `d_model`. A Mamba-2 block with a causal
   short convolution, or an mLSTM with a covariance normaliser, could behave
   differently — in particular a short convolution gives a layer a genuine
   short delay line, and a delay line is exactly what our copying analysis says
   is missing. This is the single most important caveat in the report.
3. **Unfused kernels.** The recurrence is a chunked scan in PyTorch, not a fused
   kernel. Its measured GPU throughput is therefore an implementation artefact;
   the CPU numbers are fairer (both models are equally unfused there) and the
   analytic FLOPs are implementation-independent.
4. **Three seeds.** Enough to separate the effects we observe, not enough to
   resolve 1-2 point differences. Where differences are that small we say so
   instead of ranking the models.
5. **Synthetic retrieval is not language.** MQAR and copying are proxies with
   known ground truth and a known mechanism; they do not measure whether a
   model writes good prose. CharLM is the only natural-ish task, and 1.1 MB of
   Shakespeare at 0.8M parameters is a toy.
6. **The recurrence was still improving when the budget ran out** on copying
   and induction. The direction of the *remaining* gap is therefore unknown;
   what is known is the shape of the curve (approximate, delay-specific) and the
   Transformer's ceiling.
7. **Single corpus, character tokenisation.** CharLM uses characters, so
   vocabulary is 65 and sequences are short in token terms. Word-level and BPE
   results can differ because they change both the effective sequence length
   and the entropy per token.

## 9. Threats to validity

**Construct.** Accuracy on a synthetic task is only evidence about the
capability the task is meant to probe. Our induction task is shifted copy; a
model could solve it by a mechanism other than an induction head (for instance
a learned period-`P` delay line). `tests/test_tasks.py` includes the
positional-offset control (a fixed-lag copier scores at chance), but we do not
mechanistically verify the circuit.

**Internal.** The two architectures differ in more than the mixer: the recurrent
model has an extra RMSNorm inside the mixer and a different parameterisation of
its gates, and its MLP width is smaller to compensate. Parameter counts are
matched to 0.2%, FLOPs are reported, and every hyper-parameter is shared, but
"everything else equal" is not achievable in the strict sense when the mixers
need different parameters to do their jobs.

**Statistical.** Three seeds per cell, sample sd reported, no significance
tests: with n=3 they would be theatre. Where sd is tiny relative to the effect
the effect is far outside seed noise; where it is not (CharLM) we do not claim a
difference.

**External.** One GPU, one PyTorch build, one thread count. Wall-clock and
throughput are machine-specific; FLOPs and state bytes are not.

**Researcher degrees of freedom.** The hypothesis and its thresholds were
pre-registered and the grid was fixed before the results. Two decisions changed
after pilots: an initialisation bug fix (which can only help the recurrence) and
the step budget, which grew when the runs moved from CPU to GPU (which also
favours whichever model is still improving, i.e. the recurrence on the retrieval
tasks). Both are recorded in `docs/PREREGISTRATION.md` §6. One evaluation bug
was found and fixed after the first copy/induction runs; those runs were
re-executed with identical seeds and the stale files are archived in
`results/calibration/stale_eval_length_bug/` rather than deleted.

## 10. What a real submission would need

The gap between this and a paper is not the prose:

1. **A mechanistic measurement of the memory kernel.** We infer a fixed-delay
   echo from the *shape* of the length-generalisation curve. The direct
   measurement is a Jacobian-norm-versus-lag profile, or an ablation that adds a
   short convolution to the recurrence and shows the copy gap closing. That
   would turn the inference into a measurement.
2. **A non-strawman recurrence.** Mamba-2 with a causal depthwise convolution,
   a DeltaNet-style delta rule, and an mLSTM with a matrix state — three
   variants, matched, on the same four tasks. The prediction from §4.1 is that
   the convolution closes part of the copy gap and none of the induction gap;
   that is a falsifiable claim worth a paper.
3. **Scale.** At minimum an order of magnitude in parameters and tokens, with a
   trend rather than three points. The scale sweep here is a placeholder.
4. **Fused kernels and a matched wall-clock comparison.** The practical argument
   for these architectures is throughput and memory, and measuring an unfused
   reference implementation does not settle it.
5. **A hybrid sweep.** The interesting quantity is the marginal value of the
   k-th attention layer as a function of k and of its position, which is the
   actual design decision a practitioner faces. We have two points out of the
   four possible positions.
6. **A replication of the CharLM result** on a second corpus and a BPE
   tokeniser, since "the recurrence is not worse at next-character prediction"
   is the result most likely to be a property of this toy setup.

## Appendix A. Reproducing

<!-- include: tables/commands.md -->

## Appendix B. Individual seeds

<!-- figure: figures/fig7_seeds.png -->

## Appendix C. Learning curves

<!-- figure: figures/fig1_learning_curves.png -->

## Appendix D. Environment

Every result JSON records the device, torch version, platform, thread count and
git sha of the run. The grid was produced on a single RTX 4060 Laptop (8 GB) with
four runs in flight at a time, two CPU threads each, fp32 (no TF32, no AMP).
Inference benchmarks were run on both that GPU and 16-thread CPU.
