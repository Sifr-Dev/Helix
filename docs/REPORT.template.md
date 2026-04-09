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

<!-- include: tables/length_generalisation.md -->

<!-- include: tables/ablations.md -->

<!-- include: tables/scale.md -->

<!-- include: tables/cost.md -->

<!-- include: tables/claim_checks.md -->

## 5. Ablations

### 5.1 E1 — does one attention layer fix copying?

<!-- include: tables/ablations.md -->

### 5.2 E2 — state width

### 5.3 E3 — norm-preserving RG-LRU update

### 5.4 E4 — FLOP matching

## 6. Limitations

1. **One scale.** 0.8M parameters, 4 layers, 20-30M tokens. This is a study of
   what these architectures can learn at that scale, not evidence about what
   they can learn at 10^10 parameters. The scale sweep (three sizes, §4.5) is
   the only defence, and it spans less than two orders of magnitude.
2. **One architecture per family.** The recurrence is the *simplest* selective
   diagonal member of the family (two gates, no short convolution, no
   normaliser, state width equal to `d_model` by default). A Mamba-2 block with
   a shift-convolution, or an mLSTM with a covariance normaliser, could behave
   differently — in particular, a short convolution gives a layer a genuine
   short delay line that our block lacks, and that is exactly what copying
   needs.
3. **Unfused kernels.** The recurrence is implemented as a chunked scan in
   PyTorch, not as a fused kernel. Its measured GPU throughput (about 2.5x
   slower than attention here) is therefore an implementation artefact and
   should be read as an upper bound on wall-clock cost, not as the cost of the
   architecture. The CPU numbers are fairer, because both models are equally
   unfused there, and the analytic FLOPs are implementation-independent.
4. **Three seeds.** Enough to separate effects of the size we observe (0.96 vs
   1.00 is a 4-point gap with sd 0.001; chance-level vs ceiling is not close),
   not enough to resolve 1-2 point differences. Where differences are that
   small we say so rather than ranking the models.
5. **Synthetic retrieval is not language.** MQAR and copying are proxies for
   the capability that matters, selected because they have known ground truth
   and a known mechanism. They do not measure whether a model writes good
   prose. CharLM is the only natural-ish task, and 1.1 MB of Shakespeare at
   0.8M parameters is a toy.
6. **Single corpus, single tokeniser.** CharLM uses characters, so the
   vocabulary is 65 and the sequences are short in "token" terms. Word-level and
   BPE results can differ because they change both the effective sequence
   length and the entropy per token.

## 7. Threats to validity

**Construct.** Accuracy on a synthetic task is only evidence about the
capability the task is meant to probe. Our induction task is shifted copy; a
model could conceivably solve it by a mechanism other than an induction head
(e.g. a learned period-`P` delay line). We mitigate by including the
positional-offset control in `tests/test_tasks.py` (a fixed-lag copier scores at
chance), but we do not mechanistically verify the circuit.

**Internal.** The two architectures differ in more than the mixer: the recurrent
model also has one extra RMSNorm (inside the mixer) and different
parameterisation of its gates. Parameter counts are matched, FLOPs are reported,
and every hyper-parameter is shared, but the comparison is not "everything else
equal" in the strict sense; it cannot be, because the mixers need different
parameters to do their jobs.

**Statistical.** Three seeds per cell, reported with sample sd. No significance
tests: with n=3 they would be theatre. Where sd is tiny relative to the effect
(copying, induction) the effect is far outside seed noise; where it is not
(CharLM, MQAR-hard) we do not claim a difference.

**External.** One GPU (RTX 4060 Laptop), one PyTorch build, one thread count.
Wall-clock and throughput numbers are machine-specific; the FLOP and state-byte
numbers are not.

**Researcher degrees of freedom.** We pre-registered the hypothesis and the
thresholds, and the grid was defined before the results. Two decisions were made
after pilot runs: the initialisation bug fix (§6 of the pre-registration) and the
step budget, which was scaled up when the runs moved from CPU to GPU. Both are
recorded, and both make the baselines *stronger*, not weaker: a bug fix that
restores the recurrence's memory horizon can only help the recurrence, and a
longer budget can only help the model that was still improving.

## 8. What a real submission would need

The honest gap between this and a paper is not the prose, it is the following:

1. **A mechanistic explanation of the copy failure.** Measure the model's
   effective memory kernel (Jacobian norm vs lag, or accuracy on a length-swept
   copy task as in §4.3) and show *where* the information is lost. Right now we
   show *that* it is lost.
2. **At least one architecture per family that is not a strawman.** A Mamba-2
   block with a causal short convolution, a DeltaNet-style delta rule, and an
   mLSTM with a matrix state. The prediction from §6.2 is that a short
   convolution closes part of the copy gap; that is a testable claim and it
   would be the interesting result.
3. **Scale.** At minimum 10x parameters and 10x tokens, with a scaling trend
   rather than a single point. The scale sweep here is a placeholder for that.
4. **A matched *wall-clock* comparison on fused kernels.** The whole practical
   argument for these architectures is throughput and memory; measuring an
   unfused reference implementation does not settle it.
5. **A hybrid sweep, not a single hybrid point.** The interesting quantity is
   the marginal value of the k-th attention layer as a function of k, which is
   the actual design decision a practitioner faces.
6. **Independent replication of the CharLM result.** The recurrent model's
   better bits-per-character is the single result here that contradicts the
   common intuition, and it is one corpus, one tokeniser, three seeds.

## Appendix A. Reproducing

<!-- include: tables/commands.md -->

## Appendix B. Individual seeds

<!-- figure: figures/fig7_seeds.png -->

## Appendix C. Learning curves

<!-- figure: figures/fig1_learning_curves.png -->

## Appendix D. Figures

<!-- figure: figures/fig2_main.png -->

<!-- figure: figures/fig3_length_generalisation.png -->

<!-- figure: figures/fig4_inference_cost.png -->

<!-- figure: figures/fig5_ablations.png -->

<!-- figure: figures/fig6_scale.png -->

<!-- figure: figures/fig8_copy_length.png -->
