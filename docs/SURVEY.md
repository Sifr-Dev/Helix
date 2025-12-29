# Non-Transformer Sequence Models: A Survey With An Eye On What Is Actually Proven

*Scope: architectures that replace or reduce self-attention as the token mixer
in a decoder-only language model. Written to justify the single, narrow
experiment in this repository, not to be a complete history.*

---

## 0. How to read this document

The literature on "post-Transformer" architectures is unusually prone to three
failure modes: (i) architectural claims supported only by perplexity on a
single corpus, (ii) ablations that change parameter count, token count and
kernel quality simultaneously, and (iii) extrapolation from a 100M-parameter
checkpoint to a claim about frontier models. This survey separates three
epistemic categories and labels every load-bearing statement with one:

| Tag | Meaning |
|---|---|
| **[T]** | **Theorem.** Proved under stated assumptions, or a formal complexity/expressivity result. |
| **[E]** | **Empirical.** Reproduced across more than one independent group, or across scale, or both. Holding at the scale and token budget stated. |
| **[S]** | **Speculative.** A single-group result, a small-scale result, a claim about mechanism, or an architectural bet not yet isolated from confounds. |

Two conventions used throughout. **State size** is the number of floats a model
must keep to continue generation (KV cache for attention, hidden state for a
recurrence). **Matched** means equal parameter count *and* equal training
tokens, and — where the authors report it — comparable wall-clock at equal
hardware utilisation. A method that wins only under unmatched settings does not
count as evidence.

---

## 1. Why the Transformer is the thing being replaced

Self-attention is a *content-addressable* read from the whole prefix. For a
query at position `t`, the layer computes

```
y_t = sum_{s<=t} softmax(q_t . k_s / sqrt(d)) v_s
```

Two properties matter for everything that follows:

1. **Unbounded, exact addressing.** Any *specific* earlier token can be
   retrieved with arbitrarily high precision, provided the query/key dot
   product is large enough. The state required is the KV cache, `O(T * d)`.
2. **Quadratic cost and linear state growth.** Training FLOPs are
   `O(T^2 d)` and generation memory grows with context.

Every alternative below trades property (1) for property (2). That trade is the
entire research programme, and it is not uniform across tasks: some tasks need
exact retrieval of many distinct items, others need a compressed summary.

---

## 2. The families

### 2.1 Structured state-space models: S4 → S4D → S5 → Mamba

A linear time-invariant SSM is a continuous system discretised with step `Δ`:

```
x'(t) = A x(t) + B u(t),      y(t) = C x(t) + D u(t)
x_k   = Abar x_{k-1} + Bbar u_k,   Abar = exp(Δ A),  Bbar = (ΔA)^{-1}(exp(ΔA) - I) Δ B
```

S4 (Gu et al., 2022) made this trainable at long range by initialising `A` with
HiPPO matrices, which provably compress a history into an orthogonal polynomial
basis, and by evaluating the convolution kernel
`K = (C Bbar, C Abar Bbar, C Abar^2 Bbar, ...)` with FFT in `O(T log T)`.
S4 was state of the art on Long Range Arena (86.09% average) and, for the first
time, made a non-attention model competitive on sequences of thousands of
tokens **[E]**.

S4D (Gu et al., 2022b) showed the *diagonal* case loses almost nothing: with
`A = diag(a)`, the kernel is a sum of exponentials and the recurrence is
element-wise. This is the single most important simplification in the field,
because it makes the recurrence a parallel scan and — crucially — makes the
decay *input-dependent* implementable, which is the whole of Mamba.

Mamba (Gu & Dao, 2023) makes `Δ`, `B`, `C` functions of the input:

```
h_t = exp(Δ_t A) h_{t-1} + Δ_t B(x_t) x_t,     y_t = C(x_t) . h_t
```

with `A` diagonal (negative), and implements the scan with a hardware-aware
kernel that keeps the state in SRAM. The "selection mechanism" is exactly the
ability to *choose* which inputs to write and how long to keep them —
i.e. input-dependent gating, which is gating in RNN clothing. Mamba-1 reported
5x generation throughput over a same-size Transformer and matched or beat
Transformers up to ~3B parameters on The Pile **[E]** (single group, but
reproduced broadly).

Mamba-2 (Dao & Gu, 2024) restricts `A` to a scalar times identity, `A_t = a_t I`,
which makes the layer a *semiseparable matrix* and yields the **SSD** identity

```
y = (L o (C B^T)) x,     L_ts = prod_{t>=j>s} a_j  (lower triangular)
```

i.e. a matmul with a structured mask, `O(T^2)` FLOPs in the naive form but
`O(T)` with a block decomposition, and 2–8x faster than Mamba-1's scan on GPUs
**[E]**. This identity is the bridge to linear attention and the reason the
2024–2026 literature converged: *all* of these models are gated linear
recurrences with different state geometry.

**What is proven [T].** S4/HiPPO is a universal approximator of continuous
sequence-to-sequence maps. Diagonal SSMs are as expressive as full SSMs for
sequence modelling up to a change of basis. The LTI convolution view gives
`O(T log T)` training and `O(1)` generation state.

**What is not.** "SSMs capture long range dependencies" is often claimed from
LRA-style benchmarks, where the *task* is synthetic and heavily filtered.
Neither S4 nor Mamba has been shown to do exact retrieval of many items from a
long context; see §3.

### 2.2 Linear attention and its fast-weight reading

Replace `softmax(q.k)` with a feature map `phi` and associativity does the rest
(Katharopoulos et al., 2020):

```
y_t = phi(q_t)^T S_t,     S_t = S_{t-1} + phi(k_t) v_t^T
```

The state `S` is a `d_k x d_v` matrix — constant in `T` — and the model is a
matrix-valued RNN. Schlag et al. (2021) showed this is a *fast weight
programmer*: the state is an outer-product memory, written by `k_t v_t^T` and
read by `q_t`. Performers (Choromanski et al., 2021) and Random Feature
Attention are the same construction with `phi` chosen to approximate the
softmax kernel.

The state update is a *sum*, so the memory is an additive superposition:
interference between keys is unbounded, and retrieval precision degrades as the
number of stored items grows. This is the precise sense in which linear
attention "forgets" without a decay, and it is why every competitive variant
adds (a) a decay/gate [GLA, RetNet, RWKV], (b) a delta rule that *removes* the
old value before writing [DeltaNet, DeltaNet-2, RWKV-7], or (c) a bounded
matrix state [Based, xLSTM-mLSTM].

Two refinements matter:

* **Gated linear attention (GLA)** (Yang et al., 2024) makes the decay
  data-dependent: `S_t = diag(alpha_t) S_{t-1} + k_t v_t^T`, trained with a
  chunkwise-parallel algorithm. This is Mamba-2's SSD in attention notation.
* **DeltaNet** (Schlag et al., 2021; Yang et al., 2024b) replaces the write with
  the delta rule, `S_t = S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T`.
  This is a rank-1 key-value *edit* rather than an append; it was recently made
  parallelisable via Householder/WY products and is now the mixer in several
  2025 frontier hybrids (Gated DeltaNet in Qwen3-Next, Kimi Delta Attention in
  Kimi Linear, Mamba-2/GDN mixtures elsewhere) **[S]** at the frontier, **[E]**
  at <=1B scale.

### 2.3 RWKV

RWKV (Peng et al., 2023) is a recurrent network written to be trainable in
parallel. Its time-mixing sub-layer uses a *per-channel* exponential decay with
a "bonus" term for the current token:

```
wkv_t = [ sum_{s<t} exp(-(t-1-s) w + k_s) v_s + exp(u + k_t) v_t ]
        / [ sum_{s<t} exp(-(t-1-s) w + k_s)     + exp(u + k_t)     ]
```

with output gating `o_t = sigma(r_t) . (W_o wkv_t)`. `w` is a learned
per-channel vector, which is the same diagonal decay as S4D; the `u` bonus
prevents the current token from being washed out. RWKV-5/6 (Eagle/Finch) make
`w` input-dependent and, in Finch, make the state *matrix-valued* with a
low-rank update, which increases capacity without changing the `O(1)` state
asymptotic. RWKV-7 "Goose" (2025) adds a delta-rule-like correction and
vector-valued gating **[S]**.

Reported results: RWKV-4 matched GPT-2-class Transformers on perplexity at
matched compute on The Pile **[E]**; the 14B RWKV-5/6 models trained on
multi-trillion tokens are competitive on English benchmarks but the comparisons
are not always compute-matched **[S]**.

### 2.4 xLSTM

xLSTM (Beck et al., 2024) is the most theoretically motivated of the modern
recurrences: two cells, both with **exponential gating** (fixing the LSTM's
saturating sigmoid gates) and **normaliser states** (fixing the LSTM's lack of
a covariance estimate).

* **sLSTM** (scalar memory): `c_t = f_t c_{t-1} + i_t z_t`, `h_t = o_t (c_t / n_t)`
  with `f_t, i_t = exp(...)`, plus a stabiliser `m_t = max(log f_t + m_{t-1}, log i_t)`
  that is what makes exponential gates numerically trainable.
* **mLSTM** (matrix memory): `C_t = f_t C_{t-1} + i_t v_t k_t^T`,
  `h_t = o_t (C_t q_t) / max(|n_t^T q_t|, eps)`. This is a *covariance-normalised*
  outer-product memory: the normaliser is the content-based part that plain
  linear attention is missing.

xLSTM-7B was trained on 2.3T tokens of SlimPajama and reported competitive
downstream numbers against same-size Transformers and Mamba **[E]** (single
group; the training data and recipe differ from the baselines, so it is not a
clean compute-matched comparison).

### 2.5 Hybrids: attention as a minority ingredient

The most consistent empirical finding of 2024–2026 is not "recurrence beats
attention" but **"a few attention layers are worth a lot"**:

| Model | Mix | Note |
|---|---|---|
| Griffin (De et al., 2024) | RG-LRU + 1 local-attention layer per 3 blocks | matched Transformer on downstream at 300B tokens |
| Jamba (Lieber et al., 2024) | Mamba:attention 7:1, MoE | 52B total / 12B active, 256k context |
| Samba (Ren et al., 2024) | Mamba + sliding-window attention | unbounded context |
| Zamba / Zamba2 (Glorioso et al., 2024/25) | Mamba2 + one *shared* attention block | reuses the KV cache across layers |
| Falcon-Mamba (Zuo et al., 2024) | pure Mamba, 5.5T tokens | first fully-SSM 7B |
| Hymba (Dong et al., 2024) | parallel Mamba + attention heads | meta-tokens |
| MiniMax-01 (2025) | lightning attention + softmax attention | 456B total / 45.9B active |
| Qwen3-Next (2025) | Gated DeltaNet + gated attention, 3:1 | 80B total / 3B active |
| Kimi Linear (2025) | Kimi Delta Attention + MLA | 48B total / 3B active |
| Nemotron-H (2025) | Mamba-2 + attention + MLP, mostly Mamba | 8B/47B/56B |

The consistent result: **pure recurrences lose on tasks that need exact recall
from context; hybrids recover most of the gap at a fraction of the KV cache**
**[E]** across ≥4 independent groups at ≥7B, though always with proprietary
data mixes and rarely with matched token counts.

### 2.6 Long convolutions and other mixers

Hyena (Poli et al., 2023) stacks implicit long convolutions with element-wise
gating, `y = x + Conv(x) o gate(x)`, evaluated by FFT in `O(T log T)`, and
matched attention-free Transformers at 1.3B on The Pile **[S]**. H3 (Fu et al.,
2023) combines a diagonal SSM with a short convolution and a shift, and was the
first architecture to match attention on associative recall at small scale
**[E]**. These are "convolutional recurrences": the implicit kernel is
`O(T log T)` to train but the *state* is the whole prefix, so they do not get
`O(1)` inference without a materialised kernel.

---

## 3. The axis that actually separates them: recall, copying, state tracking

Perplexity on natural text is a weak discriminator. Three families of tasks
separate the architectures, and all three are cheap to generate.

### 3.1 Associative recall (MQAR)

Arora et al. (2023, *Zoology*) generated key-value sequences, queried keys, and
measured accuracy. Result: H3, Hyena, Mamba and RWKV all **match Transformers
on perplexity while lagging substantially on associative recall**, and the gap
grows with the number of key-value pairs and with context length **[E]**
(reproduced by several groups; it is the single most-cited reason the field
moved to hybrids).

The mechanism is intuitive: recall requires the model to map a query key to the
*one* stored value that matched it. An additive outer-product memory with `d`
channels must superpose `N` values; separating them needs `d = Omega(N)`.
Attention separates them by construction.

### 3.2 Copying

Jelassi et al. (2024, *Repeat After Me*) proved a separation: a single-layer
Transformer with `O(log n)` precision can copy strings of length `n`, while a
fixed-state SSM cannot copy strings longer than its state dimension, **for any
number of training steps** **[T]** under their model of the architecture. They
then confirmed empirically that Mamba and Based fail on copying at lengths well
below their training length **[E]**.

This is a *theoretical* statement about a specific class (finite-precision,
fixed-state, no content-based addressing), and it is the strongest available
argument that the recall gap is not an optimisation artefact.

### 3.3 Induction heads

Olsson et al. (2022) identified the circuit that implements in-context copying:
a *previous-token head* writes `(token at t-1 -> token at t)` into a subspace,
and an *induction head* matches the current token against that subspace and
copies whatever followed it. This is a two-head, two-layer construction — the
"minimal" in-context learning mechanism **[E]** (mechanistic, reproduced).

For recurrent models there is no exact-match operation, only a learned
similarity in a fixed state. Whether a finite-state model can implement
induction *approximately* is not settled **[S]**.

### 3.4 State tracking and expressivity

Two formal results constrain the whole family:

* **Illusion of state** (Merrill, Petty & Sabharwal, 2024): SSMs with
  input-dependent transitions but *fixed* state dimension lie in `TC0`, and
  therefore cannot solve state-tracking problems that are complete for `NC1`
  (e.g. composing permutations, `S5` word problems) **[T]**. Transformers with
  hard attention can; Transformers with soft attention also cannot in the
  fixed-precision setting, so this is a statement about *both* families.
* **Sarrof, Veitsman & Hahn (2024)** give a finer formal-language
  classification: SSMs recognise star-free languages with counting but not
  `PARITY`/`Dyck` without extra machinery **[T]**.

Practical reading: neither family is a superset of the other. The choice is
about which capability you are willing to pay for.

---

## 4. What is actually established, in one table

| Claim | Status | Strongest evidence |
|---|---|---|
| Diagonal SSMs / gated linear recurrences are `O(T)` in training and `O(1)` in generation state | **[T]** | S4D, Mamba-2 SSD derivation |
| These models match Transformers on *perplexity* at matched compute up to a few B parameters | **[E]** | Mamba, Griffin, xLSTM, RWKV; multiple groups |
| They lag on associative recall / MQAR, and the gap grows with items and context | **[E]** | Zoology; reproduced widely |
| They cannot copy long strings with a fixed-size state, regardless of training | **[T]** (in the stated model) + **[E]** | Jelassi et al. 2024 |
| A small number of attention layers recovers most of the recall gap | **[E]** | Griffin, Jamba, Samba, Zamba, Waleffe et al. 2024 |
| They are in `TC0` and cannot do `NC1`-complete state tracking | **[T]** | Merrill et al. 2024 |
| "Pure recurrence scales as well as attention at frontier scale" | **[S]** | no clean matched-token, matched-data comparison exists publicly |
| "Hybrids are strictly better per FLOP at frontier scale" | **[S]** | all published comparisons confound data, tokens, and kernels |
| Linear attention is memory-limited in a way that a learned decay fixes | **[S]** | mechanism is clear (superposition); the fix is not isolated |
| KV-cache savings translate to real throughput wins on commodity hardware | **[E]** for decode-bound workloads, **[S]** for prefill-bound ones | Mamba's 5x decode claim; but prefill is compute-bound and the win shrinks |

---

## 5. What this implies for a small, honest experiment

Given 16 CPU threads and no GPU requirement, the following are *not* worth
attempting: a scaling-law study, a natural-language benchmark suite, or any
claim about frontier behaviour. The following *are*:

1. **Pick one axis where the literature makes a sharp prediction.** The
   recall/copying axis is the sharpest: theory plus reproducible empirics.
2. **Match parameters and tokens exactly**, and report FLOPs per token
   separately, because at short context attention's quadratic term is small and
   the recurrence is *cheaper* — a confound that cuts both ways.
3. **Use tiny but real models** (≈0.8M parameters, 4 layers) and *several
   seeds*, because at this scale seed variance is comparable to the effect size
   for everything except copying.
4. **Measure the state, not just the score.** The `O(1)`-state claim is the
   strongest and most portable claim the recurrent family has; it should be
   measured in bytes and in tokens/second, not asserted.

This is the reasoning behind the hypothesis in `docs/PREREGISTRATION.md`.

---

## 6. Bibliography

Architectures and mechanisms

1. Gu, Goel, Ré. *Efficiently Modeling Long Sequences with Structured State Spaces* (S4). ICLR 2022. arXiv:2111.00396.
2. Gu, Gupta, Goel, Ré. *On the Parameterization and Initialization of Diagonal State Space Models* (S4D). NeurIPS 2022. arXiv:2206.11893.
3. Smith, Warrington, Linderman. *Simplified State Space Layers for Sequence Modeling* (S5). ICLR 2023. arXiv:2208.04933.
4. Fu et al. *Hungry Hungry Hippos: Towards Language Modeling with State Space Models* (H3). ICLR 2023. arXiv:2212.14052.
5. Mehta et al. *Long Range Language Modeling via Gated State Spaces*. ICLR 2023. arXiv:2206.13947.
6. Gu, Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. arXiv:2312.00752.
7. Dao, Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (Mamba-2). ICML 2024. arXiv:2405.21060.
8. Katharopoulos et al. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. ICML 2020. arXiv:2006.16236.
9. Choromanski et al. *Rethinking Attention with Performers*. ICLR 2021. arXiv:2009.14794.
10. Schlag, Irie, Schmidhuber. *Linear Transformers Are Secretly Fast Weight Programmers*. ICML 2021. arXiv:2102.11174.
11. Yang, Wang, Shen et al. *Gated Linear Attention Transformers with Hardware-Efficient Training* (GLA). ICML 2024. arXiv:2312.06635.
12. Yang, Wang, Zhang et al. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length*. NeurIPS 2024. arXiv:2406.06484.
13. Sun et al. *Retentive Network: A Successor to Transformer for Large Language Models*. 2023. arXiv:2307.08621.
14. Peng et al. *RWKV: Reinventing RNNs for the Transformer Era*. EMNLP 2023 Findings. arXiv:2305.13048.
15. Peng et al. *Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence*. 2024. arXiv:2404.05892.
16. Beck et al. *xLSTM: Extended Long Short-Term Memory*. 2024. arXiv:2405.04517.
17. De et al. *Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models*. 2024. arXiv:2402.19427.
18. Orvieto et al. *Resurrecting Recurrent Neural Networks for Long Sequences* (LRU). ICML 2023. arXiv:2303.06349.
19. Arora et al. *Simple linear attention language models balance the recall-throughput tradeoff* (Based). ICML 2024. arXiv:2402.18668.
20. Poli et al. *Hyena Hierarchy: Towards Larger Convolutional Language Models*. ICML 2023. arXiv:2302.10866.
21. Lieber et al. *Jamba: A Hybrid Transformer-Mamba Language Model*. 2024. arXiv:2403.19887.
22. Ren et al. *Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling*. 2024. arXiv:2406.07522.
23. Glorioso et al. *Zamba: A Compact 7B SSM Hybrid Model*. 2024. arXiv:2405.16712.
24. Zuo et al. *Falcon Mamba 7B*. 2024. arXiv:2410.05355.
25. Dong et al. *Hymba: A Hybrid-head Architecture for Small Language Models*. 2024.
26. Dao, Gu. *FlashAttention-2*. 2023. arXiv:2307.08691.

Evidence on recall, copying and expressivity

27. Arora et al. *Zoology: Measuring and Improving Recall in Efficient Language Models*. ICLR 2024. arXiv:2312.04927.
28. Jelassi et al. *Repeat After Me: Transformers are Better than State Space Models at Copying*. ICML 2024. arXiv:2402.01032.
29. Waleffe et al. *An Empirical Study of Mamba-based Language Models*. 2024. arXiv:2406.07887.
30. Olsson et al. *In-context Learning and Induction Heads*. Transformer Circuits Thread, 2022. arXiv:2209.11895.
31. Elhage et al. *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, 2021.
32. Merrill, Petty, Sabharwal. *The Illusion of State in State-Space Models*. ICML 2024. arXiv:2404.08819.
33. Sarrof, Veitsman, Hahn. *The Expressive Capacity of State Space Models: A Formal Language Perspective*. NeurIPS 2024. arXiv:2405.17394.
34. Bietti et al. *Birth of a Transformer: A Memory Viewpoint*. NeurIPS 2023. arXiv:2306.00802.
35. Graves et al. *Neural Turing Machines*. 2014. arXiv:1410.5401.

Methodology

36. Dodge et al. *Show Your Work: Improved Reporting of Experimental Results*. EMNLP 2019. arXiv:1909.06035.
37. Dodge et al. *Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping*. 2020. arXiv:2002.06305.
38. Hoffmann et al. *Training Compute-Optimal Large Language Models* (Chinchilla). NeurIPS 2022. arXiv:2203.15556.

*Recency caveat.* Items from 2025 (RWKV-7, Qwen3-Next, Kimi Linear, MiniMax-01,
Nemotron-H, Zamba2, Llama-distillation results) are cited by name and
organisation because their technical reports are recent relative to this
artifact; the survey's conclusions do not depend on any single one of them, and
where a claim rests on them it is tagged **[S]**.
