# Spaced Retrieval Tracker (`recall.md`)

**5-Minute Daily Warm-Up Protocol (Start of Every Session, Closed-Book):**
1. Look at today's Day $t$.
2. Without opening lectures or code, answer the questions tagged **Day $t-1$**, **Day $t-4$**, and **Day $t-14$**.
3. Open `<details>` to check your answer. If you miss anything, re-tag that question for **tomorrow ($t+1$)**.
4. At minute **65–72** (end of your session), do a 3-bullet Feynman dump and append **1 new question** (`Q#`) under today's date.

---

## Day 0 (Pre-Loaded): Lectures 1 & 2 Active Recall Drills for Day 1 Tomorrow

> Answer all 6 questions below from memory at the start of **Day 1** before writing any model code.

### Q0.1 — Byte-Level BPE Trade-Offs (Lecture 1)
Why do modern LLMs use **byte-level BPE** instead of character-level, word-level, or plain Unicode-level BPE? What are the exact trade-offs between vocab size $V$, sequence length $T$, and OOV (`<unk>`) handling?

<details>
<summary>Reveal Answer</summary>

* **Word-level:** Huge vocabulary, fails on rare/new words (`<unk>`), poor morphology sharing.
* **Character-level:** Tiny vocabulary, zero `<unk>`, but creates very long sequences $T$ (since attention scales $O(T^2)$ and throughput drops).
* **Unicode-level BPE:** Needs too many base characters (~150k Unicode code points) before merges even start.
* **Byte-level BPE:** Starts from the 256 raw UTF-8 bytes → **zero `<unk>` tokens** for any Unicode text, compact vocab ($V \approx 32\text{k}\text{–}100\text{k}$), and short sequences while keeping the embedding matrix $V \times d_{\text{model}}$ manageable.

</details>

---

### Q0.2 — FP32 vs. Mixed-Precision AdamW Memory Footprint (Lecture 2)
For a model with $P$ parameters trained with **AdamW**, how many bytes per parameter are required for **weights + gradients + optimizer states** in:
1. Pure **FP32** training?
2. **Mixed-precision (BF16/FP16 + FP32 master weights)** training?

<details>
<summary>Reveal Answer</summary>

1. **Pure FP32:** $4 + 4 + 4 + 4 = \mathbf{16\text{ bytes/param}}$
   * Parameters (FP32): 4 bytes
   * Gradients (FP32): 4 bytes
   * Adam 1st moment $m$ (FP32): 4 bytes
   * Adam 2nd moment $v$ (FP32): 4 bytes
2. **Mixed Precision (BF16 + FP32 master copy):** $\mathbf{16\text{–}18\text{ bytes/param}}$ (depending on whether grads are FP16/BF16 or accumulated in FP32)
   * BF16 parameters: 2 bytes
   * BF16 gradients: 2 bytes (or 4 bytes if FP32 grad buffer)
   * FP32 master weights: 4 bytes
   * FP32 Adam $m$ and $v$: $4 + 4 = 8$ bytes
   * Total: $2 + 2 + 4 + 8 = 16$ bytes (or $18$ bytes with FP32 grads). Note that **activations** are extra and often exceed parameter/optimizer memory at large batch sizes or long contexts.

</details>

---

### Q0.3 — Matmul FLOPs & Why Dense Transformer Training Is $C \approx 6ND$ (Lecture 2)
1. How many FLOPs does multiplying an $(M, K)$ matrix by a $(K, N)$ matrix take?
2. Why does 1 training step over $D$ tokens on a dense Transformer with $N$ non-embedding parameters take roughly **$6ND$ FLOPs**?

<details>
<summary>Reveal Answer</summary>

1. **Matmul FLOPs:** Each of the $M \times N$ output elements is a dot product of length $K$ ($K$ multiplies + $K-1 \approx K$ adds) → **$2MNK$ FLOPs**.
2. **Transformer $6ND$ rule:**
   * **Forward pass:** Each token passes through linear projections using $N$ parameters → **$2ND$ FLOPs**.
   * **Backward pass:** Each matmul needs *two* backward matmuls of the same size—one for activation gradients ($\nabla_x$) and one for weight gradients ($\nabla_W$) → $2 \times 2ND = \mathbf{4ND\text{ FLOPs}}$.
   * **Total:** $2ND + 4ND = \mathbf{6ND\text{ FLOPs}}$ (assuming sequence length isn't huge relative to $d_{\text{model}}$, where $O(T^2 d)$ attention adds an extra term).

</details>

---

### Q0.4 — Arithmetic Intensity & Compute-Bound vs. Memory-Bound Ops (Lecture 2)
Define **arithmetic intensity** and explain why large matrix multiplications are **compute-bound** while `Softmax`, `RMSNorm`, and residual additions are **memory-bandwidth-bound** on modern GPUs.

<details>
<summary>Reveal Answer</summary>

* **Arithmetic Intensity:**
  $$\text{AI} = \frac{\text{Total FLOPs}}{\text{Bytes transferred between HBM and SRAM/registers}} \quad [\text{FLOPs/Byte}]$$
* **Matmuls (Compute-bound):** Multiplying $(B, D) \times (D, D)$ does $O(BD^2)$ FLOPs on $O(BD + D^2)$ bytes → AI scales with $\min(B, D)$, easily exceeding a GPU's ridge point (e.g., >100–300 FLOPs/Byte on A100/H100).
* **Elementwise / Reductions (`RMSNorm`, `Softmax`, `SiLU`, `+`):** Do only $O(1)$ FLOPs per element read/written →$ \text{AI} \approx 0.25\text{–}2$ FLOPs/Byte. The Tensor Cores sit idle waiting on HBM bandwidth, which is why **kernel fusion** (e.g., Triton / FlashAttention) is crucial.

</details>

---

### Q0.5 — Tensor Strides, Contiguity, and `einops` (Lecture 2)
What happens in memory when you call `x.transpose(-1, -2)` in PyTorch? Why does `x.transpose(-1, -2).view(...)` fail while `reshape(...)` or `einops.rearrange(...)` succeeds?

<details>
<summary>Reveal Answer</summary>

* `transpose()` is an $O(1)$ metadata-only operation: it swaps two entries in the tensor's `shape` and `stride` tuples without copying bytes in memory, making the tensor **non-contiguous**.
* `.view()` requires a contiguous (or compatible-stride) layout so it can reinterpret memory without copying, so it raises a `RuntimeError`.
* `.reshape()` / `einops.rearrange()` returns a view when possible and automatically copies into a contiguous buffer when strides aren't compatible—and `einops` names every axis explicitly (`"b s (h d) -> b h s d"`) to eliminate silent dimension-swapping or broadcasting bugs.

</details>

---

### Q0.6 — Activation Memory & Activation Checkpointing (Lecture 2)
Why do **activations** (not model weights) often blow up VRAM during training, and how does **activation checkpointing (rematerialization)** trade compute for memory?

<details>
<summary>Reveal Answer</summary>

* Forward intermediates (attention scores $B \cdot H \cdot T \cdot T$, MLP hidden states $B \cdot T \cdot d_{\text{ff}}$, norms) must be kept alive until the backward pass computes gradients, scaling with **batch size $B$ and sequence length $T$** (quadratically with $T$ for standard attention).
* **Activation checkpointing:** Drops selected intermediate activations during the forward pass (keeping only block inputs) and **recomputes** them during the backward pass. This cuts activation VRAM dramatically at the cost of roughly **1 extra forward pass** (~+33% total compute, bringing $6ND \to \sim 8ND$).

</details>

---

### Q1 — einops & accounting
Explain the follwing topics:
- sparcity effect on FLOPS
- einops
- $6 \times \text{Data Points} \times \text{Params}$ FLOPs per training step
- Arithmetic intensity & Accelerator intesity
- MFU calculation
- How to reduce memory to use bigger batch sizes?

<details>
<summary>Reveal Answer</summary>

- $\times 2$ for Tensor Core
- instead of normal tensor operations (`rearrange`, `einsum`, `reduce`)
- $2$ (matmul: mul $+$ sum) forwad path $+$ $(2 + 2)$ backward path (input grad $+$ weight grad)
- FLOPS / Memory Bandwidth: compute-bound or memory-bound and matmul are compute bound and everything else is memory bound (training is compute-bound but inference is memory-bound)
- Model FLOPs Utilization: `min(1, Arithmetic intensity / Accelerator intesity)` and greater then `0.5` is good
- Gradient accumulation using min-bathc, activation checkpointing ($O(\sqrt L)$ memory for checkpoints + $O(L)$ computation for recalculation)

</details>

---

## 50-Day Spaced Review Log

> Check off reviews each morning. Add your own `Q#` below the table at the end of each session.

| Day | Date | Focus | Review Due (`t-1`, `t-4`, `t-14`) | New `Q#` Added | Tomorrow's Launchpad (`# TODO:` / `pytest`) |
|---|---|---|---|---|---|
| 1 | | Active Recall L2 + `Linear`, `Embedding`, `RMSNorm`, `SwiGLU` | `Q0.1–Q0.6` | `Q1` | |
| 2 | | Watch Lecture 3 + Feynman dump | `Q1` | `Q2` | |
| 3 | | `RoPE`, `softmax`, `scaled_dot_product_attention` | `Q2` | `Q3` | |
| 4 | | `MultiHeadSelfAttention`, `TransformerBlock`, `TransformerLM` | `Q3` | `Q4` | |
| 5 | | `cross_entropy`, `AdamW`, cosine LR, grad clip | `Q4`, `Q1` | `Q5` | |
| 6 | | `get_batch`, checkpoints, `train.py`, `generate` | `Q5`, `Q2` | `Q6` | |
| 7 | | A1 Resource Accounting math + remaining unit tests | `Q6`, `Q3` | `Q7` | |
| 8 | | Cloud GPU: 17M TinyStories baseline run | `Q7`, `Q4` | `Q8` | |
| 9 | | Cloud GPU: 2 micro-ablations + Phase 1 Demo/README | `Q8`, `Q5` | `Q9` | |
| 10 | | Watch Lecture 4 (MoE & Attention Alternatives) | `Q9`, `Q6` | `Q10` | |

---

## Daily Question Bank (Days 1–50)

### Template (Copy at Minute 65–72 Each Day)

```markdown
### Q<Day> — <Short Topic>
<Write 1 sharp question testing a core formula, invariant, or failure mode.>

<details>
<summary>Reveal Answer</summary>

<Write your concise closed-book answer here.>

</details>
```
