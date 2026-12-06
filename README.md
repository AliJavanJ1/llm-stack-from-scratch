# LLM Stack from Scratch

End-to-end modern language model stack built from first principles in PyTorch & Triton—covering BPE tokenization, Transformer training, FlashAttention-2 kernels, DDP/ZeRO-1 distributed training, Chinchilla scaling laws, Common Crawl data curation, and GRPO reasoning post-training.

- **Live Demo #1 (17M LLM + BPE Inspector):** `[Hugging Face Space — Deploy on Day 9]`
- **Live Demo #2 (GRPO Reasoning Explorer):** `[Hugging Face Space — Deploy on Day 47-50]`
- **Trained Weights & Model Cards:** `[Hugging Face Hub Link]`

---

## Architecture & Progress Map

| Module | Core Components | Status |
|---|---|---|
| [`src/llm_stack/tokenizer/`](src/llm_stack/tokenizer/__init__.py) | Byte-level BPE training, special-token handling, streaming encode/decode | `[x]` Move BPE code here on Day 1 |
| [`src/llm_stack/model/`](src/llm_stack/model/__init__.py) | `Linear`, `Embedding`, `RMSNorm`, `SwiGLU`, `RoPE`, Causal MHA, `TransformerLM`, `AdamW`, cosine schedule, top-p decoding | `[ ]` Days 1–9 |
| [`src/llm_stack/kernels/`](src/llm_stack/kernels/__init__.py) | Tiled FlashAttention-2 (PyTorch reference + Triton forward/backward kernels), BF16 profiling | `[ ]` Days 13–17 |
| [`src/llm_stack/distributed/`](src/llm_stack/distributed/__init__.py) | Naive DDP, Flat DDP, Overlapped/Bucketed DDP, ZeRO-1 `ShardedOptimizer` | `[ ]` Days 20–24 |
| [`src/llm_stack/scaling/`](src/llm_stack/scaling/__init__.py) | Chinchilla IsoFLOP extraction, power-law fitter ($N_{\text{opt}}, D_{\text{opt}}$), compute-budget extrapolator | `[ ]` Days 29–30 |
| [`src/llm_stack/data/`](src/llm_stack/data/__init__.py) | Common Crawl HTML extraction, Language ID, PII masking, Gopher/NSFW/fastText filtering, Exact & MinHash/LSH dedup | `[ ]` Days 34–38 |
| [`src/llm_stack/posttrain/`](src/llm_stack/posttrain/__init__.py) | Masked SFT, Expert Iteration, GRPO (`vLLM` rollouts + verifier rewards), DPO | `[ ]` Days 41–48 |

---

## Benchmark Results & Visual Proof

### 1. Pre-Training & Architecture Ablations (TinyStories, 17M Params)

![TinyStories Loss & Ablations](assets/phase1_loss_ablations.png)

| Run Variant | Final Val Loss | Perplexity | Notes |
|---|---|---|---|
| Baseline (Pre-Norm, RMSNorm, SwiGLU, RoPE) | `TBD` | `TBD` | Day 8 lean GPU run |
| Ablation 1 (No RMSNorm / Post-Norm) | `TBD` | `TBD` | Day 9 |
| Ablation 2 (High LR instability) | `TBD` | `TBD` | Day 9 |

---

### 2. Systems Optimization: FlashAttention-2 & Distributed Training

![FlashAttention-2 Benchmark](assets/phase2_flashattn_bench.png)

| Attention Implementation (`seq_len = 512 .. 8192`) | Latency (ms) | Peak VRAM (MB) | Memory Scaling |
|---|---|---|---|
| Naive PyTorch Attention | `TBD` | `TBD` | $O(N^2)$ |
| Triton FlashAttention-2 (Tiled SRAM) | `TBD` | `TBD` | $O(N)$ |

![Distributed Training Benchmark](assets/phase2_distributed_bench.png)

| Distributed Strategy (2× GPU) | Step Time (ms) | Peak VRAM / GPU (GB) | Communication Overlap |
|---|---|---|---|
| Naive DDP | `TBD` | `TBD` | None |
| Bucketed + Overlapped DDP | `TBD` | `TBD` | Async backward buckets |
| Bucketed DDP + ZeRO-1 Sharded Optimizer | `TBD` | `TBD` | Optimizer states sharded |

---

### 3. Compute-Optimal Scaling Laws (Chinchilla IsoFLOPs)

![Chinchilla IsoFLOPs Fit](assets/phase3_isoflops.png)

* Fitted power-law exponents: $N_{\text{opt}} \propto C^{\text{TBD}}$, $D_{\text{opt}} \propto C^{\text{TBD}}$ (target check at $10^{23}$ and $10^{24}$ FLOPs).

---

### 4. Pre-Training Data Curation Pipeline (Common Crawl)

![Common Crawl Filtering Funnel](assets/phase4_data_funnel.png)

| Pipeline Stage | Docs Remaining | Survival % | Key Signal |
|---|---|---|---|
| Raw WET/WARC HTML Extraction (`resiliparse`) | `TBD` | 100% | Boilerplate stripped |
| Language ID + PII Masking | `TBD` | `TBD` | Target language + emails/phones/IPs masked |
| Gopher Heuristics + NSFW + fastText Quality | `TBD` | `TBD` | High-quality filter |
| Exact Line + MinHash/LSH Near-Dedup | `TBD` | `TBD` | Near-duplicates pruned |

---

### 5. Post-Training & Reasoning Alignment (`Qwen2.5-Math-1.5B` on MATH)

![MATH Accuracy & GRPO Curve](assets/phase5_grpo_math.png)

| Stage | MATH Accuracy (%) | Mean Response Length | Notes |
|---|---|---|---|
| Zero-Shot (`r1_zero` prompt) | `TBD` | `TBD` | `vLLM` baseline |
| Supervised Fine-Tuning (SFT) | `TBD` | `TBD` | Reasoning trace distillation |
| Expert Iteration | `TBD` | `TBD` | Verified rollout bootstrapping |
| GRPO (Group Relative Policy Optimization) | `TBD` | `TBD` | Critic-free verifiable RL |

---

## Engineering Gotchas & Lessons Learned

*(Log 2-line war stories here during your daily 65–72 min Feynman dump whenever you solve a tough bug.)*

- **Example — Numerical stability in Cross-Entropy / Softmax:** Subtracting `max(logits)` before `exp()` prevents `inf`/`NaN` overflow on unscaled or high-LR steps, and fusing log-sum-exp avoids materializing full probability tensors.
- **Example — Triton SRAM tiling in FlashAttention-2:** Keeping tile sizes `(BLOCK_M, BLOCK_N)` within shared SRAM limits requires tracking per-row running max $m_i$ and normalizer $l_i$ online so the full $N \times N$ matrix never hits HBM.

---

## Quickstart

Create an environment and install the package in editable mode with dev tools:

```bash
uv pip install -e ".[dev]"
# or: pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest
```

### Wiring into Private Local Verification Harnesses

To keep this portfolio repo clean while running external unit test suites locally, install `llm-stack` in editable mode inside your private local test environment:

```bash
uv pip install -e /path/to/llm-stack-from-scratch
```

Then point local adapter wrappers directly to `llm_stack.<module>` functions.
